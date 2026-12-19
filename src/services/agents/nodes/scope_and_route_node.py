"""Scope check and tool routing in a single LLM call.

Replaces guardrail_node + tool_router_node, which made two LLM calls to classify the
same sentence. The happy path drops from 4 LLM calls to 3.

The node deliberately writes the SAME state keys the two old nodes wrote
(`guardrail_result`, `tool_selection`, `target_topic`), so every downstream router
function and node is untouched by the merge.
"""

import logging
import time
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.runtime import Runtime

from ..context import Context
from ..models import GuardrailScoring, ScopeAndRoute
from ..prompts import SCOPE_AND_ROUTE_PROMPT
from ..state import AgentState
from .utils import get_latest_query

logger = logging.getLogger(__name__)
load_dotenv()


async def scope_and_route(
    state: AgentState,
    runtime: Runtime[Context],
) -> dict:
    """Score the query for on-topic-ness and pick a tool, in one call.

    :returns: `guardrail_result` (so `route` can compare it to the threshold),
              plus `tool_selection` and `target_topic` for `route_after_tool_selection`.
    """
    logger.info("NODE: scope_and_route")
    start_time = time.time()

    graph_config = runtime.context.graph_config
    query = state.get("original_query") or get_latest_query(state["messages"])
    prompt = SCOPE_AND_ROUTE_PROMPT.format(question=query)

    # temperature=0.0, not graph_config.temperature: this is a classification, and the
    # old guardrail node hard-coded 0.0 too. Keeping it pinned means a later change to
    # the generation temperature can't silently move routing accuracy.
    model = ChatOpenAI(model=graph_config.model, temperature=0.0)
    classifier = model.with_structured_output(ScopeAndRoute)

    try:
        response: ScopeAndRoute = await classifier.ainvoke(prompt)
    except Exception as e:
        # Fail closed on scope (score 0 → out_of_scope) rather than open. The old
        # router defaulted to "retrieve" on error, but it only ran once the guardrail
        # had already passed; here a failure means scope is unknown, and answering an
        # unscreened query is the worse outcome.
        logger.error(f"scope_and_route failed, treating as out of scope: {e}")
        return {
            "guardrail_result": GuardrailScoring(score=0, reason=f"classifier error: {e}"),
            "tool_selection": "retrieve",
            "target_topic": None,
        }

    logger.info(
        f"score={response.score} tool={response.tool} topic={response.topic} "
        f"reason={response.reason} took={time.time() - start_time:.2f}s"
    )

    return {
        # Rebuilt as GuardrailScoring so `route` keeps working on `.score`, and so
        # nothing downstream has to know this node returns a wider shape.
        "guardrail_result": GuardrailScoring(score=response.score, reason=response.reason),
        "tool_selection": response.tool,
        "target_topic": response.topic,
    }


def route_after_scope_and_route(
    state: AgentState,
    runtime: Runtime[Context],
) -> Literal["out_of_scope_node", "retrieve_node", "translate_query_node"]:
    """One three-way branch replacing the old guardrail→router two-step.

    Scope is checked first: an off-topic query exits regardless of which tool the
    classifier named for it.
    """
    threshold = runtime.context.graph_config.guardrail_threshold
    if state["guardrail_result"].score < threshold:
        return "out_of_scope_node"

    if state.get("tool_selection") == "fetch_live_papers":
        return "translate_query_node"
    return "retrieve_node"
