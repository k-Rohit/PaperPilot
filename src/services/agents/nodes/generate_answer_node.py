import logging
import time

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from langgraph.runtime import Runtime

from ..context import Context
from ..prompts import GENERATE_ANSWER_PROMPT
from ..state import AgentState
from .utils import get_latest_context, get_latest_query

logger = logging.getLogger(__name__)
load_dotenv()


async def ainvoke_generate_answer(
    state: AgentState,
    runtime: Runtime[Context],
) -> dict[str, list[AIMessage]]:
    """Generate the final answer from the retrieved chunks."""
    logger.info("NODE: generate_answer")
    start_time = time.time()

    graph_config = runtime.context.graph_config
    question = get_latest_query(state["messages"])
    context = get_latest_context(state["messages"])

    if not context:
        context = "No relevant documents found."

    # format_messages, not format: this template holds a system turn (the grounding
    # rules) and a human turn (the context and question).
    messages = GENERATE_ANSWER_PROMPT.format_messages(context=context, question=question)

    # streaming=True is what lets AgenticRag.stream() emit tokens; same result either way.
    # stream_usage=True keeps the token counts a streamed response otherwise omits.
    llm = ChatOpenAI(
        model=graph_config.model,
        temperature=graph_config.temperature,
        streaming=True,
        stream_usage=True,
    )
    response = await llm.ainvoke(messages)

    answer = response.content if hasattr(response, "content") else str(response)

    logger.info(f"answer_len={len(answer)} took={time.time() - start_time:.2f}s")

    return {"messages": [AIMessage(content=answer)]}
