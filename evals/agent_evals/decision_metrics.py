"""Agent decision metrics: did the graph make the right *choice*?

Exact-match accuracy against hand-labelled cases in decision_cases.json — no
LLM judge, because a routing decision has exactly one correct answer. A judge
here would only add its own noise on top of the agent's.
"""

import json
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from src.services.agents.config import GraphConfig
from src.services.agents.context import Context
from src.services.agents.nodes.guardrail_node import score_user_query

DECISION_CASES_PATH = Path(__file__).parent / "decision_cases.json"


def load_decision_cases() -> list[dict]:
    """The 60 labelled cases: input + expected guardrail / tool / difficulty."""
    with open(DECISION_CASES_PATH) as f:
        return json.load(f)


async def evaluate_decisions() -> dict[str, float]:
    """Guardrail accuracy over all cases, and over the hard subset only."""
    cases = load_decision_cases()

    # Same config the app ships with — so the eval measures the threshold in
    # use, not one picked here. model_construct skips validation: the guardrail
    # node only reads graph_config, so the three clients can stay unset.
    graph_config = GraphConfig()
    threshold = graph_config.guardrail_threshold
    runtime = Runtime(context=Context.model_construct(graph_config=graph_config))

    correct = 0
    correct_on_hard_cases = 0
    n_hard = sum(c["difficulty"] == "hard" for c in cases)
    for case in cases:
        state = {"messages": [HumanMessage(content=case["input"])]}
        result = await score_user_query(state, runtime)
        predicted = "in" if result["guardrail_result"].score >= threshold else "out"
        correct += predicted == case["guardrail"]

        if case["difficulty"] == "hard":
            correct_on_hard_cases += predicted == case["guardrail"]

    return {
        "guardrail_accuracy": correct / len(cases),
        "guardrail_accuracy_hard": correct_on_hard_cases / n_hard,
    }
