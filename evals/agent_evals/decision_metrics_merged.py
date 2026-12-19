"""Decision metrics for the merged scope_and_route node.

Same three numbers as decision_metrics.py, so the merge can be compared like for
like — but from ONE LLM call per case instead of two, which is the point of the
merge. Guardrail accuracy is measured over all 60 cases; tool-routing accuracy over
the 36 that carry a `tool` label.

Kept as a separate module rather than replacing decision_metrics.py so the baseline
stays runnable and the comparison is reproducible.
"""

import asyncio

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from evals.agent_evals.decision_metrics import load_decision_cases
from src.services.agents.config import GraphConfig
from src.services.agents.context import Context
from src.services.agents.nodes.scope_and_route_node import scope_and_route


async def evaluate_merged_decisions() -> dict[str, float]:
    """Guardrail accuracy (all + hard subset) and tool-routing accuracy, in one pass."""
    cases = load_decision_cases()

    graph_config = GraphConfig()
    threshold = graph_config.guardrail_threshold
    runtime = Runtime(context=Context.model_construct(graph_config=graph_config))

    correct = 0
    correct_on_hard_cases = 0
    correct_tool_cases = 0
    n_hard = sum(c["difficulty"] == "hard" for c in cases)
    n_tool = sum(1 for c in cases if c["tool"] is not None)
    misses: list[str] = []

    for case in cases:
        state = {"messages": [HumanMessage(content=case["input"])]}
        result = await scope_and_route(state, runtime)

        predicted = "in" if result["guardrail_result"].score >= threshold else "out"
        hit = predicted == case["guardrail"]
        correct += hit
        if case["difficulty"] == "hard":
            correct_on_hard_cases += hit
        if not hit:
            misses.append(f"  guardrail MISS [{case['id']}] expected={case['guardrail']} got={predicted} :: {case['input'][:60]}")

        # Only the in-scope cases carry a tool label; the rest have tool=None and the
        # graph never reads the value, so scoring them would measure nothing.
        if case["tool"]:
            tool_hit = result["tool_selection"] == case["tool"]
            correct_tool_cases += tool_hit
            if not tool_hit:
                misses.append(f"  tool MISS      [{case['id']}] expected={case['tool']} got={result['tool_selection']} :: {case['input'][:60]}")

    for m in misses:
        print(m)

    return {
        "guardrail_accuracy": correct / len(cases),
        "guardrail_accuracy_hard": correct_on_hard_cases / n_hard,
        "tool_routing_accuracy": correct_tool_cases / n_tool,
    }


if __name__ == "__main__":
    print(asyncio.run(evaluate_merged_decisions()))
