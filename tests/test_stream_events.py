"""Unit tests for the agent trace descriptions streamed to the web UI.

No network, no LLM: describe_result only turns a node's state update into labels.
"""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from src.services.agents.models import GradingResult, GuardrailScoring, SourceItem
from src.services.agents.stream_events import describe_result, describe_start, node_phase


def test_guardrail_pass_and_fail_use_threshold():
    passed = describe_result("guardrail_node", {"guardrail_result": GuardrailScoring(score=88, reason="ML")}, guardrail_threshold=60)
    failed = describe_result("guardrail_node", {"guardrail_result": GuardrailScoring(score=20, reason="weather")}, guardrail_threshold=60)
    assert passed["label"] == "Scope check passed (88/100)" and passed["status"] == "success"
    assert failed["label"] == "Scope check failed (20/100)" and failed["status"] == "warning"


def test_retrieved_chunks_collapse_to_papers_with_best_score():
    docs = [
        Document(page_content="a", metadata={"arxiv_id": "1", "title": "LoRA", "score": 0.8}),
        Document(page_content="b", metadata={"arxiv_id": "1", "title": "LoRA", "score": 0.9}),
        Document(page_content="c", metadata={"arxiv_id": "2", "title": "QLoRA", "score": 0.5}),
    ]
    msg = ToolMessage(content="ctx", tool_call_id="r1", name="retrieve_papers", artifact=docs)
    out = describe_result("tool_retrieve", {"messages": [msg]})
    assert out["label"] == "Found 3 passages from 2 paper(s)"
    assert [(p["arxiv_id"], p["score"], p["chunks"]) for p in out["items"]] == [("1", 0.9, 2), ("2", 0.5, 1)]


def test_search_query_and_grading():
    call = AIMessage(content="", tool_calls=[{"id": "r1", "name": "retrieve_papers", "args": {"query": "lora"}}])
    search = describe_result("retrieve_node", {"messages": [call], "retrieval_attempts": 1})
    assert search["label"] == "Search attempt 1" and search["items"] == [{"kind": "query", "text": "lora"}]

    graded = describe_result(
        "grade_document_node",
        {
            "grading_results": [GradingResult(document_id="b", is_relevant=True, reasoning="on topic")],
            "relevant_sources": [SourceItem(arxiv_id="1", title="LoRA", url="u")],
        },
    )
    assert graded["status"] == "success" and graded["items"][0]["kind"] == "source"


def test_unknown_node_falls_back_to_readable_name():
    assert describe_start("some_new_node") == "some new node"
    assert node_phase("some_new_node") == "other"
    assert describe_result("some_new_node", None)["label"] == "some new node"
