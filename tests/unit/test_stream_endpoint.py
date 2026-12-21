"""Tests for POST /agentic_ask/stream and the step events behind it.

No OpenAI, no Pinecone, no DB: the agent is a stub and `_step_events` is pure.
"""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from src.dependencies import enforce_rate_limit, get_agentic_rag, get_current_user
from src.routers.agentic_ask import router
from src.services.agents.agentic_rag import AgenticRag
from src.services.agents.config import GraphConfig
from src.services.agents.models import GradingResult, GuardrailScoring, SourceItem


class StubAgent:
    """Yields a canned event sequence, or raises partway through."""

    def __init__(self, events: list[dict], raise_after: int | None = None):
        self.events = events
        self.raise_after = raise_after
        self.calls: list[dict] = []

    async def stream(self, query: str, user_id: str, thread_id: str | None = None):
        self.calls.append({"query": query, "user_id": user_id, "thread_id": thread_id})
        for i, event in enumerate(self.events):
            if self.raise_after is not None and i == self.raise_after:
                raise RuntimeError("pinecone exploded")
            yield event


class StubUser:
    id = "user-123"


def make_client(agent) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_agentic_rag] = lambda: agent
    app.dependency_overrides[get_current_user] = lambda: StubUser()
    app.dependency_overrides[enforce_rate_limit] = lambda: None
    return TestClient(app)


def read_events(body: str) -> list[dict]:
    """Parse the SSE frames out of a response body."""
    return [json.loads(frame[len("data: ") :]) for frame in body.split("\n\n") if frame.startswith("data: ")]


# ─── The endpoint ───────────────────────────────────────────────────────


def test_streams_events_in_order():
    events = [
        {
            "type": "step_end",
            "id": "scope_and_route_node-1",
            "node": "scope_and_route_node",
            "phase": "understand",
            "label": "Validated query scope (score: 95/100)",
            "status": "success",
        },
        {"type": "token", "text": "Multi-head "},
        {"type": "token", "text": "attention"},
        {"type": "final", "answer": "Multi-head attention", "sources": []},
    ]
    client = make_client(StubAgent(events))

    res = client.post("/api/v1/agentic_ask/stream", json={"query": "what is attention?", "thread_id": "t1"})

    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert res.headers["x-accel-buffering"] == "no"
    assert read_events(res.text) == events


def test_frames_are_separated_by_a_blank_line():
    client = make_client(StubAgent([{"type": "token", "text": "hi"}]))

    res = client.post("/api/v1/agentic_ask/stream", json={"query": "q", "thread_id": "t1"})

    assert res.text == 'data: {"type": "token", "text": "hi"}\n\n'


def test_passes_the_authenticated_user_id_not_a_default():
    agent = StubAgent([{"type": "final", "answer": "a", "sources": []}])
    client = make_client(agent)

    client.post("/api/v1/agentic_ask/stream", json={"query": "q", "thread_id": "t1"})

    assert agent.calls == [{"query": "q", "user_id": "user-123", "thread_id": "t1"}]


def test_mid_stream_failure_becomes_an_error_event():
    """The 200 is already sent, so the failure can only arrive as another frame."""
    agent = StubAgent([{"type": "token", "text": "Multi"}, {"type": "token", "text": "head"}], raise_after=1)
    client = make_client(agent)

    res = client.post("/api/v1/agentic_ask/stream", json={"query": "q", "thread_id": "t1"})
    events = read_events(res.text)

    assert res.status_code == 200
    assert events[0] == {"type": "token", "text": "Multi"}
    assert events[-1]["type"] == "error"
    assert "pinecone exploded" in events[-1]["message"]


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "   ", "thread_id": "t1"},
        {"query": "q"},
        {"query": "q", "thread_id": ""},
    ],
    ids=["blank query", "no thread_id", "empty thread_id"],
)
def test_bad_requests_get_a_real_400(payload):
    client = make_client(StubAgent([]))

    res = client.post("/api/v1/agentic_ask/stream", json=payload)

    assert res.status_code == 400


# ─── _step_events ───────────────────────────────────────────────────────


@pytest.fixture
def agent() -> AgenticRag:
    """An AgenticRag with nothing wired up — _step_events only reads graph_config."""
    instance = AgenticRag.__new__(AgenticRag)
    instance.graph_config = GraphConfig()
    return instance


def test_in_scope_query_reports_scope_then_route(agent):
    update = {
        "guardrail_result": GuardrailScoring(score=95, reason="ML topic"),
        "tool_selection": "retrieve",
        "target_topic": None,
    }

    events = agent._step_events("scope_and_route_node", update, duration_ms=800)

    assert [e["label"] for e in events] == [
        "Validated query scope (score: 95/100)",
        "Chose to search the local paper corpus",
    ]
    assert [e["phase"] for e in events] == ["understand", "route"]
    assert events[0]["status"] == "success"
    assert events[0]["detail"] == "ML topic"
    assert events[0]["duration_ms"] == 800


def test_out_of_scope_query_reports_no_tool_choice(agent):
    """tool_selection is set even for a refused query, and must not be reported."""
    update = {
        "guardrail_result": GuardrailScoring(score=8, reason="about cooking"),
        "tool_selection": "retrieve",
    }

    events = agent._step_events("scope_and_route_node", update, duration_ms=700)

    assert len(events) == 1
    assert events[0]["status"] == "warning"


def test_live_fetch_choice_is_labelled_as_arxiv(agent):
    update = {
        "guardrail_result": GuardrailScoring(score=90, reason="papers"),
        "tool_selection": "fetch_live_papers",
    }

    events = agent._step_events("scope_and_route_node", update, duration_ms=700)

    assert events[1]["label"] == "Chose to search arXiv for new papers"


def test_retrieval_fallback_is_a_warning(agent):
    """No retrieval_attempts in the update means the attempt cap was hit."""
    with_attempt = agent._step_events("retrieve_node", {"retrieval_attempts": 2}, 10)
    exhausted = agent._step_events("retrieve_node", {"messages": [AIMessage(content="couldn't find")]}, 10)

    assert with_attempt[0]["label"] == "Retrieved documents (2 attempt(s))"
    assert with_attempt[0]["status"] == "success"
    assert exhausted[0]["status"] == "warning"


def test_grading_step_carries_the_relevant_chunks(agent):
    update = {
        "grading_results": [GradingResult(document_id="retrieved_batch", is_relevant=True, reasoning="on topic")],
        "relevant_sources": [
            SourceItem(arxiv_id="1706.03762", title="Attention Is All You Need", url="http://x", relevance_score=0.81)
        ],
    }

    events = agent._step_events("grade_document_node", update, duration_ms=1500)

    assert events[0]["label"] == "Graded documents (1 relevant)"
    assert events[0]["detail"] == "on topic"
    assert events[0]["items"] == [
        {"kind": "chunk", "title": "Attention Is All You Need", "arxiv_id": "1706.03762", "relevance_score": 0.81}
    ]


def test_tool_step_groups_chunks_by_paper(agent):
    docs = [
        Document(page_content="a", metadata={"arxiv_id": "1706.03762", "title": "Attention", "score": 0.7}),
        Document(page_content="b", metadata={"arxiv_id": "1706.03762", "title": "Attention", "score": 0.9}),
        Document(page_content="c", metadata={"arxiv_id": "2010.11929", "title": "ViT", "score": 0.6}),
    ]
    update = {"messages": [ToolMessage(content="…", tool_call_id="retrieve_1", name="retrieve_papers", artifact=docs)]}

    events = agent._step_events("tool_retrieve", update, duration_ms=300)

    assert events[0]["label"] == "Searched the corpus (3 chunks from 2 papers)"
    items = {i["arxiv_id"]: i for i in events[0]["items"]}
    assert items["1706.03762"]["chunks"] == 2
    assert items["1706.03762"]["score"] == 0.9  # the best chunk's score, not the last
    assert items["2010.11929"]["chunks"] == 1


def test_live_fetch_tool_is_told_apart_from_retrieval(agent):
    update = {"messages": [ToolMessage(content="…", tool_call_id="fetch_1", name="fetch_live_papers", artifact=None)]}

    events = agent._step_events("tool_retrieve", update, duration_ms=9000)

    assert events[0]["label"] == "Fetched papers from arXiv"


def test_condense_node_is_silent_when_it_did_nothing(agent):
    assert agent._step_events("condense_followup_node", {}, 5) == []
    assert len(agent._step_events("condense_followup_node", {"messages": [AIMessage(content="x")]}, 5)) == 1


# ─── The messages feed ──────────────────────────────────────────────────


class FakeGraph:
    """Replays a canned astream() feed so stream() can be exercised without OpenAI."""

    def __init__(self, feed):
        self.feed = feed

    async def astream(self, *_args, **_kwargs):
        for item in self.feed:
            yield item


async def collect(agent) -> list[dict]:
    return [e async for e in agent.stream(query="q", user_id="u", thread_id="t")]


def _streaming_agent(feed) -> AgenticRag:
    instance = AgenticRag.__new__(AgenticRag)
    instance.graph_config = GraphConfig()
    instance.graph = FakeGraph(feed)
    # Context wants real clients; FakeGraph never looks at it.
    instance._runtime_context = lambda: None
    return instance


async def test_the_node_s_finished_message_is_not_streamed_as_tokens():
    """stream_mode="messages" carries per-token chunks AND the node's returned
    AIMessage. Taking both sends the answer twice — it did, on the first live run."""
    meta = {"langgraph_node": "generate_answer_node"}
    answer = AIMessage(content="Attention is all you need")
    feed = [
        ("messages", (AIMessageChunk(content="Attention "), meta)),
        ("messages", (AIMessageChunk(content="is all you need"), meta)),
        ("messages", (answer, meta)),  # the node output, same text again
        ("updates", {"generate_answer_node": {"messages": [answer]}}),
    ]

    events = await collect(_streaming_agent(feed))
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    final = next(e for e in events if e["type"] == "final")

    assert tokens == "Attention is all you need"
    assert tokens == final["answer"]


async def test_other_nodes_llm_tokens_are_dropped():
    answer = AIMessage(content="Yes")
    feed = [
        ("messages", (AIMessageChunk(content='{"is_rel'), {"langgraph_node": "grade_document_node"})),
        ("messages", (AIMessageChunk(content="Yes"), {"langgraph_node": "generate_answer_node"})),
        ("updates", {"generate_answer_node": {"messages": [answer]}}),
    ]

    events = await collect(_streaming_agent(feed))

    assert [e["text"] for e in events if e["type"] == "token"] == ["Yes"]


async def test_a_run_with_no_llm_emits_the_answer_as_one_token():
    """The refusal and the retrieval fallback never call an LLM, so a client can
    still just concatenate tokens."""
    refusal = AIMessage(content="I can only answer questions about arXiv papers.")
    feed = [
        ("updates", {"scope_and_route_node": {"guardrail_result": GuardrailScoring(score=8, reason="off topic")}}),
        ("updates", {"out_of_scope_node": {"messages": [refusal]}}),
    ]

    events = await collect(_streaming_agent(feed))
    tokens = [e for e in events if e["type"] == "token"]

    assert len(tokens) == 1
    assert tokens[0]["text"] == refusal.content
    assert events[-1]["type"] == "final"


async def test_step_ids_are_unique_across_a_run():
    feed = [
        (
            "updates",
            {"scope_and_route_node": {"guardrail_result": GuardrailScoring(score=95, reason="ok"), "tool_selection": "retrieve"}},
        ),
        ("updates", {"retrieve_node": {"retrieval_attempts": 1}}),
        (
            "updates",
            {
                "grade_document_node": {
                    "grading_results": [GradingResult(document_id="b", is_relevant=True)],
                    "relevant_sources": [],
                }
            },
        ),
        ("updates", {"generate_answer_node": {"messages": [AIMessage(content="x")]}}),
    ]

    events = await collect(_streaming_agent(feed))
    ids = [e["id"] for e in events if e["type"] == "step_end"]

    assert len(ids) == len(set(ids)) == 5


def test_every_graph_node_has_a_phase():
    """A node missing from NODE_PHASES silently lands in the UI's 'other' bucket."""
    from src.services.agents.agentic_rag import NODE_PHASES

    graph_nodes = {
        "condense_followup_node",
        "scope_and_route_node",
        "retrieve_node",
        "out_of_scope_node",
        "tool_retrieve",
        "grade_document_node",
        "rewrite_query_node",
        "generate_answer_node",
        "translate_query_node",
        "live_fetch_call_node",
        "live_fetch_summary_node",
    }

    assert graph_nodes == set(NODE_PHASES)
