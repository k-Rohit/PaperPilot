"""Turn LangGraph task events into UI-friendly agent trace events.

The streaming endpoint (`/agentic_ask/stream`) runs the graph with
`stream_mode=["tasks", "messages"]`. LangGraph then emits:

    tasks    -> {"id", "name", "input", "triggers"}          when a node STARTS
                {"id", "name", "result", "error", ...}       when a node FINISHES
    messages -> (AIMessageChunk, metadata)                   for every LLM token

This module only knows how to describe a node in plain words. It has no
LangGraph or FastAPI imports, so it's easy to unit-test.

Example:
    describe_start("grade_document_node")
        -> "Grading the retrieved passages"
    describe_result("grade_document_node", {"grading_results": [...is_relevant=True]})
        -> {"label": "Passages are relevant", "detail": "...", "items": [...], "status": "success"}
"""

from typing import Any

# Nodes whose LLM tokens are the user-facing answer. Every other node's LLM
# call (guardrail, router, grader...) returns JSON and must not be streamed.
ANSWER_NODES = {"generate_answer_node"}

# Short label shown while a node is running. The phase groups nodes visually.
NODE_INFO: dict[str, dict[str, str]] = {
    "condense_followup_node": {"phase": "understand", "running": "Reading the conversation so far"},
    "guardrail_node": {"phase": "understand", "running": "Checking the question is in scope"},
    "tool_router_node": {"phase": "plan", "running": "Choosing a research strategy"},
    "retrieve_node": {"phase": "search", "running": "Preparing a corpus search"},
    "tool_retrieve": {"phase": "search", "running": "Running the search tool"},
    "grade_document_node": {"phase": "evaluate", "running": "Grading the retrieved passages"},
    "rewrite_query_node": {"phase": "search", "running": "Rewriting the query"},
    "translate_query_node": {"phase": "plan", "running": "Translating the topic into an arXiv query"},
    "live_fetch_call_node": {"phase": "search", "running": "Preparing a live arXiv fetch"},
    "live_fetch_summary_node": {"phase": "search", "running": "Summarising the live fetch"},
    "generate_answer_node": {"phase": "answer", "running": "Writing the answer"},
    "out_of_scope_node": {"phase": "answer", "running": "Writing a polite refusal"},
}


def node_phase(node: str) -> str:
    return NODE_INFO.get(node, {}).get("phase", "other")


def describe_start(node: str) -> str:
    return NODE_INFO.get(node, {}).get("running", node.replace("_", " ").strip())


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a Pydantic model or a dict."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _last_message(result: dict) -> Any:
    messages = result.get("messages") or []
    return messages[-1] if messages else None


def _paper_items(documents: list) -> list[dict[str, Any]]:
    """Collapse retrieved chunks into one entry per paper, keeping the best score."""
    papers: dict[str, dict[str, Any]] = {}
    for doc in documents:
        meta = _get(doc, "metadata", {}) or {}
        arxiv_id = meta.get("arxiv_id", "")
        score = float(meta.get("score", 0.0) or 0.0)
        entry = papers.get(arxiv_id)
        if entry is None:
            papers[arxiv_id] = {
                "arxiv_id": arxiv_id,
                "title": meta.get("title", "") or arxiv_id,
                "section": meta.get("section", ""),
                "score": round(score, 4),
                "chunks": 1,
            }
        else:
            entry["chunks"] += 1
            entry["score"] = max(entry["score"], round(score, 4))
    return sorted(papers.values(), key=lambda p: p["score"], reverse=True)


def describe_result(node: str, result: Any, guardrail_threshold: int | None = None) -> dict[str, Any]:
    """Describe what a finished node did.

    :returns: {"label", "detail", "items", "status"} where status is
              "success" | "warning" | "info". `items` is a list of small dicts
              the UI renders as chips or cards (papers, queries...).
    """
    result = result if isinstance(result, dict) else {}
    out: dict[str, Any] = {"label": describe_start(node), "detail": "", "items": [], "status": "success"}

    if node == "condense_followup_node":
        msg = _last_message(result)
        if msg is not None:
            out["label"] = "Rephrased the follow-up as a standalone question"
            out["detail"] = str(_get(msg, "content", ""))
        else:
            out["label"] = "New question, no rephrasing needed"
            out["status"] = "info"

    elif node == "guardrail_node":
        guard = result.get("guardrail_result")
        score = _get(guard, "score")
        passed = score is None or guardrail_threshold is None or score >= guardrail_threshold
        verdict = "passed" if passed else "failed"
        out["label"] = f"Scope check {verdict} ({score}/100)" if score is not None else "Scope check"
        out["status"] = "success" if passed else "warning"
        out["detail"] = _get(guard, "reason", "") or ""
        out["score"] = score

    elif node == "tool_router_node":
        tool = result.get("tool_selection")
        if tool == "fetch_live_papers":
            topic = result.get("target_topic") or "the topic"
            out["label"] = "Decided to fetch fresh papers from arXiv"
            out["detail"] = f"Topic: {topic}"
        else:
            out["label"] = "Decided to search the ingested corpus"

    elif node == "retrieve_node":
        msg = _last_message(result)
        calls = _get(msg, "tool_calls", []) or []
        if calls:
            query = (calls[0].get("args") or {}).get("query", "")
            attempt = result.get("retrieval_attempts")
            out["label"] = f"Search attempt {attempt}" if attempt else "Planned a corpus search"
            out["detail"] = query
            out["items"] = [{"kind": "query", "text": query}] if query else []
        else:
            out["label"] = "Stopped searching (attempt limit reached)"
            out["status"] = "warning"

    elif node == "tool_retrieve":
        msg = _last_message(result)
        name = _get(msg, "name", "")
        artifact = _get(msg, "artifact")
        if name == "fetch_live_papers" and isinstance(artifact, dict):
            indexed = artifact.get("papers_indexed", 0)
            out["label"] = f"Fetched {indexed} new paper(s) from arXiv"
            out["detail"] = f"{artifact.get('chunks_indexed', 0)} chunks indexed"
        elif isinstance(artifact, list):
            papers = _paper_items(artifact)
            out["label"] = f"Found {len(artifact)} passages from {len(papers)} paper(s)"
            out["items"] = [{"kind": "paper", **p} for p in papers[:8]]
            if not artifact:
                out["status"] = "warning"
        else:
            out["label"] = "Tool finished"

    elif node == "grade_document_node":
        grades = result.get("grading_results") or []
        relevant = any(_get(g, "is_relevant", False) for g in grades)
        reasoning = " ".join(_get(g, "reasoning", "") or "" for g in grades).strip()
        out["label"] = "Passages are relevant" if relevant else "Passages don't answer the question"
        out["detail"] = reasoning
        out["status"] = "success" if relevant else "warning"
        out["items"] = [
            {"kind": "source", **(s.to_dict() if hasattr(s, "to_dict") else dict(s))}
            for s in result.get("relevant_sources") or []
        ][:8]

    elif node == "rewrite_query_node":
        rewritten = result.get("rewritten_query") or ""
        out["label"] = "Rewrote the query for a better search"
        out["detail"] = rewritten
        out["items"] = [{"kind": "query", "text": rewritten}] if rewritten else []

    elif node == "translate_query_node":
        out["label"] = f"Built arXiv query for '{result.get('live_fetch_topic_label') or 'the topic'}'"
        query = result.get("arxiv_search_query") or ""
        out["detail"] = query
        out["items"] = [{"kind": "query", "text": query}] if query else []

    elif node == "live_fetch_call_node":
        out["label"] = "Calling the live arXiv fetch tool"
        out["status"] = "info"

    elif node == "live_fetch_summary_node":
        log = result.get("live_fetch_log") or []
        out["label"] = log[-1] if log else "Live fetch finished"

    elif node == "generate_answer_node":
        out["label"] = "Wrote the answer from the graded passages"

    elif node == "out_of_scope_node":
        out["label"] = "Question is outside the paper corpus"
        out["status"] = "warning"

    return out
