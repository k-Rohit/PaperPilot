"""Agentic RAG Q&A endpoint — LangGraph workflow with self-correction loop.

Flow: guardrail → retrieve → grade → (rewrite loop OR generate) → END.
Every LangGraph node + LLM call auto-traced in LangSmith when
LANGCHAIN_TRACING_V2=true is set.
"""

import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from src.dependencies import AgenticRagDep, CurrentUserDep, RateLimitDep
from src.schemas.api.ask import AgenticAskResponse, AskRequest
from src.services.agents.agentic_rag import AgenticRag

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agentic-ask"])


def _trace_inputs(inputs: dict) -> dict:
    """Record only the request payload in LangSmith — the injected agent
    isn't serializable and pollutes the trace inputs."""
    req = inputs.get("request")
    if req is not None and hasattr(req, "model_dump"):
        return req.model_dump(exclude_none=True)
    return {}


@router.post("/agentic_ask", response_model=AgenticAskResponse)
@traceable(name="agentic_ask_request", run_type="chain", process_inputs=_trace_inputs)
async def agentic_ask(
    request: AskRequest, agent: AgenticRagDep, user: CurrentUserDep, _quota: RateLimitDep
) -> AgenticAskResponse:
    """Answer a question via the agentic RAG loop.

    Unlike `/ask` (one-shot retrieve → LLM), this endpoint:
      1. Guardrails the query — refuses off-topic questions
      2. Retrieves chunks via the LangChain tool
      3. Grades relevance with an LLM
      4. Optionally rewrites the query and retries (up to N attempts)
      5. Generates the final answer from relevant chunks
    """
    # Query text is deliberately not logged — see the note in ask.py.
    logger.info(f"agentic_ask | user={user.id}")

    run_tree = get_current_run_tree()
    if run_tree and request.thread_id:
        # session_id metadata is what LangSmith's Threads view groups runs by
        run_tree.add_metadata({"session_id": request.thread_id})

    try:
        result = await agent.ask(query=request.query, thread_id=request.thread_id, user_id=user.id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Agent execution failed: {e}")
        raise HTTPException(status_code=502, detail=f"Agent failed: {e}")

    sources_detailed = result.get("sources", [])
    sources_urls = [s["url"] for s in sources_detailed if isinstance(s, dict) and s.get("url")]

    return AgenticAskResponse(
        query=result["query"],
        answer=result["answer"],
        sources=sources_urls,  # flat URLs (schema compat)
        sources_detailed=sources_detailed,  # rich objects (new)
        reasoning_steps=result.get("reasoning_steps", []),
        chunks_used=len(sources_detailed),
        retrieval_attempts=result.get("retrieval_attempts", 0),
        search_mode="agentic",
    )


def _sse(event: dict) -> str:
    """One SSE frame: `data: <json>` then a blank line, which is how the client
    knows the event ended. default=str stops a stray object raising mid-answer."""
    return f"data: {json.dumps(event, default=str)}\n\n"


@traceable(name="agentic_ask_stream_request", run_type="chain", process_inputs=_trace_inputs)
async def _stream_events(request: AskRequest, agent: AgenticRag, user_id: str) -> AsyncIterator[str]:
    """Relay the agent's events as SSE frames.

    The except has to be in here: the 200 OK is already sent, so a failure can only
    be reported as another event, never as an HTTP error.
    """
    run_tree = get_current_run_tree()
    if run_tree and request.thread_id:
        run_tree.add_metadata({"session_id": request.thread_id})

    try:
        async for event in agent.stream(query=request.query, user_id=user_id, thread_id=request.thread_id):
            yield _sse(event)
    except Exception as e:
        logger.error(f"Agent stream failed: {e}")
        yield _sse({"type": "error", "message": f"Agent failed: {e}"})


@router.post("/agentic_ask/stream")
async def agentic_ask_stream(
    request: AskRequest, agent: AgenticRagDep, user: CurrentUserDep, _quota: RateLimitDep
) -> StreamingResponse:
    """Same work as POST /agentic_ask, reported as it happens.

    Events: `step_end`, `token`, `final`, `error` — shapes in `AgenticRag.stream`,
    read by `streamAgent` in web/lib/api.ts.
    """
    # Checked here, not in the generator: the last point where a real 4xx is possible.
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    if not request.thread_id:
        raise HTTPException(status_code=400, detail="thread_id is required")

    # Query text is deliberately not logged — see the note in ask.py.
    logger.info(f"agentic_ask_stream | user={user.id}")

    return StreamingResponse(
        _stream_events(request, agent, user.id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # Asks a reverse proxy not to buffer the frames into one lump. Nothing
            # reads it today (uvicorn is directly exposed); ignored where unsupported.
            "X-Accel-Buffering": "no",
        },
    )
