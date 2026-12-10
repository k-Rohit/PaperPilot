"""Run the eval queries through the real agent graph, safely in a loop"""

from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from langchain_core.messages import HumanMessage
from sqlalchemy.orm import Session

from src.services.agents.agentic_rag import AgenticRag
from src.services.agents.config import GraphConfig
from src.services.agents.context import Context
from src.services.embeddings.factory import make_openai_embeddings_client
from src.services.openai_.factory import make_openai_client
from src.services.pinecone_.factory import make_pinecone_client


# stub metadatafetcher
class NoOpMetadataFetcher:
    """Stands in for MetadataFetcher during evals: fetches nothing, writes nothing."""

    async def fetch_and_process_by_topic(
        self,
        search_query: str,
        max_results: int = 5,
        process_pdfs: bool = True,
        store_to_db: bool = True,
        db_session: Session | None = None,
    ) -> dict[str, Any]:
        return {
            "papers_fetched": 0,
            "papers_skipped_existing": 0,
            "pdfs_downloaded": 0,
            "pdfs_parsed": 0,
            "papers_stored": 0,
            "new_arxiv_ids": [],
            "errors": [],
            "processing_time": 0,
        }


@contextmanager
def noop_session():
    yield None


@lru_cache(maxsize=1)
def make_eval_agent() -> AgenticRag:
    """The real graph with real LLM and Pinecone reads, but no arXiv and no checkpoints.

    hybrid_indexing_service is left unset: NoOpMetadataFetcher returns no new
    arxiv ids, so the live-fetch tool returns before it would ever index.
    """
    return AgenticRag(
        pinecone=make_pinecone_client(),
        openaiembeddings=make_openai_embeddings_client(),
        openai_=make_openai_client(),
        graph_config=GraphConfig(),
        checkpointer=None,
        metadata_fetcher=NoOpMetadataFetcher(),
        db_session_factory=noop_session,
    )


async def run_case(query: str) -> dict:
    """Run one query through the graph and return the FINAL STATE."""
    agent = make_eval_agent()
    state_input = {
        "messages": [HumanMessage(content=query)],
        "retrieval_attempts": 0,
        "guardrail_result": None,
        "routing_decision": None,
        "grading_results": [],
        "original_query": None,
        "rewritten_query": None,
        "sources": None,
        "relevant_sources": [],
        "relevant_tool_artefacts": None,
        "metadata": {"user_id": "test"},
        "tool_selection": None,
        "target_topic": None,
        "arxiv_search_query": None,
        "live_fetch_topic_label": None,
        "live_fetch_attempted": False,
        "live_fetch_log": [],
    }
    runtime_context = Context(
        pinecone_client=agent.pinecone,
        embeddings_client=agent.openaiembeddings,
        openai_client=agent.openai_,
        graph_config=agent.graph_config,
    )
    return await agent.graph.ainvoke(state_input, context=runtime_context)
