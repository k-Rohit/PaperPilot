import logging
import time
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from src.services.embeddings.openai_client import OpenAIEmbeddingsClient
from src.services.indexing.hybrid_indexer import HybridIndexingService
from src.services.metadata_fetcher import MetadataFetcher
from src.services.pinecone_.client import PineconeClient

from .config import GraphConfig
from .context import Context
from .nodes import (
    ainvoke_condense_followup,
    ainvoke_generate_answer,
    ainvoke_grade_retrieved_chunks,
    ainvoke_out_of_scope_step,
    finalize_live_fetch,
    initiate_live_fetch,
    initiate_retrieve,
    rewrite_query,
    route_after_grading,
    route_after_scope_and_route,
    route_after_tool,
    scope_and_route,
    translate_query_for_arxiv,
)
from .state import AgentState
from .tools import create_live_fetch_tool, create_retriever_tool

logger = logging.getLogger(__name__)

# Node → stage, for the UI's trace rail. Mirrors the `Phase` union in web/lib/api.ts;
# a node missing here lands in "other".
NODE_PHASES: dict[str, str] = {
    "condense_followup_node": "other",
    "scope_and_route_node": "understand",
    "out_of_scope_node": "understand",
    "translate_query_node": "route",
    "retrieve_node": "retrieve",
    "tool_retrieve": "retrieve",
    "live_fetch_call_node": "retrieve",
    "live_fetch_summary_node": "retrieve",
    "grade_document_node": "grade",
    "rewrite_query_node": "grade",
    "generate_answer_node": "answer",
}


class AgenticRag:
    """Agentic RAG service.

    Wires the LangGraph workflow: guardrail → retrieve → grade → (rewrite or generate) → END.
    """

    def __init__(
        self,
        pinecone: PineconeClient,
        openaiembeddings: OpenAIEmbeddingsClient,
        graph_config: GraphConfig,
        checkpointer=None,
        metadata_fetcher: MetadataFetcher | None = None,
        hybrid_indexing_service: HybridIndexingService | None = None,
        db_session_factory=None,
    ):
        """Initialize agentic RAG service.

        :param pinecone:              Client for document search
        :param openaiembeddings:      Client for embeddings
        :param graph_config:            Configuration for graph execution
        :param checkpointer:            LangGraph checkpointer for conversational memory
        :param metadata_fetcher:        Ingestion pipeline, used by the live-fetch tool
        :param hybrid_indexing_service: Chunk/embed/index service, used by the live-fetch tool
        :param db_session_factory:      Zero-arg callable returning a DB session context manager
        """
        self.pinecone = pinecone
        self.openaiembeddings = openaiembeddings
        self.graph_config = graph_config
        self.checkpointer = checkpointer
        self.metadata_fetcher = metadata_fetcher
        self.hybrid_indexing_service = hybrid_indexing_service
        self.db_session_factory = db_session_factory
        logger.info("Initializing AgenticRAGService with configuration:")
        logger.info(f"  Model:                  {self.graph_config.model}")
        logger.info(f"  Top-k:                  {self.graph_config.top_k}")
        logger.info(f"  Max retrieval attempts: {self.graph_config.max_retrieval_attempts}")
        logger.info(f"  Guardrail threshold:    {self.graph_config.guardrail_threshold}")

        self.graph = self._build_graph()
        logger.info("✓ AgenticRAGService initialized successfully")

    def _build_graph(self) -> StateGraph:
        """Build and compile the LangGraph workflow."""
        logger.info(f"Building LangGraph workflow with context_schema, {Context}")
        workflow = StateGraph(AgentState, context_schema=Context)

        # Tool the LLM calls to retrieve chunks
        retriever_tool = create_retriever_tool(
            pinecone_client=self.pinecone,
            embeddings_client=self.openaiembeddings,
            top_k=self.graph_config.top_k,
        )
        live_fetch_tool = create_live_fetch_tool(
            metadata_fetcher=self.metadata_fetcher,
            hybrid_indexing_service=self.hybrid_indexing_service,
            db_session_factory=self.db_session_factory,
            default_max_results=self.graph_config.live_fetch_max_results,
        )
        tools = [retriever_tool, live_fetch_tool]

        logger.info("Adding nodes to workflow graph")
        workflow.add_node("condense_followup_node", ainvoke_condense_followup)
        workflow.add_node("scope_and_route_node", scope_and_route)
        workflow.add_node("retrieve_node", initiate_retrieve)
        workflow.add_node("out_of_scope_node", ainvoke_out_of_scope_step)
        workflow.add_node("tool_retrieve", ToolNode(tools))
        workflow.add_node("grade_document_node", ainvoke_grade_retrieved_chunks)
        workflow.add_node("rewrite_query_node", rewrite_query)
        workflow.add_node("generate_answer_node", ainvoke_generate_answer)
        workflow.add_node("translate_query_node", translate_query_for_arxiv)
        workflow.add_node("live_fetch_call_node", initiate_live_fetch)
        workflow.add_node("live_fetch_summary_node", finalize_live_fetch)

        logger.info("Configuring graph edges and routing logic")

        ## Adding edges
        # START → condense_followup if there are multiple human messages, otherwise skip to guardrail
        workflow.add_edge(START, "condense_followup_node")
        workflow.add_edge("condense_followup_node", "scope_and_route_node")

        # One node, one LLM call, three ways out: off-topic, search what we have, or go
        # fetch from arXiv. Was two nodes and two LLM calls (guardrail then router) that
        # classified the same sentence; scope is still checked first, inside the router
        # function, so an off-topic query exits whatever tool was named for it.
        workflow.add_conditional_edges(
            "scope_and_route_node",
            route_after_scope_and_route,
            {
                "out_of_scope_node": "out_of_scope_node",
                "retrieve_node": "retrieve_node",
                "translate_query_node": "translate_query_node",
            },
        )

        # out_of_scope → END
        workflow.add_edge("out_of_scope_node", END)
        # live fetch path: translate the topic → build the tool call → run it
        workflow.add_edge("translate_query_node", "live_fetch_call_node")
        workflow.add_edge("live_fetch_call_node", "tool_retrieve")

        # after the fetch → search the papers we just indexed, then answer from their
        # actual content. Going straight to generate_answer_node would leave the LLM
        # with only the fetch summary (titles + counts) and no paper text or sources.
        workflow.add_edge("live_fetch_summary_node", "retrieve_node")

        # retrieve → tool_retrieve (via tool_calls) OR END (max attempts hit)
        workflow.add_conditional_edges(
            "retrieve_node",
            tools_condition,
            {
                "tools": "tool_retrieve",
                END: END,
            },
        )

        # tool_retrieve now runs 2 tools — send the result to the right handler
        workflow.add_conditional_edges(
            "tool_retrieve",
            route_after_tool,
            {
                "grade_document_node": "grade_document_node",
                "live_fetch_summary_node": "live_fetch_summary_node",
            },
        )

        # grade → generate, rewrite or do a live fetch (based on state["routing_decision"])
        workflow.add_conditional_edges(
            "grade_document_node",
            route_after_grading,
            {
                "generate_answer": "generate_answer_node",
                "rewrite_query": "rewrite_query_node",
                "live_fetch": "translate_query_node",
            },
        )

        # rewrite → retrieve (loop back)
        workflow.add_edge("rewrite_query_node", "retrieve_node")

        # generate → END
        workflow.add_edge("generate_answer_node", END)

        logger.info("Compiling LangGraph workflow")
        compiled_graph = workflow.compile(checkpointer=self.checkpointer)
        logger.info("✓ Graph compilation successful")

        return compiled_graph

    async def ask(
        self,
        query: str,
        user_id: str,
        thread_id: str | None = None,
    ) -> dict:
        """Run the agentic graph end-to-end for one user query.

        :param query:     The user's question
        :param user_id:   Authenticated caller's id. Required:
                           it namespaces the checkpoint thread, so a default here
                           would silently put every caller in one shared history.
        :param thread_id: Conversation id — same id across calls lets the
                           checkpointer restore prior turns.
        :returns:         Dict with query, answer, sources, retrieval_attempts
        :raises ValueError: if query is empty, or thread_id is missing
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if not thread_id:
            raise ValueError(
                "thread_id is required — the graph is checkpointed and needs a "
                "conversation id to load/save state. The frontend already sends "
                "one on every request; a missing thread_id means the caller "
                "isn't passing it through."
            )

        state_input = self._initial_state(query, user_id)
        runtime_context = self._runtime_context()

        logger.info(f"Invoking graph for user_id={user_id}")
        config = {"configurable": {"thread_id": f"{user_id}:{thread_id}"}}
        result = await self.graph.ainvoke(state_input, context=runtime_context, config=config)

        return {
            "query": query,
            "answer": self._extract_answer(result),
            "sources": self._extract_sources(result),
            "reasoning_steps": self._extract_reasoning_steps(result),
            "retrieval_attempts": result.get("retrieval_attempts", 0),
            "grading_results": result.get("grading_results", []),
        }

    @staticmethod
    def _initial_state(query: str, user_id: str) -> AgentState:
        """Every AgentState field, explicitly set. Shared by ask() and stream() so the
        two entry points can never drift into initialising different fields."""
        return {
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
            "metadata": {"user_id": user_id},
            "tool_selection": None,
            "target_topic": None,
            "arxiv_search_query": None,
            "live_fetch_topic_label": None,
            "live_fetch_attempted": False,
            "live_fetch_log": [],
        }

    def _runtime_context(self) -> Context:
        """Runtime dependencies bundled for every node."""
        return Context(
            pinecone_client=self.pinecone,
            embeddings_client=self.openaiembeddings,
            graph_config=self.graph_config,
        )

    async def stream(self, query: str, user_id: str, thread_id: str | None = None):
        """Run the graph and yield UI events as it progresses (async generator).

        Same work as `ask()`, reported incrementally instead of in one reply. Four
        event types, matching the `StreamEvent` union in web/lib/api.ts:

            {"type": "step_end", "id": …, "node": …, "phase": …, "label": …,
             "status": …, "detail": …, "items": […], "duration_ms": …}
            {"type": "token", "text": "Multi-head "}
            {"type": "final", "answer": …, "sources": […], …}   # always last
            {"type": "error", "message": …}                     # emitted by the route

        No `step_start`: "updates" reports a node when it finishes, so steps arrive
        already complete.

        Tokens come only from generate_answer_node. The paths with no LLM call (the
        refusal, the retrieval fallback) emit the whole text as one `token` instead,
        so a client can always just concatenate tokens.

        :param user_id:   Authenticated caller's id. Required for the same reason as in
                          ask(): it namespaces the checkpoint thread.
        :raises ValueError: if query is empty, or thread_id is missing
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if not thread_id:
            raise ValueError("thread_id is required — the graph is checkpointed and needs a conversation id.")

        state_input = self._initial_state(query, user_id)
        runtime_context = self._runtime_context()
        config = {"configurable": {"thread_id": f"{user_id}:{thread_id}"}}
        logger.info(f"Streaming graph for user_id={user_id}")

        # The accumulated final state. astream gives per-node updates rather than the
        # finished state, so rebuild it here: node updates overwrite their keys, except
        # `messages`, which LangGraph appends to via the same reducer the graph uses.
        final: dict = dict(state_input)
        streamed_tokens = False
        seq = 0
        # Nodes run one at a time, so time since the last boundary is this node's duration.
        last_tick = time.perf_counter()

        async for mode, chunk in self.graph.astream(
            state_input,
            context=runtime_context,
            config=config,
            stream_mode=["updates", "messages"],
        ):
            if mode == "messages":
                message_chunk, metadata = chunk
                # Every LLM in the graph streams through here — the scope classifier,
                # the grader, the rewriter. Only the final answer belongs in the UI.
                if metadata.get("langgraph_node") != "generate_answer_node":
                    continue
                # This feed carries both per-token AIMessageChunks and the finished
                # AIMessage the node returns. Taking both would send the answer twice.
                if not isinstance(message_chunk, AIMessageChunk):
                    continue
                text = getattr(message_chunk, "content", "")
                if isinstance(text, str) and text:
                    streamed_tokens = True
                    yield {"type": "token", "text": text}
            elif mode == "updates":
                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    for key, value in update.items():
                        if key == "messages":
                            final["messages"] = add_messages(final["messages"], value)
                        else:
                            final[key] = value

                    now = time.perf_counter()
                    duration_ms = int((now - last_tick) * 1000)
                    last_tick = now

                    for event in self._step_events(node_name, update, duration_ms):
                        seq += 1
                        event["id"] = f"{node_name}-{seq}"
                        yield event

        answer = self._extract_answer(final)
        if not streamed_tokens:
            yield {"type": "token", "text": answer}

        sources_detailed = self._extract_sources(final)
        yield {
            "type": "final",
            "query": query,
            "answer": answer,
            # Rich objects, unlike /agentic_ask where `sources` is the flat URLs.
            "sources": sources_detailed,
            "reasoning_steps": self._extract_reasoning_steps(final),
            "chunks_used": len(sources_detailed),
            "retrieval_attempts": final.get("retrieval_attempts", 0),
            "search_mode": "agentic",
        }

    def _step_events(self, node_name: str, update: dict, duration_ms: int) -> list[dict[str, Any]]:
        """Build the trace-rail events for one finished node.

        A list because one node can report two things (scope_and_route: its score and
        its routing choice). `id` is added by the caller, which owns the counter.
        Labels mirror _extract_reasoning_steps so the live trace and the final
        `reasoning_steps` describe a run the same way.
        """

        def step(label: str, status: str = "success", **extra: Any) -> dict[str, Any]:
            return {
                "type": "step_end",
                "node": node_name,
                "phase": NODE_PHASES.get(node_name, "other"),
                "label": label,
                "status": status,
                "duration_ms": duration_ms,
                **extra,
            }

        if node_name == "condense_followup_node":
            # Returns {} unless it actually rewrote a follow-up.
            if not update.get("messages"):
                return []
            return [step("Rewrote the follow-up as a standalone question", "info")]

        if node_name == "scope_and_route_node":
            events = []
            guardrail = update.get("guardrail_result")
            if guardrail:
                in_scope = guardrail.score >= self.graph_config.guardrail_threshold
                events.append(
                    step(
                        f"Validated query scope (score: {guardrail.score}/100)",
                        "success" if in_scope else "warning",
                        detail=guardrail.reason,
                    )
                )
            # Only report a tool choice for a query that passed the threshold.
            if update.get("tool_selection") and guardrail and guardrail.score >= self.graph_config.guardrail_threshold:
                live = update["tool_selection"] == "fetch_live_papers"
                events.append(
                    {
                        **step(
                            "Chose to search arXiv for new papers" if live else "Chose to search the local paper corpus",
                            "info",
                        ),
                        "phase": "route",
                        "duration_ms": 0,  # the LLM call is billed to the step above
                    }
                )
            return events

        if node_name == "out_of_scope_node":
            return [step("Declined — outside the scope of the paper corpus", "info")]

        if node_name == "translate_query_node":
            arxiv_query = update.get("arxiv_search_query")
            if not arxiv_query:
                return []
            return [
                step(
                    "Built an arXiv query",
                    "info",
                    detail=update.get("live_fetch_topic_label") or None,
                    items=[{"kind": "query", "text": arxiv_query}],
                )
            ]

        if node_name == "tool_retrieve":
            return self._tool_step(update, step)

        if node_name == "live_fetch_summary_node":
            return [step(line, "info") for line in update.get("live_fetch_log", [])]

        if node_name == "retrieve_node":
            attempts = update.get("retrieval_attempts")
            if attempts:
                return [step(f"Retrieved documents ({attempts} attempt(s))")]
            # No counter means the attempt cap was hit and the fallback message was written.
            return [step("No relevant papers found — returned a fallback message", "warning")]

        if node_name == "grade_document_node":
            grading = update.get("grading_results", [])
            relevant = sum(1 for g in grading if g.is_relevant)
            sources = update.get("relevant_sources") or []
            return [
                step(
                    f"Graded documents ({relevant} relevant)",
                    "success" if relevant else "warning",
                    detail=grading[0].reasoning if grading else None,
                    items=[
                        {
                            "kind": "chunk",
                            "title": s.title,
                            "arxiv_id": s.arxiv_id,
                            "relevance_score": s.relevance_score,
                        }
                        for s in sources
                    ],
                )
            ]

        if node_name == "rewrite_query_node":
            rewritten = update.get("rewritten_query")
            return [
                step(
                    "Rewrote the query for better results",
                    "info",
                    items=[{"kind": "query", "text": rewritten}] if rewritten else None,
                )
            ]

        if node_name == "generate_answer_node":
            return [step("Generated answer from context")]

        return []

    @staticmethod
    def _tool_step(update: dict, step) -> list[dict[str, Any]]:
        """Step for the shared ToolNode — which tool ran is only on the ToolMessage."""
        messages = update.get("messages") or []
        tool_msg = next((m for m in messages if isinstance(m, ToolMessage)), None)
        if tool_msg is None:
            return []

        if getattr(tool_msg, "name", "") == "fetch_live_papers":
            # The counts arrive with live_fetch_summary_node's log lines.
            return [step("Fetched papers from arXiv", "info")]

        docs = getattr(tool_msg, "artifact", None) or []
        # One Document per chunk; group them by paper.
        papers: dict[str, dict[str, Any]] = {}
        for doc in docs:
            meta = getattr(doc, "metadata", {}) or {}
            arxiv_id = meta.get("arxiv_id", "")
            entry = papers.setdefault(
                arxiv_id,
                {
                    "kind": "paper",
                    "title": meta.get("title", ""),
                    "arxiv_id": arxiv_id,
                    "score": meta.get("score", 0.0),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
            entry["score"] = max(entry["score"], meta.get("score", 0.0))

        label = f"Searched the corpus ({len(docs)} chunks from {len(papers)} papers)"
        return [step(label, "success" if docs else "warning", items=list(papers.values()))]

    @staticmethod
    def _extract_answer(result: dict) -> str:
        """Walk messages backwards to find the final AIMessage from the agent."""
        for msg in reversed(result.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content:
                return msg.content
        return "No answer generated."

    @staticmethod
    def _extract_sources(result: dict) -> list:
        """
        This method is used for extracting the sources from the generated answer
        """
        sources = []
        relevant_sources = result.get("relevant_sources", [])

        for source in relevant_sources:
            if hasattr(source, "to_dict"):
                sources.append(source.to_dict())
            elif isinstance(source, dict):
                sources.append(source)

        return sources

    @staticmethod
    def _extract_reasoning_steps(result: dict) -> list[str]:
        """Extract reasoning steps from graph result."""
        steps = []
        retrieval_attempts = result.get("retrieval_attempts", 0)
        guardrail_result = result.get("guardrail_result")
        grading_results = result.get("grading_results", [])

        if guardrail_result:
            steps.append(f"Validated query scope (score: {guardrail_result.score}/100)")

        # Live-fetch progress, written by finalize_live_fetch. Listed before retrieval
        # because the fetch happens first when it happens at all.
        steps.extend(result.get("live_fetch_log", []))

        if retrieval_attempts > 0:
            steps.append(f"Retrieved documents ({retrieval_attempts} attempt(s))")

        relevant_count = sum(1 for g in grading_results if g.is_relevant)
        if grading_results:
            steps.append(f"Graded documents ({relevant_count} relevant)")

        if result.get("rewritten_query"):
            steps.append("Rewritten query for better results")

        # Name the step that actually ran. Appending "Generated answer from context"
        # unconditionally claimed a generation even when the graph ended on the
        # out-of-scope refusal or the retrieval-exhausted fallback.
        if retrieval_attempts == 0 and not grading_results:
            steps.append("Declined — outside the scope of the paper corpus")
        elif grading_results and relevant_count == 0:
            steps.append("No relevant papers found — returned a fallback message")
        else:
            steps.append("Generated answer from context")

        return steps
