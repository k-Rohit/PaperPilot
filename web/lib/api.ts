/**
 * The only module that talks to the FastAPI backend.
 *
 * Every endpoint except /health requires a Supabase access token: the API
 * verifies it against Supabase's public JWKS and 401s without one. Login isn't
 * built yet, so the token is injected via setAuthToken() — see getToken().
 */

const BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");
const API = `${BASE}/api/v1`;

/* ── Auth ───────────────────────────────────────────────────────────────
 * Deliberately not coupled to Supabase's SDK: this file only needs the token
 * string. When login lands, call setAuthToken(session.access_token) once and
 * nothing else here changes. */

const TOKEN_KEY = "paperpilot.token";
let token: string | null = null;

/** Store the caller's access token (and remember it across reloads). */
export function setAuthToken(value: string | null): void {
  token = value;
  if (typeof window === "undefined") return;
  if (value) window.localStorage.setItem(TOKEN_KEY, value);
  else window.localStorage.removeItem(TOKEN_KEY);
}

function getToken(): string | null {
  if (token) return token;
  if (typeof window === "undefined") return null;
  token = window.localStorage.getItem(TOKEN_KEY);
  return token;
}

/* ── Errors ─────────────────────────────────────────────────────────── */

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    /** Seconds until the daily quota resets — only set on a 429. */
    readonly retryAfter?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/* ── Types mirroring the backend schemas ────────────────────────────── */

/**
 * Which stage of the real LangGraph a step belongs to. These map onto the nodes
 * in src/services/agents/nodes/, so the rail reflects the actual graph:
 *   understand → guardrail_node, out_of_scope_node
 *   route      → tool_router_node, translate_query_node
 *   retrieve   → retrieve_node, tool_retrieve, live_fetch_call/summary_node
 *   grade      → grade_document_node, rewrite_query_node
 *   answer     → generate_answer_node
 *   other      → condense_followup_node and anything unclassified
 */
export type Phase = "understand" | "route" | "retrieve" | "grade" | "answer" | "other";

export type StepItem =
  | { kind: "query"; text: string }
  /** A paper the retriever hit, with how many of its chunks came back. */
  | { kind: "paper"; title: string; arxiv_id: string; score: number; chunks?: number }
  /** A single graded chunk. */
  | { kind: "chunk"; title: string; arxiv_id: string; relevance_score: number };

export type AgentStep = {
  id: string;
  node: string;
  phase: Phase;
  label: string;
  /** AgentTrace renders an icon per state; keep these in step with its `map`. */
  status: "running" | "success" | "warning" | "info" | "error";
  detail?: string;
  items?: StepItem[];
  duration_ms?: number;
  /** Set client-side while a step is still running, so the timer can tick. */
  startedAt?: number;
};

/** One retrieved chunk, as /agentic_ask returns it in `sources_detailed`. */
export type Source = {
  arxiv_id: string;
  title: string;
  url: string;
  authors?: string[];
  relevance_score: number;
};

export type Paper = {
  arxiv_id: string;
  title: string;
  authors: string[];
  abstract: string;
  categories: string[];
  published_date: string;
  pdf_url: string;
  pdf_processed: boolean;
};

export type PaperDetail = Paper & {
  sections: { title: string; preview: string }[];
  parser_used?: string | null;
  reference_count?: number;
  text_length?: number;
  created_at?: string;
};

export type PaperList = { items: Paper[]; total: number };

export type LibraryStats = {
  total_papers: number;
  processed_papers: number;
  /** {category: count}, busiest first — Library.tsx does Object.entries(...).slice(0, 14). */
  categories: Record<string, number>;
  latest_published: string | null;
};

export type AskResult = { query: string; answer: string; sources: string[]; chunks_used: number };

export type AgenticAskResult = AskResult & {
  sources_detailed: Source[];
  reasoning_steps: string[];
  retrieval_attempts: number;
};

export type Health = { status: string };

/* ── Core request helper ────────────────────────────────────────────── */

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  if (init.body) headers.set("Content-Type", "application/json");

  const jwt = getToken();
  if (jwt) headers.set("Authorization", `Bearer ${jwt}`);

  let res: Response;
  try {
    res = await fetch(`${API}${path}`, { ...init, headers });
  } catch (e) {
    // AbortError must propagate untouched — callers check e.name for it.
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Cannot reach the API. Is it running?");
  }

  if (!res.ok) throw await toApiError(res);
  return (await res.json()) as T;
}

/** Turn a failed Response into an ApiError with a message worth showing. */
async function toApiError(res: Response): Promise<ApiError> {
  let detail = "";
  try {
    const body = await res.json();
    // FastAPI puts the message in `detail`; validation errors make it a list.
    detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail ?? "");
  } catch {
    /* non-JSON error body */
  }

  if (res.status === 401) return new ApiError(401, detail || "Please sign in to continue.");
  if (res.status === 429) {
    const retryAfter = Number(res.headers.get("Retry-After")) || undefined;
    return new ApiError(429, detail || "Daily request limit reached.", retryAfter);
  }
  if (res.status === 404) return new ApiError(404, detail || "Not found.");
  return new ApiError(res.status, detail || `Request failed (${res.status}).`);
}

/* ── Endpoints that exist today ─────────────────────────────────────── */

export function getHealth(): Promise<Health> {
  return request<Health>("/health");
}

/** One-shot RAG: retrieve → ground → answer. */
export function quickAsk(query: string, threadId: string, signal?: AbortSignal): Promise<AskResult> {
  return request<AskResult>("/ask", {
    method: "POST",
    body: JSON.stringify({ query, thread_id: threadId }),
    signal,
  });
}

/** The LangGraph agent, non-streaming. */
export function agenticAsk(query: string, threadId: string, signal?: AbortSignal): Promise<AgenticAskResult> {
  return request<AgenticAskResult>("/agentic_ask", {
    method: "POST",
    body: JSON.stringify({ query, thread_id: threadId }),
    signal,
  });
}

/* ── Streaming agent run (SSE) ──────────────────────────────────────── */

/**
 * One event from POST /agentic_ask/stream, built in AgenticRag._step_events.
 *
 * `step_start` is never sent: LangGraph reports a node when it finishes, so steps
 * arrive already complete. The variant stays for a future `tasks` stream mode.
 */
export type StreamEvent =
  | { type: "step_start"; id: string; node: string; phase: Phase; label: string }
  | { type: "step_end"; id: string; node: string; phase: Phase; label: string; status: AgentStep["status"]; detail?: string; items?: StepItem[]; duration_ms?: number }
  | { type: "token"; text: string }
  | { type: "final"; answer: string; sources: Source[]; reasoning_steps?: string[]; chunks_used?: number; retrieval_attempts?: number }
  | { type: "error"; message: string };

/**
 * Run the agent and report progress as it happens.
 *
 * Not EventSource — that only does GET, and this is a POST with the query and the
 * bearer token. Throws ApiError on a failed request, so ChatApp's 404 fallback to
 * agenticAsk() still works against an older backend.
 */
export async function streamAgent(
  query: string,
  threadId: string,
  onEvent: (ev: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const headers = new Headers({ Accept: "text/event-stream", "Content-Type": "application/json" });
  const jwt = getToken();
  if (jwt) headers.set("Authorization", `Bearer ${jwt}`);

  let res: Response;
  try {
    res = await fetch(`${API}/agentic_ask/stream`, {
      method: "POST",
      headers,
      body: JSON.stringify({ query, thread_id: threadId }),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Cannot reach the API. Is it running?");
  }

  if (!res.ok) throw await toApiError(res);
  if (!res.body) throw new ApiError(0, "The server sent no response body.");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;

      // {stream: true} keeps a multi-byte character split across two packets intact.
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      // A read can end mid-frame, so hold the tail back for the next one.
      buffer = parts.pop() ?? "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        try {
          onEvent(JSON.parse(line.slice(5).trim()) as StreamEvent);
        } catch {
          console.warn("Skipped an unparseable SSE frame");
        }
      }
    }
  } finally {
    // Releases the connection when the caller aborts mid-answer.
    reader.cancel().catch(() => {});
  }
}

/* ── Endpoints the backend doesn't serve yet ────────────────────────── */

/** Needs src/routers/papers.py, which isn't merged yet. */
export function listPapers(
  params: { q?: string; category?: string; limit?: number; offset?: number } = {},
  signal?: AbortSignal,
): Promise<PaperList> {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
  }
  return request<PaperList>(`/papers${qs.toString() ? `?${qs}` : ""}`, { signal });
}

/** Needs src/routers/papers.py, which isn't merged yet. */
export function getPaper(arxivId: string, signal?: AbortSignal): Promise<PaperDetail> {
  return request<PaperDetail>(`/papers/${encodeURIComponent(arxivId)}`, { signal });
}

/** Needs src/routers/papers.py, which isn't merged yet. */
export function getStats(signal?: AbortSignal): Promise<LibraryStats> {
  return request<LibraryStats>("/papers/stats", { signal });
}
