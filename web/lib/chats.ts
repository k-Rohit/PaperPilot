/**
 * Chat history, kept in localStorage.
 *
 * Nothing here talks to the backend. A chat's `id` doubles as the backend
 * `thread_id`, which the API namespaces per user before using it as a LangGraph
 * checkpoint key — so a chat is only resumable by the user who created it.
 */

import type { AgentStep, Source } from "@/lib/api";

const STORAGE_KEY = "paperpilot.chats.v1";

/** "quick" → /ask (one-shot RAG). "agent" → /agentic_ask (graph with a trace). */
export type Mode = "quick" | "agent";

export type ChatMessage =
  | { id: string; role: "user"; text: string; at: number }
  | {
      id: string;
      role: "assistant";
      text: string;
      at: number;
      mode: Mode;
      steps?: AgentStep[];
      /** Rich source objects — the agent path returns these. */
      sources?: Source[];
      /** Bare PDF URLs — the quick path returns only these. */
      sourceUrls?: string[];
      elapsedMs?: number;
      error?: string;
    };

export type Chat = {
  id: string;
  title: string;
  mode: Mode;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
};

/** Random id for chats and messages. Also used as the backend thread_id. */
export function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/** First line of the question, trimmed to something that fits a sidebar row. */
export function titleFrom(query: string): string {
  const line = query.trim().split("\n")[0].trim();
  if (!line) return "New chat";
  return line.length > 48 ? `${line.slice(0, 48).trimEnd()}…` : line;
}

/**
 * Read saved chats, newest first.
 *
 * Returns [] rather than throwing on anything unexpected — bad JSON, a stale
 * schema from an older build, or localStorage being unavailable (SSR, private
 * browsing). Losing chat history is survivable; a crashed page is not.
 */
export function loadChats(): Chat[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return (parsed as Chat[])
      .filter((c) => c && typeof c.id === "string" && Array.isArray(c.messages))
      .sort((a, b) => b.updatedAt - a.updatedAt);
  } catch {
    return [];
  }
}

/** Persist chats. Silently gives up if the quota is full or storage is blocked. */
export function saveChats(chats: Chat[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  } catch {
    /* quota exceeded or storage disabled — history is best-effort */
  }
}
