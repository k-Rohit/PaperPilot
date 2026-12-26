"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { AnimatePresence, motion } from "motion/react";
import { ArrowUp, Check, Copy, History, MessageSquarePlus, Square, Trash2, Workflow, Zap } from "lucide-react";
import { AgentTrace } from "@/components/AgentTrace";
import { LogoMark } from "@/components/Logo";
import { Markdown } from "@/components/Markdown";
import { SourceCard, UrlSourceList } from "@/components/SourceCard";
import { ApiError, agenticAsk, quickAsk, streamAgent, type AgentStep } from "@/lib/api";
import { loadChats, newId, saveChats, titleFrom, type Chat, type ChatMessage, type Mode } from "@/lib/chats";
import { relTime, seconds } from "@/lib/format";

type AssistantMsg = Extract<ChatMessage, { role: "assistant" }>;

// Verified against the live corpus (2026-12-26): each returns a solid, cited
// answer. Kept to single-concept "what/how" questions — comparisons and
// canonical "what is LoRA/RAG" questions retrieve poorly until landmark papers
// are seeded.
const SUGGESTIONS = [
  { title: "Explain a method", prompt: "What are mixture-of-experts models and why are they efficient?" },
  { title: "Understand alignment", prompt: "How are large language models aligned with human preferences?" },
  { title: "Survey a topic", prompt: "What techniques reduce hallucination in language models?" },
  { title: "Dig into an idea", prompt: "How can a language model retrieve information without a separate retriever?" },
];

/* ── Mode switch ───────────────────────────────────────────────────── */
function ModeSwitch({ mode, onChange, disabled }: { mode: Mode; onChange: (m: Mode) => void; disabled?: boolean }) {
  const options: { key: Mode; label: string; icon: typeof Zap; hint: string }[] = [
    { key: "agent", label: "Agent", icon: Workflow, hint: "Multi-step research with a live trace" },
    { key: "quick", label: "Quick", icon: Zap, hint: "One search, one answer" },
  ];
  return (
    <div className="inline-flex rounded-lg border border-line bg-surface p-0.5">
      {options.map(({ key, label, icon: Icon, hint }) => (
        <button key={key} disabled={disabled} title={hint} onClick={() => onChange(key)} className={`relative flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] transition disabled:cursor-not-allowed ${mode === key ? "text-accent-ink" : "text-muted hover:text-ink"}`}>
          {mode === key && <motion.span layoutId="mode-pill" className="absolute inset-0 rounded-md bg-accent" transition={{ type: "spring", bounce: 0.2, duration: 0.4 }} />}
          <Icon className="relative h-3.5 w-3.5" />
          <span className="relative font-medium">{label}</span>
        </button>
      ))}
    </div>
  );
}

/* ── One assistant turn ────────────────────────────────────────────── */
function AssistantTurn({ msg, streaming }: { msg: AssistantMsg; streaming: boolean }) {
  const [copied, setCopied] = useState(false);
  const thinking = streaming && !msg.text;
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="flex gap-3">
      <LogoMark className="mt-0.5 h-7 w-7 shrink-0" />
      <div className="min-w-0 flex-1 space-y-3">
        {msg.mode === "agent" && (msg.steps?.length || streaming) ? <AgentTrace steps={msg.steps ?? []} running={streaming && !msg.text} elapsedMs={msg.elapsedMs} /> : null}

        {msg.mode === "quick" && thinking && (
          <div className="flex items-center gap-2 text-sm">
            <motion.span className="h-2 w-2 rounded-full bg-accent" animate={{ opacity: [1, 0.3, 1] }} transition={{ duration: 1, repeat: Infinity }} />
            <span className="shimmer-text font-medium">Searching the library and writing an answer…</span>
          </div>
        )}

        {msg.error && <div className="rounded-lg border border-danger/30 bg-danger-soft px-4 py-3 text-sm text-ink">{msg.error}</div>}

        {msg.text && <Markdown text={msg.text} streaming={streaming} />}

        {!streaming && msg.sources && msg.sources.length > 0 && (
          <div>
            <p className="mb-2 text-xs font-semibold uppercase tracking-[0.16em] text-muted">Sources</p>
            <div className="grid gap-2 sm:grid-cols-2">
              {msg.sources.map((s, i) => (
                <SourceCard key={`${s.arxiv_id}-${i}`} source={s} index={i} />
              ))}
            </div>
          </div>
        )}
        {!streaming && msg.sourceUrls && msg.sourceUrls.length > 0 && (
          <div>
            <p className="mb-2 text-xs font-semibold uppercase tracking-[0.16em] text-muted">Sources</p>
            <UrlSourceList urls={msg.sourceUrls} />
          </div>
        )}

        {!streaming && msg.text && (
          <div className="flex items-center gap-3 text-[11.5px] text-faint">
            <button
              onClick={() => {
                navigator.clipboard?.writeText(msg.text).then(() => {
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                });
              }}
              className="inline-flex items-center gap-1 rounded px-1.5 py-1 hover:bg-surface hover:text-ink"
            >
              {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />} {copied ? "Copied" : "Copy"}
            </button>
            <span>{msg.mode === "agent" ? "Agent" : "Quick"} answer</span>
            {msg.elapsedMs ? <span>· {seconds(msg.elapsedMs)}</span> : null}
          </div>
        )}
      </div>
    </motion.div>
  );
}

/* ── Page ──────────────────────────────────────────────────────────── */
export function ChatApp() {
  const params = useSearchParams();
  const router = useRouter();
  const [chats, setChats] = useState<Chat[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [mode, setMode] = useState<Mode>("agent");
  const [input, setInput] = useState("");
  const [busyMsgId, setBusyMsgId] = useState<string | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const loaded = useRef(false);

  useEffect(() => {
    setChats(loadChats());
    loaded.current = true;
  }, []);

  // Prefill from "Ask about this paper" links (?q=...). The user still presses send.
  useEffect(() => {
    const q = params.get("q");
    if (q) {
      setActiveId(null);
      setInput(q);
      router.replace("/chat");
      setTimeout(() => inputRef.current?.focus(), 50);
    }
  }, [params, router]);

  // Persist once a turn has finished (not on every streamed token).
  useEffect(() => {
    if (loaded.current && !busyMsgId) saveChats(chats);
  }, [chats, busyMsgId]);

  const active = chats.find((c) => c.id === activeId) ?? null;

  // Keep the newest content in view while the agent streams.
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 240;
    if (nearBottom || busyMsgId) el.scrollTo({ top: el.scrollHeight, behavior: busyMsgId ? "auto" : "smooth" });
  }, [active?.messages, busyMsgId]);

  // Auto-grow the textarea
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [input]);

  const patchAssistant = useCallback((chatId: string, msgId: string, fn: (m: AssistantMsg) => AssistantMsg) => {
    setChats((prev) =>
      prev.map((c) =>
        c.id !== chatId ? c : { ...c, updatedAt: Date.now(), messages: c.messages.map((m) => (m.id === msgId && m.role === "assistant" ? fn(m) : m)) },
      ),
    );
  }, []);

  const send = useCallback(
    async (text: string) => {
      const query = text.trim();
      if (!query || busyMsgId) return;

      let chatId = activeId;
      const chatMode: Mode = active?.mode ?? mode;
      const userMsg: ChatMessage = { id: newId(), role: "user", text: query, at: Date.now() };
      const botMsg: AssistantMsg = { id: newId(), role: "assistant", text: "", at: Date.now(), mode: chatMode, steps: [] };

      if (!chatId) {
        chatId = newId(); // doubles as the backend thread_id
        const chat: Chat = { id: chatId, title: titleFrom(query), mode: chatMode, createdAt: Date.now(), updatedAt: Date.now(), messages: [userMsg, botMsg] };
        setChats((prev) => [chat, ...prev]);
        setActiveId(chatId);
      } else {
        const id = chatId;
        setChats((prev) => prev.map((c) => (c.id === id ? { ...c, updatedAt: Date.now(), messages: [...c.messages, userMsg, botMsg] } : c)));
      }
      setInput("");
      setBusyMsgId(botMsg.id);

      const started = performance.now();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const cid = chatId;
      const patch = (fn: (m: AssistantMsg) => AssistantMsg) => patchAssistant(cid, botMsg.id, fn);
      const settleSteps = (steps: AgentStep[] = []) => steps.map((s) => (s.status === "running" ? { ...s, status: "success" as const } : s));

      try {
        if (chatMode === "quick") {
          const res = await quickAsk(query, cid);
          patch((m) => ({ ...m, text: res.answer, sourceUrls: res.sources, elapsedMs: Math.round(performance.now() - started) }));
        } else {
          try {
            await streamAgent(
              query,
              cid,
              (ev) => {
                if (ev.type === "step_start") {
                  patch((m) => ({ ...m, steps: [...(m.steps ?? []), { id: ev.id, node: ev.node, phase: ev.phase, label: ev.label, status: "running", startedAt: Date.now() }] }));
                } else if (ev.type === "step_end") {
                  patch((m) => {
                    const steps = m.steps ?? [];
                    const done: AgentStep = { id: ev.id, node: ev.node, phase: ev.phase, label: ev.label, detail: ev.detail, items: ev.items, status: ev.status, duration_ms: ev.duration_ms };
                    return { ...m, steps: steps.some((s) => s.id === ev.id) ? steps.map((s) => (s.id === ev.id ? done : s)) : [...steps, done] };
                  });
                } else if (ev.type === "token") {
                  patch((m) => ({ ...m, text: m.text + ev.text }));
                } else if (ev.type === "final") {
                  patch((m) => ({ ...m, text: ev.answer, sources: ev.sources, steps: settleSteps(m.steps), elapsedMs: Math.round(performance.now() - started) }));
                } else if (ev.type === "error") {
                  patch((m) => ({ ...m, error: ev.message, steps: settleSteps(m.steps) }));
                }
              },
              ctrl.signal,
            );
          } catch (e) {
            // Older backend without the stream endpoint: fall back to the one-shot agent call.
            if (e instanceof ApiError && e.status === 404) {
              const res = await agenticAsk(query, cid);
              patch((m) => ({
                ...m,
                text: res.answer,
                sources: res.sources_detailed,
                elapsedMs: Math.round(performance.now() - started),
                steps: res.reasoning_steps.map((label, i) => ({ id: `r${i}`, node: "step", phase: "other", label, status: "success" })),
              }));
            } else throw e;
          }
        }
      } catch (e) {
        const aborted = (e as Error).name === "AbortError";
        patch((m) => ({ ...m, steps: settleSteps(m.steps), error: aborted ? "Stopped." : e instanceof ApiError ? e.message : "Something went wrong while answering." }));
      } finally {
        abortRef.current = null;
        setBusyMsgId(null);
      }
    },
    [active?.mode, activeId, busyMsgId, mode, patchAssistant],
  );

  const startNew = () => {
    if (busyMsgId) return;
    setActiveId(null);
    setInput("");
    setShowHistory(false);
    inputRef.current?.focus();
  };

  const remove = (id: string) => {
    setChats((prev) => prev.filter((c) => c.id !== id));
    if (id === activeId) setActiveId(null);
  };

  const currentMode = active?.mode ?? mode;

  return (
    <div className="flex h-[calc(100dvh-4rem)] overflow-hidden">
      {/* Sidebar */}
      <aside className={`${showHistory ? "fixed inset-y-16 left-0 z-30 flex shadow-xl" : "hidden"} w-72 shrink-0 flex-col border-r border-line bg-surface-2 md:static md:flex md:shadow-none`}>
        <div className="p-3">
          <button onClick={startNew} disabled={!!busyMsgId} className="flex w-full items-center justify-center gap-2 rounded-lg border border-line bg-surface px-3 py-2.5 text-sm font-medium text-ink shadow-sm transition hover:border-accent/40 disabled:opacity-50">
            <MessageSquarePlus className="h-4 w-4" /> New research chat
          </button>
        </div>
        <p className="px-4 pb-1 pt-2 text-[11px] font-semibold uppercase tracking-[0.16em] text-faint">Conversations</p>
        <div className="scrollbar-thin flex-1 overflow-y-auto px-2 pb-3">
          {chats.length === 0 && <p className="px-2 py-3 text-[13px] text-faint">Your chats are saved in this browser.</p>}
          <AnimatePresence initial={false}>
            {chats.map((c) => (
              <motion.div key={c.id} layout initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, height: 0 }} className="group relative">
                <button
                  onClick={() => {
                    if (busyMsgId) return;
                    setActiveId(c.id);
                    setShowHistory(false);
                  }}
                  className={`w-full rounded-lg px-3 py-2.5 text-left transition ${c.id === activeId ? "bg-surface shadow-sm ring-1 ring-line" : "hover:bg-surface/70"}`}
                >
                  <span className="block truncate pr-6 text-[13.5px] text-ink">{c.title}</span>
                  <span className="mt-0.5 flex items-center gap-1.5 text-[11.5px] text-faint">
                    {c.mode === "agent" ? <Workflow className="h-3 w-3" /> : <Zap className="h-3 w-3" />}
                    {relTime(c.updatedAt)} · {Math.ceil(c.messages.length / 2)} turn{c.messages.length > 2 ? "s" : ""}
                  </span>
                </button>
                <button onClick={() => remove(c.id)} className="absolute right-2 top-2.5 rounded p-1 text-faint opacity-0 transition hover:bg-danger-soft hover:text-danger group-hover:opacity-100" aria-label="Delete conversation">
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </motion.div>
            ))}
          </AnimatePresence>
        </div>
      </aside>

      {/* Main column */}
      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center justify-between gap-3 border-b border-line px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2">
            <button onClick={() => setShowHistory((s) => !s)} className="rounded-md p-1.5 text-muted hover:bg-surface md:hidden" aria-label="Show conversations">
              <History className="h-4 w-4" />
            </button>
            <h1 className="truncate font-serif text-[17px] font-semibold text-ink">{active?.title ?? "New research chat"}</h1>
          </div>
          <ModeSwitch mode={currentMode} onChange={setMode} disabled={!!active || !!busyMsgId} />
        </div>

        <div ref={scrollRef} className="scrollbar-thin flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl px-5 py-8">
            {!active ? (
              <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="pt-[8vh] text-center">
                <LogoMark className="mx-auto h-12 w-12" />
                <h2 className="mt-5 font-serif text-3xl font-semibold tracking-tight text-ink">What would you like to research?</h2>
                <p className="mx-auto mt-2 max-w-md text-muted">
                  {currentMode === "agent" ? "The agent searches your library, checks what it finds, and shows every step as it works." : "Quick mode runs one hybrid search and answers straight away."}
                </p>
                <div className="mt-10 grid gap-3 text-left sm:grid-cols-2">
                  {SUGGESTIONS.map((s, i) => (
                    <motion.button
                      key={s.title}
                      initial={{ opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: 0.1 + i * 0.06 }}
                      onClick={() => send(s.prompt)}
                      className="group rounded-xl border border-line bg-surface p-4 transition hover:-translate-y-0.5 hover:border-accent/40 hover:shadow-md"
                    >
                      <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-accent">{s.title}</span>
                      <span className="mt-1.5 block text-[14px] leading-snug text-ink">{s.prompt}</span>
                    </motion.button>
                  ))}
                </div>
              </motion.div>
            ) : (
              <div className="space-y-8">
                {active.messages.map((m) =>
                  m.role === "user" ? (
                    <motion.div key={m.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="flex justify-end">
                      <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-accent px-4 py-2.5 text-[15px] leading-relaxed text-accent-ink shadow-sm">{m.text}</div>
                    </motion.div>
                  ) : (
                    <AssistantTurn key={m.id} msg={m} streaming={m.id === busyMsgId} />
                  ),
                )}
              </div>
            )}
          </div>
        </div>

        {/* Composer */}
        <div className="border-t border-line bg-paper/90 px-5 pb-5 pt-3 backdrop-blur">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(input);
            }}
            className="mx-auto max-w-3xl"
          >
            <div className="flex items-end gap-2 rounded-2xl border border-line bg-surface p-2 shadow-sm transition focus-within:border-accent/50 focus-within:ring-4 focus-within:ring-accent/10">
              <textarea
                ref={inputRef}
                value={input}
                rows={1}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    send(input);
                  }
                }}
                placeholder={active ? "Ask a follow-up…" : "Ask about a method, a paper, or a research topic…"}
                className="max-h-[200px] flex-1 resize-none bg-transparent px-2 py-2 text-[15px] text-ink outline-none placeholder:text-faint"
              />
              {busyMsgId ? (
                <button type="button" onClick={() => abortRef.current?.abort()} className="flex h-9 w-9 items-center justify-center rounded-xl bg-ink text-paper transition hover:opacity-80" aria-label="Stop">
                  <Square className="h-3.5 w-3.5 fill-current" />
                </button>
              ) : (
                <button type="submit" disabled={!input.trim()} className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent text-accent-ink transition hover:opacity-90 disabled:opacity-30" aria-label="Send">
                  <ArrowUp className="h-4 w-4" />
                </button>
              )}
            </div>
            <p className="mt-2 text-center text-[11.5px] text-faint">Answers come only from papers in your library, plus any the agent fetches from arXiv. Check the sources.</p>
          </form>
        </div>
      </section>
    </div>
  );
}
