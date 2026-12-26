"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Layers, Workflow, Zap } from "lucide-react";
import { AgentTrace } from "@/components/AgentTrace";
import type { AgentStep } from "@/lib/api";

/* A scripted, looping example of what the chat page shows live. No API calls.
   The step list mirrors the real LangGraph nodes in src/services/agents/: the
   happy path never exercises the rewrite loop, so the script takes the
   self-correcting path — grade finds too few relevant passages, the query is
   rewritten, and retrieval runs a second time (max_retrieval_attempts = 2). */

const QUESTION = "How does LoRA cut the cost of fine-tuning large models?";

type Mode = "quick" | "agent";

const AGENT_SCRIPT: Omit<AgentStep, "status" | "id">[] = [
  { node: "guardrail_node", phase: "understand", label: "Scope check passed (94/100)", detail: "A machine-learning research question, so the graph continues." },
  { node: "tool_router_node", phase: "route", label: "Routed to the ingested corpus", detail: "The library already covers this topic — no live arXiv fetch needed." },
  { node: "retrieve_node", phase: "retrieve", label: "Retrieval attempt 1 of 2", items: [{ kind: "query", text: "LoRA low-rank adaptation fine-tuning cost" }] },
  {
    node: "tool_retrieve",
    phase: "retrieve",
    label: "10 passages from 3 papers",
    items: [
      { kind: "paper", arxiv_id: "2106.09685", title: "LoRA: Low-Rank Adaptation of Large Language Models", score: 0.91, chunks: 5 },
      { kind: "paper", arxiv_id: "2305.14314", title: "QLoRA: Efficient Finetuning of Quantized LLMs", score: 0.78, chunks: 3 },
      { kind: "paper", arxiv_id: "2402.09353", title: "DoRA: Weight-Decomposed Low-Rank Adaptation", score: 0.66, chunks: 2 },
    ],
  },
  { node: "grade_document_node", phase: "grade", label: "Only 2 of 10 passages were relevant", detail: "Not enough to answer from — rewriting the query instead of guessing." },
  { node: "rewrite_query_node", phase: "grade", label: "Rewrote the query", items: [{ kind: "query", text: "LoRA trainable parameter count optimizer memory savings" }] },
  { node: "retrieve_node", phase: "retrieve", label: "Retrieval attempt 2 of 2" },
  {
    node: "tool_retrieve",
    phase: "retrieve",
    label: "9 passages from 2 papers",
    items: [
      { kind: "paper", arxiv_id: "2106.09685", title: "LoRA: Low-Rank Adaptation of Large Language Models", score: 0.94, chunks: 6 },
      { kind: "paper", arxiv_id: "2305.14314", title: "QLoRA: Efficient Finetuning of Quantized LLMs", score: 0.81, chunks: 3 },
    ],
  },
  { node: "grade_document_node", phase: "grade", label: "Passages are relevant", detail: "They describe the low-rank update and its parameter savings." },
  { node: "generate_answer_node", phase: "answer", label: "Wrote the answer from the graded passages" },
];

const ANSWER =
  "LoRA freezes the pretrained weights and learns a small low-rank update (two thin matrices) for selected layers. Only those matrices are trained, so the number of trainable parameters drops by orders of magnitude and optimizer memory shrinks with it [1]. QLoRA pushes this further by keeping the frozen base model in 4-bit precision [2].";

/* Quick mode is /ask: embed → hybrid search → one grounded LLM call. There is no
   graph, no guardrail and no grading, so it deliberately shows no step trace —
   that's exactly what the chat page does for this mode. */
const QUICK_FACTS = [
  "Embedded the question (OpenAI, 1024-dim)",
  "Hybrid search over the chunked corpus — dense + sparse, top 5",
  "One grounded LLM call over those 5 passages",
];

export function TraceDemo() {
  const [mode, setMode] = useState<Mode>("agent");
  const [tick, setTick] = useState(0);

  const script = mode === "agent" ? AGENT_SCRIPT : [];
  const stepTicks = script.length * 2;
  const answerTicks = mode === "agent" ? 8 : 10;
  const total = stepTicks + answerTicks;

  // Restart the loop whenever the mode changes, so a switch reads cleanly.
  useEffect(() => setTick(0), [mode]);

  useEffect(() => {
    const t = setInterval(() => setTick((n) => (n + 1) % (total + 4)), mode === "agent" ? 600 : 700);
    return () => clearInterval(t);
  }, [total, mode]);

  // Every step takes two ticks: running, then done.
  const steps: AgentStep[] = script.slice(0, Math.min(script.length, Math.ceil(tick / 2))).map((s, i) => ({
    ...s,
    id: `demo-${i}`,
    // The grade step that triggers the rewrite settles as a warning, not a
    // success — it found passages, they just weren't good enough.
    status: tick > i * 2 + 1 ? (s.node === "grade_document_node" && s.label.startsWith("Only") ? "warning" : "success") : "running",
    duration_ms: tick > i * 2 + 1 ? 400 + ((i * 377) % 900) : undefined,
    startedAt: Date.now() - 300,
  }));

  const running = tick < stepTicks;
  const answerChars = running ? 0 : Math.min(ANSWER.length, (tick - stepTicks) * 60);
  const factsShown = mode === "quick" ? Math.min(QUICK_FACTS.length, Math.ceil(tick / 2)) : 0;

  return (
    <div className="relative">
      <div className="absolute -inset-6 -z-10 rounded-[2rem] bg-gradient-to-br from-accent-soft via-transparent to-transparent blur-2xl" />
      <div className="rounded-2xl border border-line bg-surface-2 p-4 shadow-[0_30px_80px_-40px_rgba(44,74,124,0.45)]">
        <div className="mb-3 flex items-center justify-between">
          <span className="flex gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-line" />
            <span className="h-2.5 w-2.5 rounded-full bg-line" />
            <span className="h-2.5 w-2.5 rounded-full bg-line" />
          </span>
          <ModeToggle mode={mode} onChange={setMode} />
        </div>

        <div className="mb-3 ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-accent px-3.5 py-2 text-[13.5px] text-accent-ink">{QUESTION}</div>

        {/* Fixed height + overflow-hidden so the growing/resetting script never
            changes the card's size and shoves the page below it. (min-height only
            set a floor — on phones the narrower card wraps and grows past it.)
            Taller on phones since content wraps more; bottom-anchored there so the
            latest steps and the answer stay visible as older steps scroll off top. */}
        <div className="flex h-[38rem] flex-col justify-end overflow-hidden sm:h-[30rem] sm:justify-start">
          {mode === "agent" ? (
            <AgentTrace steps={steps} running={running} elapsedMs={4200} />
          ) : (
            <ul className="space-y-1.5">
              {QUICK_FACTS.slice(0, factsShown).map((fact) => (
                <motion.li
                  key={fact}
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  className="flex items-start gap-2 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-[12.5px] text-muted"
                >
                  <Layers className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" />
                  {fact}
                </motion.li>
              ))}
              {factsShown === QUICK_FACTS.length && <li className="px-1 pt-1 text-[11.5px] text-faint">No guardrail, no grading, no retries — one pass, then the answer.</li>}
            </ul>
          )}

          <AnimatePresence>
            {answerChars > 0 && (
              <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="mt-3 px-1 text-[13.5px] leading-relaxed text-ink">
                {ANSWER.slice(0, answerChars)}
                {answerChars < ANSWER.length && <span className="caret" />}
              </motion.p>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}

function ModeToggle({ mode, onChange }: { mode: Mode; onChange: (m: Mode) => void }) {
  const options: { key: Mode; label: string; icon: typeof Zap }[] = [
    { key: "quick", label: "Quick", icon: Zap },
    { key: "agent", label: "Agent", icon: Workflow },
  ];
  return (
    <div className="flex items-center gap-0.5 rounded-full border border-line bg-surface p-0.5">
      {options.map(({ key, label, icon: Icon }) => (
        <button
          key={key}
          type="button"
          onClick={() => onChange(key)}
          aria-pressed={mode === key}
          className={`relative flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11.5px] transition-colors ${mode === key ? "text-ink" : "text-faint hover:text-muted"}`}
        >
          {mode === key && <motion.span layoutId="demo-mode-pill" className="absolute inset-0 rounded-full bg-surface-2 ring-1 ring-line" transition={{ type: "spring", bounce: 0.2, duration: 0.4 }} />}
          <Icon className="relative h-3 w-3" />
          <span className="relative">{label}</span>
        </button>
      ))}
    </div>
  );
}
