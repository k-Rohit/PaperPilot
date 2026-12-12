"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { AgentTrace } from "@/components/AgentTrace";
import type { AgentStep } from "@/lib/api";

/* A scripted, looping example of what the chat page shows live. No API calls. */
const QUESTION = "How does LoRA cut the cost of fine-tuning large models?";

const SCRIPT: Omit<AgentStep, "status" | "id">[] = [
  { node: "guardrail_node", phase: "understand", label: "Scope check passed (94/100)", detail: "A machine-learning research question." },
  { node: "tool_router_node", phase: "plan", label: "Decided to search the ingested corpus" },
  { node: "retrieve_node", phase: "search", label: "Search attempt 1", items: [{ kind: "query", text: "LoRA low-rank adaptation fine-tuning cost" }] },
  {
    node: "tool_retrieve",
    phase: "search",
    label: "Found 10 passages from 3 paper(s)",
    items: [
      { kind: "paper", arxiv_id: "2106.09685", title: "LoRA: Low-Rank Adaptation of Large Language Models", score: 0.91, chunks: 5 },
      { kind: "paper", arxiv_id: "2305.14314", title: "QLoRA: Efficient Finetuning of Quantized LLMs", score: 0.78, chunks: 3 },
      { kind: "paper", arxiv_id: "2402.09353", title: "DoRA: Weight-Decomposed Low-Rank Adaptation", score: 0.66, chunks: 2 },
    ],
  },
  { node: "grade_document_node", phase: "evaluate", label: "Passages are relevant", detail: "They describe the low-rank update and its parameter savings." },
  { node: "generate_answer_node", phase: "answer", label: "Wrote the answer from the graded passages" },
];

const ANSWER =
  "LoRA freezes the pretrained weights and learns a small **low-rank update** (two thin matrices) for selected layers. Only those matrices are trained, so the number of trainable parameters drops by orders of magnitude and optimizer memory shrinks with it [1]. QLoRA pushes this further by keeping the frozen base model in 4-bit precision [2].";

export function TraceDemo() {
  const [tick, setTick] = useState(0);
  const total = SCRIPT.length * 2 + 8;

  useEffect(() => {
    const t = setInterval(() => setTick((n) => (n + 1) % (total + 6)), 700);
    return () => clearInterval(t);
  }, [total]);

  // Every step takes two ticks: running, then done.
  const steps: AgentStep[] = SCRIPT.slice(0, Math.min(SCRIPT.length, Math.ceil(tick / 2))).map((s, i) => ({
    ...s,
    id: `demo-${i}`,
    status: tick > i * 2 + 1 ? "success" : "running",
    duration_ms: tick > i * 2 + 1 ? 400 + ((i * 377) % 900) : undefined,
    startedAt: Date.now() - 300,
  }));
  const running = tick < SCRIPT.length * 2;
  const answerChars = running ? 0 : Math.min(ANSWER.length, (tick - SCRIPT.length * 2) * 60);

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
          <span className="rounded-full border border-line bg-surface px-2 py-0.5 text-[10.5px] uppercase tracking-wider text-faint">Example trace</span>
        </div>
        <div className="mb-3 ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-accent px-3.5 py-2 text-[13.5px] text-accent-ink">{QUESTION}</div>
        <AgentTrace steps={steps} running={running} elapsedMs={4200} />
        <AnimatePresence>
          {answerChars > 0 && (
            <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="mt-3 px-1 text-[13.5px] leading-relaxed text-ink">
              {ANSWER.slice(0, answerChars).replace(/\*\*/g, "")}
              {answerChars < ANSWER.length && <span className="caret" />}
            </motion.p>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
