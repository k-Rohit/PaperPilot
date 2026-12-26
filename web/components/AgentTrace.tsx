"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  Compass,
  FileText,
  Info,
  ListChecks,
  PenLine,
  Search,
  ShieldCheck,
  Workflow,
  X,
} from "lucide-react";
import type { AgentStep, Phase, StepItem } from "@/lib/api";
import { seconds } from "@/lib/format";

// One entry per real stage of the graph — see the Phase type in lib/api.ts for
// which nodes map to which key. "other" is deliberately absent: condense runs on
// follow-ups only and shouldn't add a rail stop the first question never reaches.
const PHASES: { key: Phase; label: string; icon: typeof Search }[] = [
  { key: "understand", label: "Understand", icon: ShieldCheck },
  { key: "route", label: "Route", icon: Compass },
  { key: "retrieve", label: "Retrieve", icon: Search },
  { key: "grade", label: "Grade", icon: ListChecks },
  { key: "answer", label: "Answer", icon: PenLine },
];

const PHASE_ICON: Record<Phase, typeof Search> = {
  understand: ShieldCheck,
  route: Compass,
  retrieve: Search,
  grade: ListChecks,
  answer: PenLine,
  other: Workflow,
};

/* ── Phase rail: Understand → Route → Retrieve → Grade → Answer ───────── */
function PhaseRail({ steps, running }: { steps: AgentStep[]; running: boolean }) {
  const reached = new Set(steps.map((s) => s.phase));
  const current = running ? steps.findLast?.((s) => s.status === "running")?.phase : undefined;
  const lastIdx = Math.max(-1, ...PHASES.map((p, i) => (reached.has(p.key) ? i : -1)));

  return (
    <div className="relative flex items-center justify-between px-1">
      <div className="absolute left-4 right-4 top-1/2 h-px -translate-y-1/2 bg-line" />
      <motion.div
        className="absolute left-4 top-1/2 h-px -translate-y-1/2 bg-accent"
        initial={false}
        animate={{ width: lastIdx <= 0 ? "0%" : `calc((100% - 2rem) * ${lastIdx / (PHASES.length - 1)})` }}
        transition={{ type: "spring", stiffness: 120, damping: 20 }}
      />
      {PHASES.map(({ key, label, icon: Icon }) => {
        const isReached = reached.has(key);
        const isCurrent = current === key;
        return (
          <div key={key} className="relative z-10 flex flex-col items-center gap-1.5">
            <motion.div
              initial={false}
              animate={{ scale: isCurrent ? 1.12 : 1 }}
              className={`flex h-8 w-8 items-center justify-center rounded-full border transition-colors duration-500 ${
                isReached ? "border-accent bg-accent text-accent-ink" : "border-line bg-surface text-faint"
              }`}
            >
              {isCurrent && <motion.span className="absolute inset-0 rounded-full border-2 border-accent" animate={{ scale: [1, 1.6], opacity: [0.6, 0] }} transition={{ duration: 1.4, repeat: Infinity }} />}
              <Icon className="h-3.5 w-3.5" />
            </motion.div>
            <span className={`text-[11px] font-medium tracking-wide ${isReached ? "text-ink" : "text-faint"}`}>{label}</span>
          </div>
        );
      })}
    </div>
  );
}

function StatusIcon({ step }: { step: AgentStep }) {
  const PhaseIcon = PHASE_ICON[step.phase] ?? Workflow;
  if (step.status === "running") {
    return (
      <span className="relative flex h-7 w-7 items-center justify-center rounded-full bg-accent-soft text-accent">
        <motion.span className="absolute inset-0 rounded-full border-2 border-accent/20 border-t-accent" animate={{ rotate: 360 }} transition={{ duration: 0.9, repeat: Infinity, ease: "linear" }} />
        <PhaseIcon className="h-3.5 w-3.5" />
      </span>
    );
  }
  const map = {
    success: { cls: "bg-success-soft text-success", icon: Check },
    warning: { cls: "bg-warning-soft text-warning", icon: AlertTriangle },
    info: { cls: "bg-surface-2 text-muted ring-1 ring-line", icon: Info },
    error: { cls: "bg-danger-soft text-danger", icon: X },
  } as const;
  const { cls, icon: Icon } = map[step.status];
  return (
    <motion.span initial={{ scale: 0.4, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ type: "spring", stiffness: 400, damping: 18 }} className={`flex h-7 w-7 items-center justify-center rounded-full ${cls}`}>
      <Icon className="h-3.5 w-3.5" strokeWidth={2.5} />
    </motion.span>
  );
}

function Items({ items }: { items: StepItem[] }) {
  return (
    <motion.div className="mt-2 flex flex-wrap gap-1.5" initial="hidden" animate="show" variants={{ show: { transition: { staggerChildren: 0.06 } } }}>
      {items.map((item, i) => {
        const variants = { hidden: { opacity: 0, y: 4, scale: 0.96 }, show: { opacity: 1, y: 0, scale: 1 } };
        if (item.kind === "query") {
          return (
            <motion.code key={i} variants={variants} className="max-w-full truncate rounded-md border border-line bg-surface-2 px-2 py-1 font-mono text-[11.5px] text-ink">
              “{item.text}”
            </motion.code>
          );
        }
        const score = item.kind === "paper" ? item.score : item.relevance_score;
        return (
          <motion.span key={i} variants={variants} className="inline-flex min-w-0 max-w-full items-center gap-2 rounded-md border border-line bg-surface px-2 py-1 text-[12px] text-ink sm:max-w-[22rem]" title={item.title}>
            <FileText className="h-3.5 w-3.5 shrink-0 text-accent" />
            <span className="min-w-0 truncate">{item.title || item.arxiv_id}</span>
            {score > 0 && (
              <span className="flex shrink-0 items-center gap-1 font-mono text-[10.5px] text-muted">
                <span className="h-1 w-8 overflow-hidden rounded-full bg-line">
                  <motion.span className="block h-full bg-accent" initial={{ width: 0 }} animate={{ width: `${Math.min(100, Math.max(6, score * 100))}%` }} transition={{ duration: 0.6, delay: 0.1 * i }} />
                </span>
                {score.toFixed(2)}
              </span>
            )}
          </motion.span>
        );
      })}
    </motion.div>
  );
}

function StepRow({ step, last }: { step: AgentStep; last: boolean }) {
  const [, tick] = useState(0);
  useEffect(() => {
    if (step.status !== "running") return;
    const t = setInterval(() => tick((n) => n + 1), 100);
    return () => clearInterval(t);
  }, [step.status]);

  const live = step.status === "running" && step.startedAt ? Date.now() - step.startedAt : undefined;

  return (
    <motion.li layout initial={{ opacity: 0, y: 10, filter: "blur(4px)" }} animate={{ opacity: 1, y: 0, filter: "blur(0px)" }} transition={{ duration: 0.35, ease: "easeOut" }} className="relative flex gap-3 pb-4">
      {!last && (
        <motion.span className="absolute left-[13.5px] top-8 w-px bg-line" initial={{ height: 0 }} animate={{ height: "calc(100% - 2rem)" }} transition={{ duration: 0.4 }} />
      )}
      <StatusIcon step={step} />
      <div className="min-w-0 flex-1 pt-0.5">
        <div className="flex items-baseline justify-between gap-3">
          <p className={`text-[13.5px] font-medium ${step.status === "running" ? "shimmer-text" : "text-ink"}`}>{step.label}</p>
          <span className="shrink-0 font-mono text-[11px] tabular-nums text-faint">{seconds(step.duration_ms ?? live)}</span>
        </div>
        {step.detail && <p className="mt-0.5 line-clamp-3 text-[12.5px] leading-relaxed text-muted">{step.detail}</p>}
        {step.items && step.items.length > 0 && <Items items={step.items} />}
      </div>
    </motion.li>
  );
}

export function AgentTrace({ steps, running, elapsedMs }: { steps: AgentStep[]; running: boolean; elapsedMs?: number }) {
  const [open, setOpen] = useState(running);
  const reduce = useReducedMotion();

  // Open while the agent works; fold away once the answer is in.
  useEffect(() => {
    setOpen(running);
  }, [running]);

  const current = [...steps].reverse().find((s) => s.status === "running");
  const done = steps.filter((s) => s.status !== "running").length;

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-surface shadow-[0_1px_0_rgba(0,0,0,0.02)]">
      <button type="button" onClick={() => setOpen((o) => !o)} className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-surface-2">
        <span className="flex min-w-0 items-center gap-2.5">
          <span className="relative flex h-5 w-5 items-center justify-center">
            {running ? (
              <motion.span className="h-2.5 w-2.5 rounded-full bg-accent" animate={{ scale: [1, 1.5, 1], opacity: [1, 0.5, 1] }} transition={{ duration: 1.2, repeat: Infinity }} />
            ) : (
              <Workflow className="h-4 w-4 text-accent" />
            )}
          </span>
          {running ? (
            <span className="truncate text-sm font-medium shimmer-text">{current?.label ?? "Thinking"}…</span>
          ) : (
            <span className="truncate text-sm text-muted">
              <span className="font-medium text-ink">Research trace</span> · {done} step{done === 1 ? "" : "s"}
              {elapsedMs ? ` · ${seconds(elapsedMs)}` : ""}
            </span>
          )}
        </span>
        <motion.span animate={{ rotate: open ? 180 : 0 }} className="text-faint">
          <ChevronDown className="h-4 w-4" />
        </motion.span>
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="body"
            initial={reduce ? false : { height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
            className="border-t border-line"
          >
            <div className="px-4 pb-1 pt-4">
              <PhaseRail steps={steps} running={running} />
            </div>
            <ol className="px-4 pb-1 pt-5">
              <AnimatePresence initial={false}>
                {steps.map((step, i) => (
                  <StepRow key={step.id} step={step} last={i === steps.length - 1} />
                ))}
              </AnimatePresence>
              {steps.length === 0 && running && <li className="pb-4 text-sm shimmer-text">Starting the agent…</li>}
            </ol>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
