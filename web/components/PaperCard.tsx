"use client";

import Link from "next/link";
import { motion } from "motion/react";
import { ArrowUpRight, CheckCircle2, CircleDashed, MessageSquareText } from "lucide-react";
import type { Paper } from "@/lib/api";
import { formatAuthors, formatDate } from "@/lib/format";
import { CategoryBadge } from "./Badge";

export function PaperCard({ paper, index = 0, activeCategory }: { paper: Paper; index?: number; activeCategory?: string }) {
  const id = encodeURIComponent(paper.arxiv_id);
  const askHref = `/chat?q=${encodeURIComponent(`Summarise the key contributions of "${paper.title}" (arXiv:${paper.arxiv_id}).`)}`;
  return (
    <motion.article
      layout
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.3, delay: Math.min(index, 10) * 0.035 }}
      className="group rounded-xl border border-line bg-surface p-5 transition hover:border-accent/30 hover:shadow-[0_8px_30px_-12px_rgba(44,74,124,0.25)]"
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-muted">
        <span className="font-mono">arXiv:{paper.arxiv_id}</span>
        <span className="text-faint">•</span>
        <span>{formatDate(paper.published_date)}</span>
        <span className="text-faint">•</span>
        {paper.pdf_processed ? (
          <span className="inline-flex items-center gap-1 text-success">
            <CheckCircle2 className="h-3.5 w-3.5" /> Full text indexed
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 text-warning">
            <CircleDashed className="h-3.5 w-3.5" /> Abstract only
          </span>
        )}
      </div>
      <Link href={`/papers/${id}`} className="mt-2 block">
        <h3 className="font-serif text-[19px] font-semibold leading-snug text-ink transition-colors group-hover:text-accent">{paper.title}</h3>
      </Link>
      <p className="mt-1 text-[13px] text-muted">{formatAuthors(paper.authors)}</p>
      <p className="mt-3 line-clamp-3 text-[14px] leading-relaxed text-ink/85">{paper.abstract}</p>
      <div className="mt-4 flex flex-wrap items-center gap-2">
        {paper.categories.slice(0, 4).map((c) => (
          <CategoryBadge key={c} category={c} active={c === activeCategory} />
        ))}
        <div className="ml-auto flex items-center gap-1">
          <Link href={askHref} className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[12.5px] font-medium text-accent transition hover:bg-accent-soft">
            <MessageSquareText className="h-3.5 w-3.5" /> Ask about it
          </Link>
          <a href={paper.pdf_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-[12.5px] text-muted transition hover:bg-surface-2 hover:text-ink">
            PDF <ArrowUpRight className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>
    </motion.article>
  );
}

export function PaperCardSkeleton() {
  return (
    <div className="animate-pulse rounded-xl border border-line bg-surface p-5">
      <div className="h-3 w-48 rounded bg-line" />
      <div className="mt-3 h-5 w-3/4 rounded bg-line" />
      <div className="mt-2 h-3 w-1/3 rounded bg-line" />
      <div className="mt-4 space-y-2">
        <div className="h-3 w-full rounded bg-line/70" />
        <div className="h-3 w-full rounded bg-line/70" />
        <div className="h-3 w-2/3 rounded bg-line/70" />
      </div>
    </div>
  );
}
