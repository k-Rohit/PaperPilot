"use client";

import Link from "next/link";
import { motion } from "motion/react";
import { ArrowUpRight, FileText } from "lucide-react";
import type { Source } from "@/lib/api";
import { arxivIdFromUrl, formatAuthors } from "@/lib/format";

export function SourceCard({ source, index }: { source: Source; index: number }) {
  const id = source.arxiv_id || arxivIdFromUrl(source.url);
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.05 * index, duration: 0.3 }}
      className="group relative flex gap-3 rounded-lg border border-line bg-surface p-3 transition hover:border-accent/40 hover:shadow-sm"
    >
      <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-accent-soft font-mono text-[11px] font-semibold text-accent">{index + 1}</span>
      <div className="min-w-0 flex-1">
        <Link href={`/papers/${encodeURIComponent(id)}`} className="line-clamp-2 font-serif text-[14px] font-semibold leading-snug text-ink hover:text-accent">
          {source.title || id}
        </Link>
        <p className="mt-0.5 truncate text-[12px] text-muted">{formatAuthors(source.authors ?? [], 2)}</p>
        <div className="mt-2 flex items-center gap-3 text-[11px]">
          <span className="font-mono text-faint">arXiv:{id}</span>
          {source.relevance_score > 0 && (
            <span className="flex items-center gap-1.5 text-muted">
              <span className="h-1 w-10 overflow-hidden rounded-full bg-line">
                <span className="block h-full bg-accent" style={{ width: `${Math.min(100, Math.max(6, source.relevance_score * 100))}%` }} />
              </span>
              {source.relevance_score.toFixed(2)}
            </span>
          )}
          <a href={source.url} target="_blank" rel="noreferrer" className="ml-auto inline-flex items-center gap-0.5 text-accent opacity-80 hover:opacity-100">
            PDF <ArrowUpRight className="h-3 w-3" />
          </a>
        </div>
      </div>
    </motion.div>
  );
}

export function UrlSourceList({ urls }: { urls: string[] }) {
  return (
    <div className="flex flex-wrap gap-2">
      {urls.map((url, i) => (
        <a key={url} href={url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 rounded-md border border-line bg-surface px-2 py-1 font-mono text-[11.5px] text-muted transition hover:border-accent/40 hover:text-accent">
          <FileText className="h-3.5 w-3.5" />[{i + 1}] arXiv:{arxivIdFromUrl(url)}
        </a>
      ))}
    </div>
  );
}
