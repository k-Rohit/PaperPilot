"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ArrowLeft, ArrowUpRight, ChevronDown, FileText, MessageSquareText } from "lucide-react";
import { ApiError, getPaper, type PaperDetail } from "@/lib/api";
import { formatDate } from "@/lib/format";
import { CategoryBadge } from "@/components/Badge";
import { ErrorNotice } from "@/components/ErrorNotice";

function Section({ title, preview, index }: { title: string; preview: string; index: number }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="border-b border-line last:border-0">
      <button onClick={() => setOpen((o) => !o)} className="flex w-full items-center gap-3 py-3 text-left">
        <span className="w-6 shrink-0 font-mono text-[11px] text-faint">{String(index + 1).padStart(2, "0")}</span>
        <span className="flex-1 text-[14.5px] text-ink">{title}</span>
        {preview && (
          <motion.span animate={{ rotate: open ? 180 : 0 }}>
            <ChevronDown className="h-4 w-4 text-faint" />
          </motion.span>
        )}
      </button>
      <AnimatePresence initial={false}>
        {open && preview && (
          <motion.p initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden pb-3 pl-9 text-[13.5px] leading-relaxed text-muted">
            {preview}
          </motion.p>
        )}
      </AnimatePresence>
    </li>
  );
}

export function PaperView() {
  const { arxivId } = useParams<{ arxivId: string }>();
  const id = decodeURIComponent(arxivId ?? "");
  const [paper, setPaper] = useState<PaperDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    getPaper(id)
      .then(setPaper)
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load this paper."));
  }, [id]);

  const askHref = paper ? `/chat?q=${encodeURIComponent(`Summarise the key contributions of "${paper.title}" (arXiv:${paper.arxiv_id}).`)}` : "/chat";
  const absUrl = `https://arxiv.org/abs/${id.replace(/v\d+$/, "")}`;

  return (
    <div className="mx-auto w-full max-w-6xl px-5 py-10">
      <Link href="/papers" className="inline-flex items-center gap-1.5 text-sm text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Back to library
      </Link>

      {error && (
        <div className="mt-8">
          <ErrorNotice message={error} />
        </div>
      )}

      {!paper && !error && (
        <div className="mt-8 animate-pulse space-y-4">
          <div className="h-4 w-40 rounded bg-line" />
          <div className="h-9 w-3/4 rounded bg-line" />
          <div className="h-4 w-1/2 rounded bg-line" />
          <div className="h-40 rounded-xl bg-line/60" />
        </div>
      )}

      {paper && (
        <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="mt-8 grid gap-10 lg:grid-cols-[1fr_300px]">
          <article>
            <p className="font-mono text-[12.5px] text-muted">
              arXiv:{paper.arxiv_id} · {formatDate(paper.published_date)}
            </p>
            <h1 className="mt-3 font-serif text-4xl font-semibold leading-tight tracking-tight text-ink">{paper.title}</h1>
            <p className="mt-4 text-[15px] text-muted">{paper.authors.join(", ")}</p>
            <div className="mt-4 flex flex-wrap gap-2">
              {paper.categories.map((c) => (
                <CategoryBadge key={c} category={c} />
              ))}
            </div>

            <section className="mt-10">
              <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-accent">Abstract</h2>
              <p className="mt-3 font-serif text-[17px] leading-[1.75] text-ink">{paper.abstract}</p>
            </section>

            <section className="mt-12">
              <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-accent">Outline</h2>
              {paper.sections.length ? (
                <ol className="mt-3 rounded-xl border border-line bg-surface px-4">
                  {paper.sections.map((s, i) => (
                    <Section key={i} index={i} title={s.title} preview={s.preview} />
                  ))}
                </ol>
              ) : (
                <p className="mt-3 text-sm text-muted">No parsed sections for this paper. Only its abstract was indexed.</p>
              )}
            </section>
          </article>

          <aside className="space-y-4 lg:sticky lg:top-24 lg:self-start">
            <Link href={askHref} className="flex w-full items-center justify-center gap-2 rounded-xl bg-accent px-4 py-3 text-sm font-medium text-accent-ink shadow-sm transition hover:opacity-90">
              <MessageSquareText className="h-4 w-4" /> Ask about this paper
            </Link>
            <div className="grid grid-cols-2 gap-2">
              <a href={paper.pdf_url} target="_blank" rel="noreferrer" className="flex items-center justify-center gap-1.5 rounded-xl border border-line bg-surface px-3 py-2.5 text-sm text-ink transition hover:border-accent/40">
                <FileText className="h-4 w-4" /> PDF
              </a>
              <a href={absUrl} target="_blank" rel="noreferrer" className="flex items-center justify-center gap-1.5 rounded-xl border border-line bg-surface px-3 py-2.5 text-sm text-ink transition hover:border-accent/40">
                arXiv <ArrowUpRight className="h-4 w-4" />
              </a>
            </div>
            <dl className="divide-y divide-line rounded-xl border border-line bg-surface text-sm">
              {[
                ["Status", paper.pdf_processed ? "Full text indexed" : "Abstract only"],
                ["Parser", paper.parser_used ?? "—"],
                ["Sections", String(paper.sections.length)],
                ["References", String(paper.reference_count)],
                ["Text length", paper.text_length ? `${Math.round(paper.text_length / 1000)}k chars` : "—"],
                ["Added", formatDate(paper.created_at) || "—"],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between gap-4 px-4 py-2.5">
                  <dt className="text-muted">{k}</dt>
                  <dd className="text-right text-ink">{v}</dd>
                </div>
              ))}
            </dl>
          </aside>
        </motion.div>
      )}
    </div>
  );
}
