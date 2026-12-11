"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ChevronLeft, ChevronRight, Library as LibraryIcon, Search, X } from "lucide-react";
import { ApiError, getStats, listPapers, type LibraryStats, type PaperList } from "@/lib/api";
import { formatDate } from "@/lib/format";
import { ErrorNotice } from "@/components/ErrorNotice";
import { PaperCard, PaperCardSkeleton } from "@/components/PaperCard";

const PAGE_SIZE = 12;

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export function Library() {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<string | null>(null);
  const [page, setPage] = useState(0);
  const [data, setData] = useState<PaperList | null>(null);
  const [stats, setStats] = useState<LibraryStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const q = useDebounced(query.trim(), 300);

  useEffect(() => {
    getStats().then(setStats).catch(() => {});
  }, []);

  useEffect(() => setPage(0), [q, category]);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    listPapers({ q: q || undefined, category: category ?? undefined, limit: PAGE_SIZE, offset: page * PAGE_SIZE }, ctrl.signal)
      .then((d) => setData(d))
      .catch((e) => {
        if ((e as Error).name !== "AbortError") setError(e instanceof ApiError ? e.message : "Could not load papers.");
      })
      .finally(() => !ctrl.signal.aborted && setLoading(false));
    return () => ctrl.abort();
  }, [q, category, page]);

  // "/" focuses the search box, like most research tools
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "/" && document.activeElement?.tagName !== "INPUT") {
        e.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const categories = useMemo(() => Object.entries(stats?.categories ?? {}).slice(0, 14), [stats]);
  const total = data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="mx-auto w-full max-w-7xl px-5 py-10">
      <header className="flex flex-col gap-6 border-b border-line pb-8 md:flex-row md:items-end md:justify-between">
        <div>
          <p className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.18em] text-accent">
            <LibraryIcon className="h-3.5 w-3.5" /> Library
          </p>
          <h1 className="mt-2 font-serif text-4xl font-semibold tracking-tight text-ink">Ingested papers</h1>
          <p className="mt-2 max-w-xl text-muted">Everything the assistant can read and cite. Search, filter by category, or open a paper to see its structure.</p>
        </div>
        {stats && (
          <dl className="flex gap-8 text-sm">
            <div>
              <dt className="text-muted">Papers</dt>
              <dd className="font-serif text-2xl font-semibold tabular-nums text-ink">{stats.total_papers.toLocaleString()}</dd>
            </div>
            <div>
              <dt className="text-muted">Full text</dt>
              <dd className="font-serif text-2xl font-semibold tabular-nums text-ink">{stats.processed_papers.toLocaleString()}</dd>
            </div>
            <div>
              <dt className="text-muted">Newest</dt>
              <dd className="font-serif text-2xl font-semibold text-ink">{formatDate(stats.latest_published)}</dd>
            </div>
          </dl>
        )}
      </header>

      <div className="sticky top-16 z-30 -mx-5 border-b border-line/60 bg-paper/85 px-5 py-4 backdrop-blur-md">
        <div className="relative">
          <Search className="pointer-events-none absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-faint" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search titles, abstracts, authors or arXiv ids…"
            className="w-full rounded-xl border border-line bg-surface py-3 pl-11 pr-20 text-[15px] text-ink shadow-sm outline-none transition placeholder:text-faint focus:border-accent/50 focus:ring-4 focus:ring-accent/10"
          />
          {query ? (
            <button onClick={() => setQuery("")} className="absolute right-3 top-1/2 -translate-y-1/2 rounded-md p-1 text-faint hover:bg-surface-2 hover:text-ink" aria-label="Clear search">
              <X className="h-4 w-4" />
            </button>
          ) : (
            <kbd className="absolute right-4 top-1/2 -translate-y-1/2 rounded border border-line bg-surface-2 px-1.5 font-mono text-[11px] text-faint">/</kbd>
          )}
        </div>
        {categories.length > 0 && (
          <div className="scrollbar-thin mt-3 flex gap-2 overflow-x-auto pb-1">
            <button onClick={() => setCategory(null)} className={`shrink-0 rounded-full border px-3 py-1 text-[12.5px] transition ${category === null ? "border-accent bg-accent text-accent-ink" : "border-line bg-surface text-muted hover:text-ink"}`}>
              All
            </button>
            {categories.map(([c, n]) => (
              <button
                key={c}
                onClick={() => setCategory(category === c ? null : c)}
                className={`shrink-0 rounded-full border px-3 py-1 font-mono text-[12px] transition ${category === c ? "border-accent bg-accent text-accent-ink" : "border-line bg-surface text-muted hover:text-ink"}`}
              >
                {c} <span className="opacity-60">{n}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="mt-6 flex items-center justify-between text-sm text-muted">
        <span>{loading && !data ? "Loading…" : `${total.toLocaleString()} paper${total === 1 ? "" : "s"}${q ? ` matching “${q}”` : ""}${category ? ` in ${category}` : ""}`}</span>
        {pages > 1 && (
          <span className="tabular-nums">
            Page {page + 1} of {pages}
          </span>
        )}
      </div>

      <div className="mt-4">
        {error ? (
          <ErrorNotice message={error} />
        ) : loading && !data ? (
          <div className="grid gap-4 lg:grid-cols-2">
            {Array.from({ length: 6 }).map((_, i) => (
              <PaperCardSkeleton key={i} />
            ))}
          </div>
        ) : data && data.items.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-line px-6 py-16 text-center">
            <p className="font-serif text-xl text-ink">No papers found</p>
            <p className="mt-1 text-sm text-muted">{q || category ? "Try a different search or clear the filter." : "Run the ingestion script to fill the library (see the README)."}</p>
          </div>
        ) : (
          <motion.div className={`grid gap-4 transition-opacity lg:grid-cols-2 ${loading ? "opacity-60" : ""}`}>
            <AnimatePresence mode="popLayout">
              {data?.items.map((p, i) => (
                <PaperCard key={p.arxiv_id} paper={p} index={i} activeCategory={category ?? undefined} />
              ))}
            </AnimatePresence>
          </motion.div>
        )}
      </div>

      {pages > 1 && !error && (
        <nav className="mt-8 flex items-center justify-center gap-2">
          <button disabled={page === 0} onClick={() => setPage((p) => p - 1)} className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink transition hover:border-accent/40 disabled:opacity-40">
            <ChevronLeft className="h-4 w-4" /> Previous
          </button>
          <button disabled={page >= pages - 1} onClick={() => setPage((p) => p + 1)} className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink transition hover:border-accent/40 disabled:opacity-40">
            Next <ChevronRight className="h-4 w-4" />
          </button>
        </nav>
      )}
    </div>
  );
}
