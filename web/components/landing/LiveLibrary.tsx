"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { ArrowRight } from "lucide-react";
import { getStats, listPapers, type LibraryStats, type Paper } from "@/lib/api";
import { formatAuthors, formatDate } from "@/lib/format";

function Counter({ value }: { value: number }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const start = performance.now();
    let raf = 0;
    const step = (now: number) => {
      const p = Math.min(1, (now - start) / 900);
      setShown(Math.round(value * (1 - Math.pow(1 - p, 3))));
      if (p < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [value]);
  return <>{shown.toLocaleString()}</>;
}

export function LiveStats() {
  const [stats, setStats] = useState<LibraryStats | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    getStats().then(setStats).catch(() => setOffline(true));
  }, []);

  const cells = [
    { label: "Papers in the library", value: stats?.total_papers },
    { label: "With full text indexed", value: stats?.processed_papers },
    { label: "arXiv categories", value: stats ? Object.keys(stats.categories).length : undefined },
  ];

  return (
    <div className="grid grid-cols-1 divide-y divide-line overflow-hidden rounded-2xl border border-line bg-surface sm:grid-cols-4 sm:divide-x sm:divide-y-0">
      {cells.map((c) => (
        <div key={c.label} className="px-6 py-5">
          <div className="font-serif text-3xl font-semibold tabular-nums text-ink">{c.value != null ? <Counter value={c.value} /> : offline ? "—" : <span className="inline-block h-7 w-14 animate-pulse rounded bg-line" />}</div>
          <div className="mt-1 text-xs uppercase tracking-wider text-muted">{c.label}</div>
        </div>
      ))}
      <div className="px-6 py-5">
        <div className="font-serif text-xl font-semibold text-ink">{stats?.latest_published ? formatDate(stats.latest_published) : offline ? "—" : <span className="inline-block h-6 w-24 animate-pulse rounded bg-line" />}</div>
        <div className="mt-2 text-xs uppercase tracking-wider text-muted">Newest paper</div>
      </div>
      {offline && <p className="col-span-full px-6 pb-4 text-xs text-faint sm:border-t sm:border-line sm:pt-3">Live numbers appear once the API is running.</p>}
    </div>
  );
}

export function RecentPapers() {
  const [papers, setPapers] = useState<Paper[] | null>(null);

  useEffect(() => {
    listPapers({ limit: 3 })
      .then((r) => setPapers(r.items))
      .catch(() => setPapers([]));
  }, []);

  if (papers && papers.length === 0) return null;

  return (
    <section className="mx-auto w-full max-w-7xl px-5 py-16">
      <div className="mb-6 flex items-end justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-accent">Fresh from arXiv</p>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-ink">Recently added to the library</h2>
        </div>
        <Link href="/papers" className="hidden items-center gap-1 text-sm font-medium text-accent hover:underline sm:inline-flex">
          Browse all <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
      <div className="grid gap-4 md:grid-cols-3">
        {(papers ?? [null, null, null]).map((p, i) =>
          p ? (
            <motion.div key={p.arxiv_id} initial={{ opacity: 0, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.08 }}>
              <Link href={`/papers/${encodeURIComponent(p.arxiv_id)}`} className="group block h-full rounded-xl border border-line bg-surface p-5 transition hover:border-accent/30 hover:shadow-md">
                <p className="font-mono text-[11.5px] text-faint">
                  arXiv:{p.arxiv_id} · {formatDate(p.published_date)}
                </p>
                <h3 className="mt-2 line-clamp-2 font-serif text-lg font-semibold leading-snug text-ink group-hover:text-accent">{p.title}</h3>
                <p className="mt-1 truncate text-[13px] text-muted">{formatAuthors(p.authors, 2)}</p>
                <p className="mt-3 line-clamp-3 text-[13.5px] leading-relaxed text-ink/80">{p.abstract}</p>
              </Link>
            </motion.div>
          ) : (
            <div key={i} className="h-52 animate-pulse rounded-xl border border-line bg-surface" />
          ),
        )}
      </div>
    </section>
  );
}
