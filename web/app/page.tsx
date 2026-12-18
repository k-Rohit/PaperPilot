import Link from "next/link";
import { ArrowRight, BookOpenText, Database, GitBranch, Quote, RefreshCcw, ScanSearch, ShieldCheck, Sparkles } from "lucide-react";
import { Footer } from "@/components/Footer";
import { LiveStats, RecentPapers } from "@/components/landing/LiveLibrary";
import { Reveal } from "@/components/landing/Reveal";
import { TraceDemo } from "@/components/landing/TraceDemo";

const STEPS = [
  { icon: Database, title: "Ingest", body: "New arXiv papers are fetched every weekday, parsed with Docling and stored with their full text in Postgres." },
  { icon: ScanSearch, title: "Hybrid search", body: "Each question runs dense + sparse retrieval over the chunked corpus, so exact terms and meaning both count." },
  { icon: RefreshCcw, title: "Grade & self-correct", body: "An LLM grades the passages. If they miss, the agent rewrites the query or fetches fresh papers from arXiv." },
  { icon: Quote, title: "Cited answers", body: "Answers are written only from graded passages, with every source paper one click away." },
];

const FEATURES = [
  { icon: ShieldCheck, title: "Stays on topic", body: "A guardrail scores every question and politely declines what the corpus can't answer." },
  { icon: GitBranch, title: "Watch it think", body: "Every step of the LangGraph agent streams into the chat as it happens: searches, grades, rewrites." },
  { icon: BookOpenText, title: "Your own library", body: "Browse, search and filter every ingested paper, then jump straight into a conversation about one." },
];

export default function Home() {
  return (
    <main className="flex flex-1 flex-col">
      {/* Hero */}
      <section className="relative overflow-hidden">
        <div className="ruled pointer-events-none absolute inset-0 opacity-40 [mask-image:linear-gradient(to_bottom,black,transparent_85%)]" />
        {/* items-start, not items-center: TraceDemo's height changes every tick as its
            scripted steps appear, and centring re-centres the headline against it on
            every frame, making the h1 drift up and down. */}
        <div className="relative mx-auto grid max-w-7xl items-start gap-14 px-5 pb-16 pt-16 lg:grid-cols-[1.05fr_1fr] lg:pt-24">
          <Reveal>
            <span className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-xs font-medium text-muted">
              <Sparkles className="h-3.5 w-3.5 text-accent" />
              Agentic RAG over arXiv CS &amp; AI papers
            </span>
            <h1 className="mt-6 font-serif text-[2.75rem] font-semibold leading-[1.08] tracking-tight text-ink sm:text-6xl">
              A research assistant that <em className="text-accent not-italic underline decoration-accent/30 decoration-4 underline-offset-[6px]">reads the papers</em> for you.
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted">
              Ask a question in plain English. PaperPilot searches your ingested arXiv library, checks that what it found actually answers you, and replies with citations you can open.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link href="/chat" className="group inline-flex items-center gap-2 rounded-xl bg-accent px-5 py-3 text-sm font-medium text-accent-ink shadow-sm transition hover:opacity-90">
                Start researching
                <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
              </Link>
              <Link href="/papers" className="inline-flex items-center gap-2 rounded-xl border border-line bg-surface px-5 py-3 text-sm font-medium text-ink transition hover:border-accent/40">
                <BookOpenText className="h-4 w-4" />
                Browse the library
              </Link>
            </div>
          </Reveal>
          <Reveal delay={0.15}>
            <TraceDemo />
          </Reveal>
        </div>
        <div className="relative mx-auto max-w-7xl px-5 pb-6">
          <Reveal delay={0.2}>
            <LiveStats />
          </Reveal>
        </div>
      </section>

      {/* How it works */}
      <section className="mx-auto w-full max-w-7xl px-5 py-20">
        <Reveal>
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-accent">How it works</p>
          <h2 className="mt-2 max-w-2xl font-serif text-3xl font-semibold text-ink sm:text-4xl">From a fresh preprint to a cited answer, in four steps.</h2>
        </Reveal>
        <ol className="mt-10 grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {STEPS.map(({ icon: Icon, title, body }, i) => (
            <Reveal key={title} delay={i * 0.08}>
              <li className="relative h-full rounded-2xl border border-line bg-surface p-6">
                <span className="absolute right-5 top-5 font-serif text-4xl font-semibold text-line">{String(i + 1).padStart(2, "0")}</span>
                <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent-soft text-accent">
                  <Icon className="h-5 w-5" />
                </span>
                <h3 className="mt-5 font-serif text-xl font-semibold text-ink">{title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-muted">{body}</p>
              </li>
            </Reveal>
          ))}
        </ol>
      </section>

      {/* Features */}
      <section className="border-y border-line bg-surface-2">
        <div className="mx-auto grid max-w-7xl gap-10 px-5 py-16 md:grid-cols-3">
          {FEATURES.map(({ icon: Icon, title, body }, i) => (
            <Reveal key={title} delay={i * 0.08} className="flex gap-4">
              <Icon className="mt-1 h-5 w-5 shrink-0 text-accent" />
              <div>
                <h3 className="font-serif text-lg font-semibold text-ink">{title}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-muted">{body}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </section>

      <RecentPapers />

      {/* Closing CTA */}
      <section className="mx-auto w-full max-w-7xl px-5 pb-20">
        <Reveal>
          <div className="relative overflow-hidden rounded-3xl bg-accent px-8 py-12 text-accent-ink sm:px-12">
            <div className="ruled absolute inset-0 opacity-10" />
            <div className="relative flex flex-col items-start justify-between gap-6 md:flex-row md:items-center">
              <div>
                <h2 className="font-serif text-3xl font-semibold">What do you want to understand today?</h2>
                <p className="mt-2 opacity-80">Ask about a method, compare two papers, or find what&apos;s new on a topic.</p>
              </div>
              <Link href="/chat" className="inline-flex items-center gap-2 rounded-xl bg-accent-ink px-5 py-3 text-sm font-semibold text-accent transition hover:opacity-90">
                Open research chat <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>
        </Reveal>
      </section>

      <Footer />
    </main>
  );
}
