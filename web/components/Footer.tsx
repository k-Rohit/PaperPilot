import { LogoMark } from "./Logo";

export function Footer() {
  return (
    <footer className="mt-auto border-t border-line">
      <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 px-5 py-8 text-sm text-muted sm:flex-row">
        <span className="flex items-center gap-2">
          <LogoMark className="h-5 w-5" />
          <span className="font-serif text-ink">PaperPilot</span>
          <span className="text-faint">· agentic RAG over arXiv</span>
        </span>
        <span className="text-xs text-faint">FastAPI · LangGraph · Pinecone · Postgres · Next.js</span>
        <a href="https://github.com/k-Rohit/PaperPilot" target="_blank" rel="noreferrer" className="text-xs hover:text-ink">
          Source on GitHub
        </a>
      </div>
    </footer>
  );
}
