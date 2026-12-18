import Link from "next/link";

export function LogoMark({ className = "h-7 w-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect x="1" y="1" width="30" height="30" rx="8" fill="var(--accent)" />
      <path d="M10 8.5h8.2a5.3 5.3 0 0 1 0 10.6H13.6V23.5H10z" fill="none" stroke="var(--accent-ink)" strokeWidth="2.2" strokeLinejoin="round" />
      <path d="M13.6 12.2h4.3a1.6 1.6 0 0 1 0 3.2h-4.3" fill="var(--accent-ink)" opacity="0.55" />
      <circle cx="22.5" cy="22.5" r="2.2" fill="var(--accent-ink)" />
    </svg>
  );
}

export function Logo() {
  return (
    <Link href="/" className="flex items-center gap-2.5 group" aria-label="PaperPilot home">
      <LogoMark className="h-7 w-7 transition-transform group-hover:-rotate-6" />
      <span className="font-serif text-[19px] font-semibold tracking-tight text-ink">PaperPilot</span>
    </Link>
  );
}
