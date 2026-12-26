"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "motion/react";
import { BookOpenText, MessagesSquare, Sparkles } from "lucide-react";
import { Logo } from "./Logo";
import { ApiStatus } from "./ApiStatus";
import { UserMenu } from "./UserMenu";

const LINKS = [
  { href: "/papers", label: "Library", icon: BookOpenText },
  { href: "/chat", label: "Research chat", icon: MessagesSquare },
];

export function Nav() {
  const pathname = usePathname();
  return (
    <header className="sticky top-0 z-40 border-b border-line/80 bg-paper/80 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-6 px-5">
        <div className="flex items-center gap-8">
          <Logo />
          <nav className="flex items-center gap-1">
            {LINKS.map(({ href, label, icon: Icon }) => {
              const active = pathname?.startsWith(href);
              return (
                <Link key={href} href={href} className={`relative flex items-center gap-2 rounded-lg px-3 py-2 text-sm transition-colors ${active ? "text-ink" : "text-muted hover:text-ink"}`}>
                  {active && (
                    <motion.span layoutId="nav-pill" className="absolute inset-0 rounded-lg bg-surface shadow-sm ring-1 ring-line" transition={{ type: "spring", bounce: 0.2, duration: 0.5 }} />
                  )}
                  <Icon className="relative h-4 w-4" />
                  <span className="relative hidden sm:inline">{label}</span>
                </Link>
              );
            })}
          </nav>
        </div>
        <div className="flex items-center gap-3">
          <ApiStatus />
          <UserMenu />
          <Link href="/chat" className="hidden lg:inline-flex items-center gap-2 rounded-lg bg-accent px-3.5 py-2 text-sm font-medium text-accent-ink shadow-sm transition hover:opacity-90">
            <Sparkles className="h-4 w-4" />
            Ask a question
          </Link>
        </div>
      </div>
    </header>
  );
}
