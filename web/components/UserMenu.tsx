"use client";

/** Nav slot: who's signed in, and a way out. */

import Link from "next/link";
import { LogIn, LogOut } from "lucide-react";
import { useAuth } from "@/lib/auth";

export function UserMenu() {
  const { email, session, loading, signOut } = useAuth();

  if (loading) return <span className="h-8 w-8 animate-pulse rounded-full bg-surface-2" />;

  if (!session) {
    return (
      <Link href="/chat" className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-2 text-sm text-muted transition hover:text-ink">
        <LogIn className="h-4 w-4" />
        <span className="hidden sm:inline">Sign in</span>
      </Link>
    );
  }

  return (
    <div className="flex items-center gap-2">
      <span title={email ?? undefined} className="hidden max-w-[12rem] truncate rounded-full border border-line bg-surface px-3 py-1.5 text-[12.5px] text-muted lg:inline-block">
        {email}
      </span>
      <button
        type="button"
        onClick={signOut}
        aria-label="Sign out"
        className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-2.5 py-2 text-sm text-muted transition hover:text-ink"
      >
        <LogOut className="h-4 w-4" />
      </button>
    </div>
  );
}
