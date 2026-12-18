"use client";

/** Email + password sign-in. Shown by <RequireAuth> on gated pages. */

import { useState } from "react";
import { LogIn, Loader2, MailCheck } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { LogoMark } from "@/components/Logo";

export function SignInPanel() {
  const { signIn, signUp, configured } = useAuth();
  const [mode, setMode] = useState<"in" | "up">("in");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmSent, setConfirmSent] = useState(false);

  if (!configured) {
    return (
      <Shell title="Sign-in isn't configured">
        <p className="text-[13.5px] leading-relaxed text-muted">
          Set <code className="rounded bg-surface-2 px-1 font-mono text-[12px]">NEXT_PUBLIC_SUPABASE_URL</code> and{" "}
          <code className="rounded bg-surface-2 px-1 font-mono text-[12px]">NEXT_PUBLIC_SUPABASE_ANON_KEY</code> in{" "}
          <code className="rounded bg-surface-2 px-1 font-mono text-[12px]">web/.env.local</code>, then restart the dev server.
        </p>
      </Shell>
    );
  }

  if (confirmSent) {
    return (
      <Shell title="Check your inbox">
        <p className="flex items-start gap-2 text-[13.5px] leading-relaxed text-muted">
          <MailCheck className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
          We sent a confirmation link to {email}. Open it, then sign in.
        </p>
      </Shell>
    );
  }

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (mode === "in") {
        await signIn(email, password);
      } else {
        const { needsConfirmation } = await signUp(email, password);
        if (needsConfirmation) setConfirmSent(true);
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Shell title={mode === "in" ? "Sign in to PaperPilot" : "Create an account"}>
      <form onSubmit={submit} className="space-y-3">
        <label className="block">
          <span className="text-xs font-medium text-muted">Email</span>
          <input
            type="email"
            required
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="mt-1 w-full rounded-lg border border-line bg-paper px-3 py-2 text-sm text-ink outline-none transition focus:border-accent/60"
          />
        </label>
        <label className="block">
          <span className="text-xs font-medium text-muted">Password</span>
          <input
            type="password"
            required
            minLength={6}
            autoComplete={mode === "in" ? "current-password" : "new-password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="mt-1 w-full rounded-lg border border-line bg-paper px-3 py-2 text-sm text-ink outline-none transition focus:border-accent/60"
          />
        </label>

        {error && <p className="rounded-lg bg-danger-soft px-3 py-2 text-[12.5px] text-danger">{error}</p>}

        <button
          type="submit"
          disabled={busy}
          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-accent-ink transition hover:opacity-90 disabled:opacity-60"
        >
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <LogIn className="h-4 w-4" />}
          {mode === "in" ? "Sign in" : "Sign up"}
        </button>
      </form>

      <button
        type="button"
        onClick={() => {
          setMode((m) => (m === "in" ? "up" : "in"));
          setError(null);
        }}
        className="mt-4 text-[12.5px] text-muted underline-offset-4 transition hover:text-ink hover:underline"
      >
        {mode === "in" ? "No account? Sign up" : "Already have an account? Sign in"}
      </button>
    </Shell>
  );
}

function Shell({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="mx-auto flex w-full max-w-sm flex-col items-center px-5 py-20">
      <LogoMark className="h-9 w-9 text-accent" />
      <h1 className="mt-4 font-serif text-2xl font-semibold text-ink">{title}</h1>
      <div className="mt-6 w-full rounded-2xl border border-line bg-surface p-5">{children}</div>
    </div>
  );
}
