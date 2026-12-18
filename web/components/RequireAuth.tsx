"use client";

/**
 * Wraps a page that the API won't serve anonymously.
 *
 * Both /ask and /agentic_ask 401 without a bearer token, so gating here turns
 * "mysterious error after you hit send" into "sign in first".
 */

import { Loader2 } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { SignInPanel } from "@/components/SignInPanel";

export function RequireAuth({ children }: { children: React.ReactNode }) {
  const { session, loading } = useAuth();

  // Don't flash the sign-in form while the stored session is being restored.
  if (loading) {
    return (
      <div className="flex flex-1 items-center justify-center py-24">
        <Loader2 className="h-5 w-5 animate-spin text-faint" />
      </div>
    );
  }

  if (!session) return <SignInPanel />;
  return <>{children}</>;
}
