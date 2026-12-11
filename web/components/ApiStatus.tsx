"use client";

import { useEffect, useState } from "react";
import { getHealth } from "@/lib/api";

type State = "checking" | "ok" | "degraded" | "offline";

export function ApiStatus() {
  const [state, setState] = useState<State>("checking");

  useEffect(() => {
    let alive = true;
    const check = () =>
      getHealth()
        .then((h) => alive && setState(h.status === "ok" ? "ok" : "degraded"))
        .catch(() => alive && setState("offline"));
    check();
    const timer = setInterval(check, 60_000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  const styles: Record<State, { dot: string; text: string }> = {
    checking: { dot: "bg-faint animate-pulse", text: "Connecting" },
    ok: { dot: "bg-success", text: "API online" },
    degraded: { dot: "bg-warning", text: "API degraded" },
    offline: { dot: "bg-danger", text: "API offline" },
  };

  return (
    <span className="hidden sm:inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-xs text-muted" title={styles[state].text}>
      <span className="relative flex h-2 w-2">
        {state === "ok" && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-success opacity-40" />}
        <span className={`relative inline-flex h-2 w-2 rounded-full ${styles[state].dot}`} />
      </span>
      {styles[state].text}
    </span>
  );
}
