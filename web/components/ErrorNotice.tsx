import { PlugZap } from "lucide-react";

export function ErrorNotice({ message, compact = false }: { message: string; compact?: boolean }) {
  return (
    <div className={`flex gap-3 rounded-xl border border-danger/30 bg-danger-soft ${compact ? "p-3" : "p-5"}`}>
      <PlugZap className="mt-0.5 h-5 w-5 shrink-0 text-danger" />
      <div className="text-sm">
        <p className="font-medium text-ink">Something went wrong</p>
        <p className="mt-0.5 text-muted">{message}</p>
      </div>
    </div>
  );
}
