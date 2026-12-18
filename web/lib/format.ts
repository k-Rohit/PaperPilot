/** Pure display helpers. No network, no state — safe to use anywhere. */

/** "2026-12-15T10:04:00Z" → "15 Dec 2026". Empty string for missing/invalid input. */
export function formatDate(value?: string | null): string {
  if (!value) return "";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

/**
 * Author list, truncated. formatAuthors(["A","B","C"], 2) → "A, B +1".
 * Without a limit it joins all of them.
 */
export function formatAuthors(authors: string[] = [], limit?: number): string {
  if (authors.length === 0) return "";
  if (!limit || authors.length <= limit) return authors.join(", ");
  return `${authors.slice(0, limit).join(", ")} +${authors.length - limit}`;
}

/** Milliseconds → "1.4s". Returns "" for undefined so callers can render it bare. */
export function seconds(ms?: number): string {
  if (ms === undefined || ms === null || Number.isNaN(ms)) return "";
  return `${(ms / 1000).toFixed(1)}s`;
}

/** Epoch ms → "just now" / "5m ago" / "3h ago" / "15 Dec 2026". */
export function relTime(at: number): string {
  const diff = Date.now() - at;
  const mins = Math.floor(diff / 60_000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days < 7) return `${days}d ago`;
  return formatDate(new Date(at).toISOString());
}

/**
 * Pull the arXiv id out of a PDF/abs URL.
 * "https://arxiv.org/pdf/2401.12345v1.pdf" → "2401.12345v1"
 * Returns "" when the URL isn't an arXiv link.
 */
export function arxivIdFromUrl(url?: string | null): string {
  if (!url) return "";
  const m = url.match(/arxiv\.org\/(?:pdf|abs)\/([^/?#]+?)(?:\.pdf)?$/i);
  return m ? m[1] : "";
}
