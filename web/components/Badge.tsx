export function CategoryBadge({ category, active = false }: { category: string; active?: boolean }) {
  return (
    <span className={`inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-[11px] ${active ? "border-accent bg-accent text-accent-ink" : "border-line bg-surface-2 text-muted"}`}>
      {category}
    </span>
  );
}
