import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export function Markdown({ text, streaming = false }: { text: string; streaming?: boolean }) {
  return (
    <div
      className={`prose prose-neutral max-w-none dark:prose-invert prose-p:leading-relaxed prose-headings:font-serif prose-headings:font-semibold prose-a:text-accent prose-code:rounded prose-code:bg-accent-soft prose-code:px-1 prose-code:py-0.5 prose-code:before:content-none prose-code:after:content-none prose-pre:bg-surface-2 prose-pre:text-ink prose-pre:border prose-pre:border-line text-[15px] text-ink ${streaming ? "[&>*:last-child]:caret" : ""}`}
    >
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: (props) => <a {...props} target="_blank" rel="noreferrer" /> }}>
        {text}
      </ReactMarkdown>
    </div>
  );
}
