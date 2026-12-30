import { useState, type ReactNode } from "react";
import { Check, ChevronLeft, ChevronRight, Copy, FileText, Pencil, RotateCcw } from "lucide-react";
import type { ChatMessage } from "../types";

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="my-3 overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--code-bg)]">
      <div className="flex items-center justify-between border-b border-[var(--border)] px-3.5 py-2 text-xs text-[var(--muted)]">
        <span className="font-mono">{lang || "text"}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="flex items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11px] text-[var(--fg-soft)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
        >
          {copied ? <Check className="h-3 w-3 text-[#10b981]" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-4 font-mono text-[13px] leading-relaxed text-[var(--fg)]">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function CitationChip({ citation }: { citation: string }) {
  const [copied, setCopied] = useState(false);

  const handleClick = async () => {
    try {
      await navigator.clipboard.writeText(citation);
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <button
      type="button"
      onClick={handleClick}
      title={`Copy citation ${citation}`}
      className="mx-0.5 inline-flex items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--code-bg)] px-1.5 py-0.5 align-baseline font-mono text-[0.78em] text-[var(--fg-soft)] transition hover:border-[#10b981] hover:text-[var(--fg)]"
    >
      {copied && <Check className="h-2.5 w-2.5 text-[#10b981]" />}
      <span>{citation}</span>
    </button>
  );
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*|\[[^\]]+\]\(https?:\/\/[^)\s]+\)|\[[^\s\]]+:\d+(?:-\d+)?\])/g;
  const parts = text.split(pattern);
  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code
          key={key}
          className="rounded bg-[var(--code-bg)] px-1.5 py-0.5 font-mono text-[0.88em] text-[var(--fg)]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <strong key={key} className="font-semibold text-[var(--fg)]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length >= 2) {
      return (
        <em key={key} className="italic">
          {part.slice(1, -1)}
        </em>
      );
    }
    const linkMatch = /^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/.exec(part);
    if (linkMatch) {
      return (
        <a
          key={key}
          href={linkMatch[2]}
          target="_blank"
          rel="noopener noreferrer"
          className="underline decoration-[var(--border-strong)] underline-offset-2 transition hover:text-[var(--fg)]"
        >
          {linkMatch[1]}
        </a>
      );
    }
    const citMatch = /^\[([^\s\]]+:\d+(?:-\d+)?)\]$/.exec(part);
    if (citMatch) {
      return <CitationChip key={key} citation={citMatch[1]} />;
    }
    return part;
  });
}

function renderMarkdownBlocks(plain: string, baseKey: string): ReactNode[] {
  const lines = plain.split("\n");
  const out: ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }

    const heading = /^(#{1,3})\s+(.*)$/.exec(line);
    if (heading) {
      const level = heading[1].length;
      const cls =
        level === 1
          ? "mt-4 mb-2 text-lg font-semibold text-[var(--fg)]"
          : level === 2
            ? "mt-3.5 mb-1.5 text-base font-semibold text-[var(--fg)]"
            : "mt-3 mb-1 text-[15px] font-semibold text-[var(--fg)]";
      out.push(
        <div key={`${baseKey}-h-${i}`} className={cls}>
          {renderInline(heading[2], `${baseKey}-h-${i}`)}
        </div>,
      );
      i++;
      continue;
    }

    if (/^[-*_]{3,}$/.test(line.trim())) {
      out.push(<hr key={`${baseKey}-hr-${i}`} className="my-3 border-[var(--border)]" />);
      i++;
      continue;
    }

    if (line.startsWith("> ")) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].startsWith("> ")) {
        quoteLines.push(lines[i].slice(2));
        i++;
      }
      out.push(
        <blockquote
          key={`${baseKey}-q-${i}`}
          className="my-2 border-l-2 border-[var(--border-strong)] pl-3.5 text-[14.5px] leading-7 text-[var(--fg-soft)]"
        >
          {renderInline(quoteLines.join(" "), `${baseKey}-q-${i}`)}
        </blockquote>,
      );
      continue;
    }

    if (/^[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^[-*]\s+/, ""));
        i++;
      }
      out.push(
        <ul
          key={`${baseKey}-ul-${i}`}
          className="my-2 list-disc space-y-1 pl-5 text-[14.5px] leading-7 text-[var(--fg)]"
        >
          {items.map((item, j) => (
            <li key={`${baseKey}-li-${i}-${j}`}>
              {renderInline(item, `${baseKey}-li-${i}-${j}`)}
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    if (/^\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\d+\.\s+/, ""));
        i++;
      }
      out.push(
        <ol
          key={`${baseKey}-ol-${i}`}
          className="my-2 list-decimal space-y-1 pl-5 text-[14.5px] leading-7 text-[var(--fg)]"
        >
          {items.map((item, j) => (
            <li key={`${baseKey}-oli-${i}-${j}`}>
              {renderInline(item, `${baseKey}-oli-${i}-${j}`)}
            </li>
          ))}
        </ol>,
      );
      continue;
    }

    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^(#{1,3})\s+/.test(lines[i]) &&
      !lines[i].startsWith("> ") &&
      !/^[-*]\s+/.test(lines[i]) &&
      !/^\d+\.\s+/.test(lines[i]) &&
      !/^[-*_]{3,}$/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    out.push(
      <p
        key={`${baseKey}-p-${i}`}
        className="my-1.5 whitespace-pre-wrap text-[14.5px] leading-7 text-[var(--fg)]"
      >
        {renderInline(paraLines.join("\n"), `${baseKey}-p-${i}`)}
      </p>,
    );
  }
  return out;
}

function renderContent(text: string): ReactNode[] {
  const parts = text.split(/```(\w*)\n?([\s\S]*?)```/g);
  const nodes: ReactNode[] = [];

  for (let i = 0; i < parts.length; i += 3) {
    const plain = parts[i];
    if (plain) {
      nodes.push(...renderMarkdownBlocks(plain, `b-${i}`));
    }
    if (i + 2 < parts.length) {
      nodes.push(<CodeBlock key={`c-${i}`} lang={parts[i + 1]} code={parts[i + 2].trimEnd()} />);
    }
  }
  return nodes;
}

interface MessageItemProps {
  message: ChatMessage;
  disabled?: boolean;
  onEdit?: (id: string, newContent: string) => void;
  onSwitchVersion?: (id: string, targetIndex: number) => void;
  onRegenerate?: () => void;
}

export function MessageItem({
  message,
  disabled,
  onEdit,
  onSwitchVersion,
  onRegenerate,
}: MessageItemProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);
  const [copiedMsg, setCopiedMsg] = useState(false);

  if (message.role === "user") {
    const versions = message.versions;
    const versionCount = versions?.length ?? 0;
    const versionIndex = message.versionIndex ?? Math.max(0, versionCount - 1);

    if (editing) {
      const save = () => {
        const trimmed = draft.trim();
        if (!trimmed) return;
        setEditing(false);
        onEdit?.(message.id, trimmed);
      };
      return (
        <div className="flex justify-end">
          <div className="w-full max-w-[82%] rounded-2xl border border-[var(--border-strong)] bg-[var(--surface)] p-3 shadow-lg">
            <textarea
              autoFocus
              rows={3}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setDraft(message.content);
                  setEditing(false);
                } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                  e.preventDefault();
                  save();
                }
              }}
              className="w-full resize-none bg-transparent text-[14.5px] leading-relaxed text-[var(--fg)] outline-none"
            />
            <div className="mt-2 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setDraft(message.content);
                  setEditing(false);
                }}
                className="rounded-lg border border-[var(--border)] px-3 py-1 text-xs text-[var(--fg-soft)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={save}
                disabled={!draft.trim()}
                className="rounded-lg bg-[var(--send-bg)] px-3 py-1 text-xs font-medium text-[var(--send-fg)] transition hover:opacity-85 disabled:opacity-40"
              >
                Save &amp; Send
              </button>
            </div>
          </div>
        </div>
      );
    }

    return (
      <div className="flex flex-col items-end gap-1">
        <div className="group flex w-full items-start justify-end gap-2">
          {onEdit && !disabled && (
            <button
              type="button"
              onClick={() => {
                setDraft(message.content);
                setEditing(true);
              }}
              title="Edit message"
              className="mt-2 rounded-md p-1.5 text-[var(--muted)] opacity-0 transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)] group-hover:opacity-100"
            >
              <Pencil className="h-3.5 w-3.5" />
            </button>
          )}
          <div className="max-w-[78%] whitespace-pre-wrap rounded-2xl border border-[var(--border)] bg-[var(--surface)] px-4 py-2.5 text-[14.5px] leading-relaxed text-[var(--fg)] shadow-sm">
            {message.attachments && message.attachments.length > 0 && (
              <div className="mb-1.5 flex flex-wrap justify-end gap-1.5">
                {message.attachments.map((f, idx) => (
                  <span
                    key={`${f.name}-${idx}`}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--code-bg)] px-2.5 py-1 text-xs text-[var(--fg-soft)]"
                  >
                    <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--muted)]" />
                    <span className="max-w-[200px] truncate font-medium text-[var(--fg)]">{f.name}</span>
                    <span className="text-[10px] text-[var(--muted)]">{(f.size / 1024).toFixed(1)} KB</span>
                  </span>
                ))}
              </div>
            )}
            {message.content}
          </div>
        </div>

        {versionCount > 1 && onSwitchVersion && (
          <div className="mr-1 flex items-center gap-1 font-mono text-[11px] text-[var(--muted)]">
            <button
              type="button"
              disabled={disabled || versionIndex <= 0}
              onClick={() => onSwitchVersion(message.id, versionIndex - 1)}
              title="Previous edit"
              className="rounded p-0.5 transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)] disabled:cursor-not-allowed disabled:opacity-30"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="tabular-nums">
              {versionIndex + 1} / {versionCount}
            </span>
            <button
              type="button"
              disabled={disabled || versionIndex >= versionCount - 1}
              onClick={() => onSwitchVersion(message.id, versionIndex + 1)}
              title="Next edit"
              className="rounded p-0.5 transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)] disabled:cursor-not-allowed disabled:opacity-30"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>
    );
  }

  const handleCopyAll = async () => {
    if (!message.content) return;
    await navigator.clipboard.writeText(message.content);
    setCopiedMsg(true);
    setTimeout(() => setCopiedMsg(false), 1500);
  };

  return (
    <div className="group flex items-start gap-3">
      <img
        src="/logo.jpg"
        alt="Axion"
        className="logo-press mt-0.5 h-6 w-6 shrink-0 rounded-md border border-[var(--border)] object-cover"
        onError={(e) => {
          (e.currentTarget as HTMLImageElement).style.display = "none";
        }}
      />
      <div className="min-w-0 flex-1">
        <div className="mb-1 text-xs font-semibold text-[var(--fg)]">Axion</div>
        {message.content ? (
          renderContent(message.content)
        ) : (
          <div className="text-sm text-[var(--muted)]">{message.statusNote || "Thinking..."}</div>
        )}
        <div className="mt-2 flex items-center gap-2">
          {typeof message.tokPerSec === "number" && typeof message.tokens === "number" && (
            <span className="font-mono text-[11px] text-[var(--muted)]">
              {message.tokPerSec.toFixed(2)} tok/s · {message.tokens} tokens · CPU
            </span>
          )}
          {message.content && !disabled && (
            <div className="ml-1 flex items-center gap-0.5 opacity-0 transition group-hover:opacity-100">
              <button
                type="button"
                onClick={handleCopyAll}
                title="Copy response"
                className="rounded-md p-1 text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
              >
                {copiedMsg ? (
                  <Check className="h-3.5 w-3.5 text-[#10b981]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
              </button>
              {onRegenerate && (
                <button
                  type="button"
                  onClick={onRegenerate}
                  title="Regenerate response"
                  className="rounded-md p-1 text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
