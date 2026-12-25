import { useState } from "react";
import { Check, ChevronLeft, ChevronRight, Copy, Pencil } from "lucide-react";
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

function renderContent(text: string) {
  const parts = text.split(/```(\w*)\n([\s\S]*?)```/g);
  const nodes: JSX.Element[] = [];

  for (let i = 0; i < parts.length; i += 3) {
    const plain = parts[i];
    if (plain) {
      nodes.push(
        <p key={`p-${i}`} className="whitespace-pre-wrap text-[14.5px] leading-7 text-[var(--fg)]">
          {plain}
        </p>,
      );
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
}

export function MessageItem({ message, disabled, onEdit, onSwitchVersion }: MessageItemProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);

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

  return (
    <div className="flex items-start gap-3">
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
        {typeof message.tokPerSec === "number" && typeof message.tokens === "number" && (
          <div className="mt-2 font-mono text-[11px] text-[var(--muted)]">
            {message.tokPerSec.toFixed(2)} tok/s · {message.tokens} tokens · CPU
          </div>
        )}
      </div>
    </div>
  );
}
