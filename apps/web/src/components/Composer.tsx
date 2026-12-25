import { useEffect, useRef, useState } from "react";
import { ArrowUp, Check, ChevronUp, Square } from "lucide-react";
import type { LocalModel } from "../types";
import { ModelAvatar } from "./ModelAvatar";

interface ComposerProps {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onStop: () => void;
  generating: boolean;
  activeAlias: string;
  models: LocalModel[];
  onSwitchModel: (alias: string) => void;
}

export function Composer({
  value,
  onChange,
  onSend,
  onStop,
  generating,
  activeAlias,
  models,
  onSwitchModel,
}: ComposerProps) {
  const [open, setOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  const activeModel = models.find((m) => m.alias === activeAlias) ?? models[0];

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-5 pt-2">
      <div className="prism-border rounded-2xl p-3 transition-shadow">
        <textarea
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              if (!generating && value.trim()) onSend();
            }
          }}
          placeholder="Ask Axion anything..."
          className="max-h-40 w-full resize-none bg-transparent px-1 py-1 text-[14.5px] text-[var(--fg)] placeholder-[var(--muted)] outline-none"
        />
        <div className="mt-2 flex items-center justify-between gap-2">
          <div ref={menuRef} className="relative">
            <button
              type="button"
              onClick={() => setOpen((prev) => !prev)}
              disabled={generating || models.length === 0}
              className="flex items-center gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-1 text-xs text-[var(--fg)] transition hover:bg-[var(--surface-hover)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <ModelAvatar name={activeModel?.name ?? activeAlias} size="sm" />
              <span className="max-w-[180px] truncate font-medium">
                {activeModel ? activeModel.name : activeAlias || "default"}
              </span>
              {activeModel && (
                <span className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--muted)]">
                  {activeModel.quant}
                </span>
              )}
              <ChevronUp
                className={`h-3.5 w-3.5 text-[var(--muted)] transition-transform duration-150 ${
                  open ? "rotate-180" : ""
                }`}
              />
            </button>

            {open && models.length > 0 && (
              <div
                className="absolute bottom-full left-0 z-50 mb-2.5 w-80 overflow-hidden rounded-2xl border border-[var(--border-strong)] bg-[var(--popover)] p-1.5"
                style={{ boxShadow: "var(--shadow)" }}
              >
                <div className="px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                  Select Local Model
                </div>
                <div className="space-y-1">
                  {models.map((m) => {
                    const isSelected = m.alias === activeAlias;
                    return (
                      <button
                        key={m.alias}
                        type="button"
                        onClick={() => {
                          setOpen(false);
                          if (!isSelected) onSwitchModel(m.alias);
                        }}
                        className={`flex w-full items-center justify-between gap-2.5 rounded-xl px-2.5 py-2 text-left transition ${
                          isSelected
                            ? "bg-[var(--surface-hover)] text-[var(--fg)]"
                            : "text-[var(--fg-soft)] hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
                        }`}
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          <ModelAvatar name={m.name} size="md" />
                          <div className="min-w-0">
                            <div className="truncate text-xs font-semibold">{m.name}</div>
                            <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] text-[var(--muted)]">
                              <span>{m.quant}</span>
                              <span>·</span>
                              <span>{m.size_gb.toFixed(1)} GB</span>
                            </div>
                          </div>
                        </div>
                        {isSelected && (
                          <Check className="h-4 w-4 shrink-0 text-[var(--fg)]" />
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {generating ? (
            <button
              onClick={onStop}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--send-bg)] text-[var(--send-fg)] transition hover:opacity-85"
              title="Stop generating"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
            </button>
          ) : (
            <button
              onClick={onSend}
              disabled={!value.trim()}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--send-bg)] text-[var(--send-fg)] transition hover:opacity-85 disabled:cursor-not-allowed disabled:opacity-30"
              title="Send message"
            >
              <ArrowUp className="h-4 w-4 stroke-[2.5]" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
