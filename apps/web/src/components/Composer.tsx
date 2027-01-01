import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Check,
  ChevronUp,
  FileText,
  Paperclip,
  SlidersHorizontal,
  Square,
  X,
} from "lucide-react";
import { extractFileText } from "../api";
import type { LocalModel } from "../types";
import { formatModelName, ModelAvatar } from "./ModelAvatar";

export interface AttachedFile {
  id: string;
  name: string;
  content: string;
  size: number;
}

interface ComposerProps {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onStop: () => void;
  generating: boolean;
  activeAlias: string;
  models: LocalModel[];
  onSwitchModel: (alias: string) => void;
  temperature: number;
  topP: number;
  maxTokens: number;
  onTemperatureChange: (v: number) => void;
  onTopPChange: (v: number) => void;
  onMaxTokensChange: (v: number) => void;
  attachments: AttachedFile[];
  onAddAttachments: (files: AttachedFile[]) => void;
  onRemoveAttachment: (id: string) => void;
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
  temperature,
  topP,
  maxTokens,
  onTemperatureChange,
  onTopPChange,
  onMaxTokensChange,
  attachments,
  onAddAttachments,
  onRemoveAttachment,
}: ComposerProps) {
  const [modelOpen, setModelOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const settingsRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const activeModel = models.find((m) => m.alias === activeAlias) ?? models[0];

  useEffect(() => {
    if (!modelOpen && !settingsOpen) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (modelOpen && menuRef.current && !menuRef.current.contains(target)) {
        setModelOpen(false);
      }
      if (settingsOpen && settingsRef.current && !settingsRef.current.contains(target)) {
        setSettingsOpen(false);
      }
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [modelOpen, settingsOpen]);

  const readFiles = async (list: FileList | null) => {
    if (!list || list.length === 0) return;
    const MAX_INLINE_CHARS = 48_000;
    setFileError(null);
    setExtracting(true);
    const loaded: AttachedFile[] = [];
    const errors: string[] = [];
    try {
      for (const file of Array.from(list)) {
        try {
          const lower = file.name.toLowerCase();
          let raw: string;
          if (lower.endsWith(".pdf") || lower.endsWith(".docx")) {
            const extracted = await extractFileText(file);
            raw = extracted.warning
              ? `[Note: ${extracted.warning}]\n${extracted.text}`
              : extracted.text;
          } else {
            raw = await file.text();
          }
          const content =
            raw.length > MAX_INLINE_CHARS
              ? raw.slice(0, MAX_INLINE_CHARS) +
                `\n...[truncated at ${MAX_INLINE_CHARS.toLocaleString()} chars]`
              : raw;
          loaded.push({
            id: `${file.name}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            name: file.name,
            content,
            size: file.size,
          });
        } catch (err) {
          const msg = err instanceof Error ? err.message : `Could not read ${file.name}`;
          errors.push(`${file.name}: ${msg}`);
        }
      }
      if (loaded.length > 0) onAddAttachments(loaded);
      if (errors.length > 0) setFileError(errors.join(" · "));
    } finally {
      setExtracting(false);
    }
  };

  const canSend = value.trim().length > 0 || attachments.length > 0;

  return (
    <div className="px-4 pb-5 pt-2">
      <div
        className="mx-auto max-w-3xl"
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void readFiles(e.dataTransfer.files);
        }}
      >
        <div
          className={`rounded-2xl border bg-[var(--surface)] px-3.5 pb-2.5 pt-3 shadow-lg transition-colors ${
            dragging ? "border-[#60a5fa]" : "border-[var(--border)]"
          }`}
        >
          {(extracting || fileError) && (
        <div className="mb-2 flex items-center justify-between gap-2 rounded-xl border border-[var(--border)] bg-[var(--code-bg)] px-3 py-1.5 text-xs">
          {extracting ? (
            <span className="text-[var(--fg-soft)]">Extracting text from attached file...</span>
          ) : (
            <span className="text-red-400">{fileError}</span>
          )}
          {fileError && !extracting && (
            <button
              type="button"
              onClick={() => setFileError(null)}
              className="rounded p-0.5 text-[var(--muted)] transition hover:text-[var(--fg)]"
              aria-label="Dismiss file error"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      )}
      {attachments.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-1.5">
              {attachments.map((f) => (
                <span
                  key={f.id}
                  className="flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[11px] text-[var(--fg-soft)]"
                >
                  <FileText className="h-3 w-3 shrink-0" />
                  <span className="max-w-[160px] truncate">{f.name}</span>
                  <span className="font-mono text-[10px] text-[var(--muted)]">
                    {f.size >= 1024 ? `${(f.size / 1024).toFixed(1)} KB` : `${f.size} B`}
                  </span>
                  <button
                    type="button"
                    onClick={() => onRemoveAttachment(f.id)}
                    title="Remove file"
                    className="rounded p-0.5 text-[var(--muted)] hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              ))}
            </div>
          )}

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".png,.jpg,.jpeg,.webp,.bmp,.pdf,.docx,.txt,.md,.csv,.json,.log,.xml,.rs,.py,.js,.ts,.tsx,.jsx,.html,.css,.toml,.yaml,.yml,.c,.h,.cpp,.hpp,.cc,.zig,.asm,.s,.go,.java,.kt,.swift,.cs,.sql,.sh,.ps1"
            className="hidden"
            onChange={(e) => {
              void readFiles(e.target.files);
              e.target.value = "";
            }}
          />

          <textarea
            rows={1}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if (!generating && canSend) onSend();
              }
            }}
            placeholder="Ask Axion anything..."
            className="max-h-40 w-full resize-none bg-transparent px-0.5 text-[14.5px] leading-relaxed text-[var(--fg)] placeholder:text-[var(--muted)] outline-none"
          />

          {/* Tight left toolbar group, Send/Stop alone on right */}
          <div className="mt-2.5 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              {/* Attach file */}
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                title="Attach text or code file"
                className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
              >
                <Paperclip className="h-3.5 w-3.5" />
              </button>

              {/* Sampling popover */}
              <div ref={settingsRef} className="relative">
                <button
                  type="button"
                  onClick={() => {
                    setSettingsOpen((v) => !v);
                    setModelOpen(false);
                  }}
                  title="Sampling settings"
                  className="flex h-7 w-7 items-center justify-center rounded-lg text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                </button>
                {settingsOpen && (
                  <div className="absolute bottom-10 left-0 z-30 w-64 space-y-3 rounded-xl border border-[var(--border-strong)] bg-[var(--surface)] p-3.5 shadow-2xl">
                    <div>
                      <div className="mb-1 flex justify-between text-[11px] text-[var(--fg-soft)]">
                        <span>Temperature</span>
                        <span className="font-mono text-[var(--fg)]">{temperature.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1.5}
                        step={0.05}
                        value={temperature}
                        onChange={(e) => onTemperatureChange(Number(e.target.value))}
                        className="w-full accent-[#60a5fa]"
                      />
                    </div>
                    <div>
                      <div className="mb-1 flex justify-between text-[11px] text-[var(--fg-soft)]">
                        <span>Top-P</span>
                        <span className="font-mono text-[var(--fg)]">{topP.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={1}
                        step={0.05}
                        value={topP}
                        onChange={(e) => onTopPChange(Number(e.target.value))}
                        className="w-full accent-[#60a5fa]"
                      />
                    </div>
                    <div>
                      <div className="mb-1 flex justify-between text-[11px] text-[var(--fg-soft)]">
                        <span>Max Tokens</span>
                        <span className="font-mono text-[var(--fg)]">{maxTokens}</span>
                      </div>
                      <input
                        type="range"
                        min={256}
                        max={8192}
                        step={256}
                        value={maxTokens}
                        onChange={(e) => onMaxTokensChange(Number(e.target.value))}
                        className="w-full accent-[#60a5fa]"
                      />
                    </div>
                  </div>
                )}
              </div>

              <span className="mx-0.5 h-4 w-px bg-[var(--border)]" />

              {/* Compact model selector */}
              <div ref={menuRef} className="relative">
                <button
                  type="button"
                  onClick={() => {
                    setModelOpen((v) => !v);
                    setSettingsOpen(false);
                  }}
                  className="flex h-7 items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2 text-xs text-[var(--fg)] transition hover:border-[var(--border-strong)] hover:bg-[var(--surface-hover)]"
                >
                  {activeModel && (
                    <>
                      <ModelAvatar name={formatModelName(activeModel.name, activeModel.alias)} size="sm" />
                      <span className="max-w-[180px] truncate font-medium">
                        {formatModelName(activeModel.name, activeModel.alias)}
                      </span>
                      <span className="rounded bg-[var(--surface)] px-1 py-0.5 font-mono text-[10px] text-[var(--muted)]">
                        {activeModel.quant}
                      </span>
                    </>
                  )}
                  <ChevronUp className="h-3 w-3 text-[var(--muted)]" />
                </button>

                {modelOpen && (
                  <div className="absolute bottom-10 left-0 z-30 w-64 overflow-hidden rounded-xl border border-[var(--border-strong)] bg-[var(--surface)] p-1 shadow-2xl">
                    {models.map((m) => {
                      const active = m.alias === activeAlias;
                      return (
                        <button
                          key={m.alias}
                          type="button"
                          onClick={() => {
                            setModelOpen(false);
                            if (!active) onSwitchModel(m.alias);
                          }}
                          className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left transition ${
                            active
                              ? "bg-[var(--surface-hover)] text-[var(--fg)]"
                              : "text-[var(--fg-soft)] hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
                          }`}
                        >
                          <ModelAvatar name={formatModelName(m.name, m.alias)} size="sm" />
                          <div className="min-w-0 flex-1">
                            <div className="truncate text-xs font-medium">
                              {formatModelName(m.name, m.alias)}
                            </div>
                            <div className="font-mono text-[10px] text-[var(--muted)]">
                              {m.quant} · {m.size_gb.toFixed(1)} GB
                            </div>
                          </div>
                          {active && <Check className="h-3.5 w-3.5 shrink-0 text-[#60a5fa]" />}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            {generating ? (
              <button
                type="button"
                onClick={onStop}
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--send-bg)] text-[var(--send-fg)] transition hover:opacity-85"
                title="Stop generating"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="button"
                onClick={onSend}
                disabled={!canSend}
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--send-bg)] text-[var(--send-fg)] transition hover:opacity-85 disabled:cursor-not-allowed disabled:opacity-30"
                title="Send message"
              >
                <ArrowUp className="h-4 w-4 stroke-[2.5]" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
