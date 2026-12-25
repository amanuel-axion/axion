import { useState } from "react";
import { Check, Download, Loader2, X } from "lucide-react";

interface CatalogItem {
  alias: string;
  label: string;
  meta: string;
  filename: string;
  url: string;
}

const CATALOG: CatalogItem[] = [
  {
    alias: "bitnet2b",
    label: "BitNet b1.58 2B4T",
    meta: "TQ2_0 · 1.15 GB · Ternary",
    filename: "bitnet-2b4t-tq2_0.gguf",
    url: "https://huggingface.co/Synapticode/bitnet-b1.58-2B-4T-tq2_0-gguf/resolve/main/bitnet-2b4t-tq2_0.gguf",
  },
  {
    alias: "mamba2",
    label: "Mamba-2 130M",
    meta: "Q8_0 · 172 MB · O(1) State",
    filename: "mamba2-130m-q8_0.gguf",
    url: "https://huggingface.co/rpatel622/mamba2-130m-hf-Q8_0-GGUF/resolve/main/mamba2-130m-hf-q8_0.gguf",
  },
  {
    alias: "smol360m",
    label: "SmolLM2 360M Instruct",
    meta: "Q8_0 · 369 MB · Fast CPU",
    filename: "smol360m-q8.gguf",
    url: "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smolllm2-360m-instruct-q8_0.gguf",
  },
];

interface Props {
  open: boolean;
  onClose: () => void;
  existingAliases: string[];
  onDownloaded: () => void;
}

export function ModelManagerModal({ open, onClose, existingAliases, onDownloaded }: Props) {
  const [url, setUrl] = useState("");
  const [alias, setAlias] = useState("");
  const [busyAlias, setBusyAlias] = useState<string | null>(null);
  const [pct, setPct] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [doneMsg, setDoneMsg] = useState<string | null>(null);

  if (!open) return null;

  const startDownload = async (itemAlias: string, itemUrl: string, filename: string) => {
    setError(null);
    setDoneMsg(null);
    setBusyAlias(itemAlias);
    setPct(0);

    try {
      const res = await fetch("/api/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ alias: itemAlias, url: itemUrl, filename }),
      });
      if (!res.ok || !res.body) {
        const text = await res.text();
        setError(text || `HTTP ${res.status}`);
        setBusyAlias(null);
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() ?? "";
        for (const ev of events) {
          const line = ev.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const payload = JSON.parse(line.slice(6)) as { state: string; pct?: number; error?: string };
          if (payload.state === "downloading" && typeof payload.pct === "number") {
            setPct(payload.pct);
          } else if (payload.state === "done") {
            setPct(100);
            setDoneMsg(`Installed ${itemAlias}`);
            onDownloaded();
          } else if (payload.state === "error") {
            setError(payload.error ?? "Download failed");
          }
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Network error");
    } finally {
      setBusyAlias(null);
    }
  };

  const handleCustom = () => {
    const trimmed = url.trim();
    const parts = trimmed.split("/");
    const filename = parts[parts.length - 1] ?? "";
    const derivedAlias = (alias.trim() || filename.replace(/\.gguf$/i, "")).toLowerCase().replace(/[^a-z0-9_-]/g, "");
    if (!trimmed || !filename.endsWith(".gguf")) {
      setError("Enter a direct https://huggingface.co/.../*.gguf URL.");
      return;
    }
    void startDownload(derivedAlias, trimmed, filename);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-[var(--border-strong)] bg-[var(--surface)] p-5 shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[var(--fg)]">Download GGUF Model</h2>
            <p className="text-xs text-[var(--muted)]">Pull directly from Hugging Face into your local folder</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-2">
          {CATALOG.map((item) => {
            const installed = existingAliases.includes(item.alias);
            const busy = busyAlias === item.alias;
            return (
              <div
                key={item.alias}
                className="flex items-center justify-between rounded-xl border border-[var(--border)] bg-[var(--bg)] px-3.5 py-2.5"
              >
                <div>
                  <div className="text-[13px] font-medium text-[var(--fg)]">{item.label}</div>
                  <div className="font-mono text-[11px] text-[var(--muted)]">{item.meta}</div>
                </div>
                {installed ? (
                  <span className="flex items-center gap-1 rounded-lg border border-[var(--border)] px-2.5 py-1 text-[11px] text-[#10b981]">
                    <Check className="h-3 w-3" /> Installed
                  </span>
                ) : (
                  <button
                    type="button"
                    disabled={busyAlias !== null}
                    onClick={() => void startDownload(item.alias, item.url, item.filename)}
                    className="flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-xs text-[var(--fg)] transition hover:bg-[var(--surface-hover)] disabled:opacity-50"
                  >
                    {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
                    {busy ? `${pct}%` : "Get"}
                  </button>
                )}
              </div>
            );
          })}
        </div>

        <div className="mt-4 border-t border-[var(--border)] pt-4">
          <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-[var(--muted)]">
            Custom Hugging Face URL
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              placeholder="Alias (optional)"
              value={alias}
              onChange={(e) => setAlias(e.target.value)}
              className="w-28 rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-xs text-[var(--fg)] outline-none focus:border-[#60a5fa]"
            />
            <input
              type="text"
              placeholder="https://huggingface.co/.../resolve/main/model.gguf"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              className="min-w-0 flex-1 rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-xs text-[var(--fg)] outline-none focus:border-[#60a5fa]"
            />
            <button
              type="button"
              disabled={busyAlias !== null}
              onClick={handleCustom}
              className="rounded-lg bg-[var(--send-bg)] px-3 py-1.5 text-xs font-medium text-[var(--send-fg)] transition hover:opacity-85 disabled:opacity-40"
            >
              Pull
            </button>
          </div>
        </div>

        {busyAlias && (
          <div className="mt-3">
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border)]">
              <div className="h-full bg-[#60a5fa] transition-all" style={{ width: `${pct}%` }} />
            </div>
          </div>
        )}
        {error && <div className="mt-2.5 text-xs text-red-400">{error}</div>}
        {doneMsg && <div className="mt-2.5 text-xs text-[#10b981]">{doneMsg}</div>}
      </div>
    </div>
  );
}
