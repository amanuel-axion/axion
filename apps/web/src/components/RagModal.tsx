import { useState } from "react";
import { Check, Copy, Database, Paperclip, Search, X } from "lucide-react";
import {
  indexRagPath,
  queryRag,
  type RagHit,
  type RagIndexStats,
  type RagQueryResult,
} from "../api";
import type { AttachedFile } from "./Composer";

interface RagModalProps {
  open: boolean;
  onClose: () => void;
  onAttach: (file: AttachedFile) => void;
}

export function RagModal({ open, onClose, onAttach }: RagModalProps) {
  const [path, setPath] = useState(".");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [indexing, setIndexing] = useState(false);
  const [searching, setSearching] = useState(false);
  const [stats, setStats] = useState<RagIndexStats | null>(null);
  const [result, setResult] = useState<RagQueryResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copiedCit, setCopiedCit] = useState<string | null>(null);

  if (!open) return null;

  const handleIndex = async () => {
    setError(null);
    setIndexing(true);
    try {
      const s = await indexRagPath(path.trim() || ".");
      setStats(s);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Indexing failed");
    } finally {
      setIndexing(false);
    }
  };

  const handleSearch = async () => {
    const q = query.trim();
    if (!q) return;
    setError(null);
    setSearching(true);
    try {
      const r = await queryRag(q, path.trim() || ".", topK);
      setResult(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Search failed");
    } finally {
      setSearching(false);
    }
  };

  const handleCopy = async (citation: string) => {
    try {
      await navigator.clipboard.writeText(citation);
      setCopiedCit(citation);
      setTimeout(() => setCopiedCit(null), 1200);
    } catch {
      // clipboard unavailable
    }
  };

  const handleAttachHit = (hit: RagHit) => {
    const header = hit.symbol
      ? `[${hit.citation}] (${hit.symbol})`
      : `[${hit.citation}]`;
    onAttach({
      id: `rag-${hit.citation}-${Date.now()}`,
      name: hit.citation,
      content: `${header}\n${hit.snippet}`,
      size: hit.snippet.length,
    });
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm">
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--surface)] shadow-2xl">
        <div className="flex items-center justify-between border-b border-[var(--border)] px-5 py-3.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--fg)]">
            <Database className="h-4 w-4 text-[#10b981]" />
            <span>Local RAG Index (BM25 + Trigram RRF)</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[var(--muted)] transition hover:bg-[var(--surface-hover)] hover:text-[var(--fg)]"
            aria-label="Close RAG panel"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder="Folder or file path (e.g. .)"
              className="min-w-[200px] flex-1 rounded-xl border border-[var(--border)] bg-[var(--code-bg)] px-3 py-2 font-mono text-xs text-[var(--fg)] outline-none focus:border-[#10b981]"
            />
            <button
              type="button"
              onClick={handleIndex}
              disabled={indexing}
              className="rounded-xl bg-[#10b981] px-4 py-2 text-xs font-medium text-white transition hover:bg-[#059669] disabled:opacity-50"
            >
              {indexing ? "Indexing..." : "Index"}
            </button>
          </div>

          {stats && (
            <div className="rounded-xl border border-[var(--border)] bg-[var(--code-bg)] px-3.5 py-2.5 font-mono text-[11px] text-[var(--fg-soft)]">
              {stats.total_files} files · {stats.total_chunks} chunks · updated {stats.updated} · unchanged {stats.unchanged} · {stats.elapsed_ms.toFixed(1)} ms
              {stats.compressed_pdf > 0 && (
                <div className="mt-1 text-amber-500">
                  Note: {stats.compressed_pdf} compressed PDF(s) had undecoded stream(s) (unsupported filter or corrupt data).
                </div>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative flex-1 min-w-[200px]">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-[var(--muted)]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleSearch();
                }}
                placeholder="Search symbol or question (e.g. roofline_analyze)..."
                className="w-full rounded-xl border border-[var(--border)] bg-[var(--code-bg)] py-2 pl-8 pr-3 text-xs text-[var(--fg)] outline-none focus:border-[#10b981]"
              />
            </div>
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded-xl border border-[var(--border)] bg-[var(--code-bg)] px-2.5 py-2 text-xs text-[var(--fg)] outline-none"
            >
              {[3, 5, 8, 12].map((k) => (
                <option key={k} value={k}>
                  Top {k}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={handleSearch}
              disabled={searching || !query.trim()}
              className="rounded-xl border border-[var(--border-strong)] bg-[var(--surface-hover)] px-4 py-2 text-xs font-medium text-[var(--fg)] transition hover:border-[#10b981] disabled:opacity-50"
            >
              {searching ? "Searching..." : "Search"}
            </button>
          </div>

          {error && (
            <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-3.5 py-2 text-xs text-red-400">
              {error}
            </div>
          )}

          {result && (
            <div className="space-y-2.5">
              <div className="font-mono text-[11px] text-[var(--muted)]">
                {result.hits.length} hit(s) in {result.search_ms.toFixed(2)} ms (load {result.load_ms.toFixed(1)} ms · {result.total_chunks} chunks)
              </div>
              {result.hits.map((hit) => (
                <div
                  key={`${hit.rank}-${hit.citation}`}
                  className="overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--code-bg)]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-3 py-2">
                    <div className="min-w-0">
                      <div className="truncate font-mono text-[11px] font-medium text-[var(--fg)]">
                        #{hit.rank} [{hit.citation}]
                        {hit.symbol ? ` · ${hit.symbol}` : ""}
                      </div>
                      <div className="font-mono text-[10px] text-[var(--muted)]">
                        rrf={hit.score.toFixed(4)} · bm25={hit.bm25.toFixed(2)} · tri={hit.trigram.toFixed(2)}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => handleCopy(hit.citation)}
                        className="flex items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[10px] text-[var(--fg-soft)] transition hover:text-[var(--fg)]"
                      >
                        {copiedCit === hit.citation ? (
                          <Check className="h-3 w-3 text-[#10b981]" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        Cite
                      </button>
                      <button
                        type="button"
                        onClick={() => handleAttachHit(hit)}
                        className="flex items-center gap-1 rounded-lg bg-[#10b981]/15 px-2.5 py-1 text-[10px] font-medium text-[#10b981] transition hover:bg-[#10b981]/25"
                      >
                        <Paperclip className="h-3 w-3" />
                        Attach
                      </button>
                    </div>
                  </div>
                  <pre className="max-h-36 overflow-auto p-3 font-mono text-[11px] leading-relaxed text-[var(--fg-soft)]">
                    <code>{hit.snippet}</code>
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
