import type { LocalModel, ServerStatus } from "./types";

const BASE = "";

export async function fetchStatus(): Promise<ServerStatus> {
  const res = await fetch(`${BASE}/api/status`);
  if (!res.ok) throw new Error("Failed to fetch status");
  return res.json();
}

export async function fetchModels(): Promise<{ active_alias: string; models: LocalModel[] }> {
  const res = await fetch(`${BASE}/api/models`);
  if (!res.ok) throw new Error("Failed to fetch models");
  return res.json();
}

export async function switchModel(alias: string): Promise<ServerStatus> {
  const res = await fetch(`${BASE}/api/switch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alias }),
  });
  if (!res.ok) throw new Error(`Failed to switch to ${alias}`);
  return res.json();
}

export interface ApiMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface StreamCallbacks {
  onStatus?: (text: string) => void;
  onToken: (text: string) => void;
  onStats?: (stats: { tokens: number; tok_per_sec: number }) => void;
  onDone: (stats: { tokens: number; tok_per_sec: number }) => void;
  onError: (msg: string) => void;
}

export async function streamChat(
  messages: ApiMessage[],
  options: { maxTokens?: number; temperature?: number; topP?: number; signal?: AbortSignal },
  cb: StreamCallbacks,
): Promise<void> {
  const res = await fetch(`${BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      messages,
      max_tokens: options.maxTokens ?? 4096,
      temperature: options.temperature ?? 0.0,
      top_p: options.topP ?? 0.9,
    }),
    signal: options.signal,
  });

  if (!res.ok || !res.body) {
    cb.onError(`Server error (${res.status})`);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      let event = "message";
      let data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (!data) continue;
      try {
        const parsed = JSON.parse(data);
        if (event === "status" && parsed.state === "reading") {
          cb.onStatus?.(`Reading ${parsed.tokens} tokens...`);
        } else if (event === "token" && typeof parsed.text === "string") {
          cb.onToken(parsed.text);
        } else if (event === "stats") {
          cb.onStats?.({
            tokens: Number(parsed.tokens ?? 0),
            tok_per_sec: Number(parsed.tok_per_sec ?? 0),
          });
        } else if (event === "done") {
          cb.onDone({
            tokens: Number(parsed.tokens ?? 0),
            tok_per_sec: Number(parsed.tok_per_sec ?? 0),
          });
        } else if (event === "error") {
          cb.onError(parsed.error ?? "Generation error");
        }
      } catch {
        // ignore malformed frame
      }
    }
  }
}

export interface RagIndexStats {
  path: string;
  index_path: string;
  elapsed_ms: number;
  updated: number;
  unchanged: number;
  removed: number;
  skipped_err: number;
  compressed_pdf: number;
  total_files: number;
  total_chunks: number;
}

export interface RagHit {
  rank: number;
  citation: string;
  path: string;
  start_line: number;
  end_line: number;
  symbol: string;
  score: number;
  bm25: number;
  trigram: number;
  snippet: string;
}

export interface RagQueryResult {
  query: string;
  path: string;
  load_ms: number;
  search_ms: number;
  total_chunks: number;
  hits: RagHit[];
}

export async function indexRagPath(path = "."): Promise<RagIndexStats> {
  const res = await fetch(`${BASE}/api/rag/index`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!res.ok) throw new Error(`RAG index failed (${res.status})`);
  return res.json();
}

export async function queryRag(
  query: string,
  path = ".",
  topK = 6,
): Promise<RagQueryResult> {
  const res = await fetch(`${BASE}/api/rag/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, path, top_k: topK }),
  });
  if (!res.ok) throw new Error(`RAG query failed (${res.status})`);
  return res.json();
}

export interface ExtractedFile {
  filename: string;
  text: string;
  chars: number;
  truncated: boolean;
  warning: string;
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export async function extractFileText(file: File): Promise<ExtractedFile> {
  const buf = new Uint8Array(await file.arrayBuffer());
  const res = await fetch(`${BASE}/api/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: file.name,
      base64: bytesToBase64(buf),
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(typeof data.error === "string" ? data.error : `Failed to read ${file.name}`);
  }
  return data as ExtractedFile;
}
