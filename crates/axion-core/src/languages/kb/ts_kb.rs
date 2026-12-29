//! Axion's curated Senior TypeScript pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::ts_verify::static_ts_audit`].

/// Mastery category from Pillar 5 (TypeScript).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TsLayer {
    /// Discriminated unions, exhaustive `never`, `Result<T, E>`, and branded types.
    TypesUnions,
    /// `unknown` + runtime type guards, JSON parsing, and checked indexing.
    ValidationGuards,
    /// `AbortController`, async generators, concurrency limiters, and retries.
    AsyncStreams,
    /// Order-preserving dedup, exact optional properties, safe URLs, and utilities.
    SafetyUtils,
}

/// A single verified TypeScript building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TsPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: TsLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 20 verified Senior TypeScript patterns.
pub const TS_PATTERNS: &[TsPattern] = &[
    // --- 1. Discriminated Unions, Result & Branded Types (5) ---
    TsPattern {
        id: "discriminated_union_never",
        title: "Discriminated union state machine with exhaustive never check",
        layer: TsLayer::TypesUnions,
        keywords: &["union", "discriminated", "never", "exhaustive", "state", "machine"],
        code: r"export type LoadState<T> =
  | { readonly status: 'loading' }
  | { readonly status: 'ok'; readonly data: T }
  | { readonly status: 'err'; readonly error: Error };

function assertNever(value: never): never {
  throw new Error(`Unhandled state: ${String(value)}`);
}

export function describeState<T>(state: LoadState<T>): string {
  switch (state.status) {
    case 'loading':
      return 'loading';
    case 'ok':
      return 'ok';
    case 'err':
      return state.error.message;
    default:
      return assertNever(state);
  }
}",
    },
    TsPattern {
        id: "result_type_ok_err",
        title: "Explicit Result<T, E> type avoiding untyped throws",
        layer: TsLayer::TypesUnions,
        keywords: &["result", "ok", "err", "error", "either", "explicit"],
        code: r"export type Result<T, E = Error> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly error: E };

export function divide(a: number, b: number): Result<number, string> {
  if (b === 0) {
    return { ok: false, error: 'division by zero' };
  }
  return { ok: true, value: a / b };
}",
    },
    TsPattern {
        id: "branded_opaque_ids",
        title: "Branded opaque types preventing UserId/SessionId mix-ups",
        layer: TsLayer::TypesUnions,
        keywords: &["brand", "branded", "opaque", "userid", "sessionid", "nominal"],
        code: r"type Brand<K, T> = K & { readonly __brand: T };
export type UserId = Brand<string, 'UserId'>;
export type SessionId = Brand<string, 'SessionId'>;

export function makeUserId(raw: string): UserId {
  if (raw.trim().length === 0) {
    throw new Error('UserId cannot be empty');
  }
  return raw as UserId;
}

export function formatUser(id: UserId): string {
  return `user:${id}`;
}",
    },
    TsPattern {
        id: "readonly_deep_config",
        title: "Immutable readonly configuration type with explicit literal defaults",
        layer: TsLayer::TypesUnions,
        keywords: &["readonly", "immutable", "config", "const"],
        code: r"export interface EngineConfig {
  readonly threads: number;
  readonly host: string;
  readonly port: number;
}

export const DEFAULT_CONFIG: EngineConfig = {
  threads: 6,
  host: '127.0.0.1',
  port: 8080,
};",
    },
    TsPattern {
        id: "satisfies_const_map",
        title: "Type-checked lookup table using satisfies and as const",
        layer: TsLayer::TypesUnions,
        keywords: &["satisfies", "const", "map", "lookup", "literal"],
        code: r"export const HTTP_STATUS = {
  OK: 200,
  BAD_REQUEST: 400,
  NOT_FOUND: 404,
} as const satisfies Record<string, number>;

export type HttpStatusCode = (typeof HTTP_STATUS)[keyof typeof HTTP_STATUS];",
    },
    // --- 2. Validation, unknown & Type Guards (5) ---
    TsPattern {
        id: "unknown_type_guard_record",
        title: "Runtime type guard narrowing unknown to Record<string, unknown>",
        layer: TsLayer::ValidationGuards,
        keywords: &["unknown", "guard", "record", "narrow", "runtime"],
        code: r"export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}",
    },
    TsPattern {
        id: "validate_user_json",
        title: "Strict runtime JSON schema validation without any",
        layer: TsLayer::ValidationGuards,
        keywords: &["validate", "schema", "json", "guard", "user", "parse"],
        code: r"export interface UserPayload {
  readonly id: number;
  readonly email: string;
}

export function isUserPayload(value: unknown): value is UserPayload {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const obj = value as Record<string, unknown>;
  return typeof obj['id'] === 'number' && typeof obj['email'] === 'string';
}",
    },
    TsPattern {
        id: "safe_array_at_checked",
        title: "Safe array indexing compatible with noUncheckedIndexedAccess",
        layer: TsLayer::ValidationGuards,
        keywords: &["array", "index", "undefined", "safe", "first", "bounds"],
        code: r"export function firstUpper(items: readonly string[]): string | undefined {
  const first = items[0];
  return first === undefined ? undefined : first.toUpperCase();
}",
    },
    TsPattern {
        id: "exhaustive_switch_role",
        title: "Exhaustive literal union switch with compile-time never check",
        layer: TsLayer::ValidationGuards,
        keywords: &["switch", "exhaustive", "role", "union", "permission"],
        code: r"export type Role = 'admin' | 'editor' | 'viewer';

function unreachable(x: never): never {
  throw new Error(`Unexpected role: ${String(x)}`);
}

export function canWrite(role: Role): boolean {
  switch (role) {
    case 'admin':
    case 'editor':
      return true;
    case 'viewer':
      return false;
    default:
      return unreachable(role);
  }
}",
    },
    TsPattern {
        id: "parse_json_safe_result",
        title: "Safe JSON.parse returning unknown wrapped in discriminated result",
        layer: TsLayer::ValidationGuards,
        keywords: &["json", "parse", "safe", "try", "catch", "unknown"],
        code: r"export type ParseResult =
  | { readonly ok: true; readonly data: unknown }
  | { readonly ok: false; readonly message: string };

export function parseJsonSafe(raw: string): ParseResult {
  try {
    return { ok: true, data: JSON.parse(raw) as unknown };
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : 'invalid JSON';
    return { ok: false, message };
  }
}",
    },
    // --- 3. AbortController, Async Streams & Concurrency (5) ---
    TsPattern {
        id: "abort_controller_timeout",
        title: "Cancellable fetch helper using AbortController and cleanup finally",
        layer: TsLayer::AsyncStreams,
        keywords: &["abort", "abortcontroller", "signal", "fetch", "timeout", "cancel"],
        code: r"export async function fetchWithTimeout(
  url: string,
  timeoutMs: number,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}",
    },
    TsPattern {
        id: "async_generator_stream",
        title: "O(1) memory async generator yielding values lazily",
        layer: TsLayer::AsyncStreams,
        keywords: &["async", "generator", "stream", "yield", "iterator", "memory"],
        code: r"export async function* streamRange(
  limit: number,
  signal: AbortSignal,
): AsyncGenerator<number, void, unknown> {
  for (let i = 0; i < limit; i++) {
    if (signal.aborted) {
      return;
    }
    yield i;
  }
}",
    },
    TsPattern {
        id: "promise_all_settled_summary",
        title: "Fault-tolerant batch promise execution with Promise.allSettled",
        layer: TsLayer::AsyncStreams,
        keywords: &["promise", "allsettled", "batch", "async", "errors"],
        code: r"export interface BatchOutcome<T> {
  readonly values: readonly T[];
  readonly errors: readonly unknown[];
}

export async function runBatch<T>(tasks: readonly Promise<T>[]): Promise<BatchOutcome<T>> {
  const settled = await Promise.allSettled(tasks);
  const values: T[] = [];
  const errors: unknown[] = [];
  for (const item of settled) {
    if (item.status === 'fulfilled') {
      values.push(item.value);
    } else {
      errors.push(item.reason as unknown);
    }
  }
  return { values, errors };
}",
    },
    TsPattern {
        id: "retry_exponential_backoff",
        title: "Typed async retry loop with capped exponential backoff",
        layer: TsLayer::AsyncStreams,
        keywords: &["retry", "backoff", "exponential", "async", "resilient"],
        code: r"export async function retryAsync<T>(
  fn: () => Promise<T>,
  maxAttempts: number,
  baseDelayMs: number,
): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastError = err;
      const delay = Math.min(baseDelayMs * 2 ** attempt, 5000);
      await new Promise<void>((resolve) => setTimeout(resolve, delay));
    }
  }
  throw lastError instanceof Error ? lastError : new Error('Retry attempts exhausted');
}",
    },
    TsPattern {
        id: "semaphore_async_limiter",
        title: "Bounded async concurrency semaphore in pure TypeScript",
        layer: TsLayer::AsyncStreams,
        keywords: &["semaphore", "concurrency", "limit", "pool", "async"],
        code: r"export class AsyncSemaphore {
  private active = 0;
  private readonly queue: Array<() => void> = [];
  private readonly limit: number;

  constructor(limit: number) {
    this.limit = Math.max(1, limit);
  }

  async run<T>(task: () => Promise<T>): Promise<T> {
    if (this.active >= this.limit) {
      await new Promise<void>((resolve) => this.queue.push(resolve));
    }
    this.active++;
    try {
      return await task();
    } finally {
      this.active--;
      const next = this.queue.shift();
      if (next !== undefined) {
        next();
      }
    }
  }
}",
    },
    // --- 4. Safety & Utility Patterns (5) ---
    TsPattern {
        id: "dedup_preserve_order_ts",
        title: "O(n) order-preserving deduplication using Set",
        layer: TsLayer::SafetyUtils,
        keywords: &["dedup", "duplicate", "unique", "order", "set", "preserve"],
        code: r"export function dedupPreserveOrder<T>(items: readonly T[]): T[] {
  const seen = new Set<T>();
  const out: T[] = [];
  for (const item of items) {
    if (!seen.has(item)) {
      seen.add(item);
      out.push(item);
    }
  }
  return out;
}",
    },
    TsPattern {
        id: "exact_optional_props_merge",
        title: "Safe option object handling under exactOptionalPropertyTypes",
        layer: TsLayer::SafetyUtils,
        keywords: &["optional", "exactoptionalpropertytypes", "options", "undefined", "merge"],
        code: r"export interface RequestOptions {
  readonly timeoutMs?: number | undefined;
  readonly retries?: number | undefined;
}

export function resolveOptions(opts: RequestOptions): { timeoutMs: number; retries: number } {
  return {
    timeoutMs: opts.timeoutMs ?? 5000,
    retries: opts.retries ?? 3,
  };
}",
    },
    TsPattern {
        id: "safe_record_lookup",
        title: "Prototype-safe dictionary lookup using Map instead of plain object",
        layer: TsLayer::SafetyUtils,
        keywords: &["map", "dictionary", "lookup", "prototype", "safe"],
        code: r"export function getCount(counts: ReadonlyMap<string, number>, key: string): number {
  return counts.get(key) ?? 0;
}",
    },
    TsPattern {
        id: "url_origin_guard",
        title: "Safe URL validation allowing only https origins",
        layer: TsLayer::SafetyUtils,
        keywords: &["url", "https", "ssrf", "origin", "validate", "security"],
        code: r"export function parseHttpsUrl(raw: string): URL | null {
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'https:' ? parsed : null;
  } catch {
    return null;
  }
}",
    },
    TsPattern {
        id: "typed_event_emitter",
        title: "Strongly typed minimal event bus with unsubscribe closure",
        layer: TsLayer::SafetyUtils,
        keywords: &["event", "emitter", "listener", "typed", "generic", "subscribe"],
        code: r"export type Listener<T> = (payload: T) => void;

export class Signal<T> {
  private readonly listeners = new Set<Listener<T>>();

  subscribe(fn: Listener<T>): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  emit(payload: T): void {
    for (const fn of this.listeners) {
      fn(payload);
    }
  }
}",
    },
];

/// Detect whether `prompt` asks for TypeScript code.
#[must_use]
pub fn is_ts_prompt(prompt: &str) -> bool {
    const STRONG: &[&str] = &[
        "typescript",
        "tsc ",
        "ts ",
        "tsx",
        "discriminated union",
        "branded type",
        "type guard",
        "abortcontroller",
        "nouncheckedindexedaccess",
        "exactoptionalpropertytypes",
        "in ts,",
        "in ts.",
        "a ts ",
    ];
    let lower = prompt.to_ascii_lowercase();
    STRONG.iter().any(|k| lower.contains(k))
}

/// Retrieve top-`k` TypeScript patterns by keyword overlap score.
#[must_use]
pub fn retrieve_ts_patterns(query: &str, top_k: usize) -> Vec<&'static TsPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let lower = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static TsPattern)> = TS_PATTERNS
        .iter()
        .map(|pat| {
            let mut score = 0usize;
            for kw in pat.keywords {
                if lower.contains(kw) {
                    score += 2;
                }
            }
            if lower.contains(&pat.id.replace('_', " ")) {
                score += 4;
            }
            (score, pat)
        })
        .filter(|(s, _)| *s > 0)
        .collect();
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().take(top_k).map(|(_, p)| p).collect()
}

/// Format retrieved TypeScript patterns as a concise prompt context block.
#[must_use]
pub fn format_ts_context(pats: &[&TsPattern]) -> String {
    if pats.is_empty() {
        return String::new();
    }
    let mut out = String::from("Verified strict TypeScript reference pattern:\n");
    for pat in pats {
        out.push_str("// Pattern: ");
        out.push_str(pat.id);
        out.push_str(" (");
        out.push_str(pat.title);
        out.push_str(")\n```ts\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ts_library_patterns_pass_static_audit() {
        assert_eq!(TS_PATTERNS.len(), 20);
        for pat in TS_PATTERNS {
            let issues = crate::ts_verify::static_ts_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "TypeScript pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_ts_prompts() {
        assert!(is_ts_prompt("Write a TypeScript discriminated union state machine"));
        assert!(is_ts_prompt("Create branded types in TS for UserId"));
        assert!(!is_ts_prompt("Write a Rust function using HashSet"));

        let u = retrieve_ts_patterns("TypeScript discriminated union never exhaustive state", 1);
        assert_ne!(u, [] as [&TsPattern; 0]);
        assert_eq!(u[0].id, "discriminated_union_never");

        let d = retrieve_ts_patterns("TypeScript dedup preserve order", 1);
        assert_ne!(d, [] as [&TsPattern; 0]);
        assert_eq!(d[0].id, "dedup_preserve_order_ts");
    }
}
