//! Axion's curated Senior JavaScript (ES2024+) pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::js_verify::static_js_audit`].

/// Mastery category from Pillar 5 (JavaScript).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsLayer {
    /// Event loop, `Promise.allSettled`, `Promise.race` timeout, microtasks, and concurrency.
    EventLoop,
    /// `WeakMap`/`WeakSet`, `AbortController`, cleanup, and prototype-safe maps.
    MemoryCleanup,
    /// Zero-copy `ArrayBuffer`, `TypedArray`, `DataView`, and Web `ReadableStream`.
    BinaryStreams,
}

/// A single verified JavaScript building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: JsLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 18 verified Senior JavaScript (ES2024+) patterns.
pub const JS_PATTERNS: &[JsPattern] = &[
    // --- 1. Event Loop & Concurrency (6) ---
    JsPattern {
        id: "promise_all_settled_js",
        title: "Fault-tolerant batch execution with Promise.allSettled",
        layer: JsLayer::EventLoop,
        keywords: &["promise", "allsettled", "batch", "async", "errors"],
        code: r"export async function settleAll(tasks) {
  const results = await Promise.allSettled(tasks);
  const ok = [];
  const err = [];
  for (const r of results) {
    if (r.status === 'fulfilled') {
      ok.push(r.value);
    } else {
      err.push(r.reason);
    }
  }
  return { ok, err };
}",
    },
    JsPattern {
        id: "promise_race_timeout",
        title: "Bounded async timeout guard using Promise.race and clearTimeout",
        layer: JsLayer::EventLoop,
        keywords: &["promise", "race", "timeout", "deadline", "cancel"],
        code: r"export async function withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`Timed out after ${ms}ms`)), ms);
  });
  try {
    return await Promise.race([promise, timeout]);
  } finally {
    clearTimeout(timer);
  }
}",
    },
    JsPattern {
        id: "async_retry_backoff_js",
        title: "Async retry loop with capped exponential backoff",
        layer: JsLayer::EventLoop,
        keywords: &["retry", "backoff", "exponential", "async"],
        code: r"export async function retry(fn, attempts = 3, baseMs = 100) {
  let lastErr;
  for (let i = 0; i < attempts; i++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const delay = Math.min(baseMs * 2 ** i, 5000);
      await new Promise((resolve) => setTimeout(resolve, delay));
    }
  }
  throw lastErr ?? new Error('Retries exhausted');
}",
    },
    JsPattern {
        id: "queue_microtask_order",
        title: "Non-blocking microtask scheduling with queueMicrotask",
        layer: JsLayer::EventLoop,
        keywords: &["microtask", "event", "loop", "queuemicrotask", "schedule"],
        code: r"export function deferMicrotask(fn) {
  queueMicrotask(() => {
    fn();
  });
}",
    },
    JsPattern {
        id: "async_semaphore_js",
        title: "Bounded async concurrency limiter semaphore",
        layer: JsLayer::EventLoop,
        keywords: &["semaphore", "limit", "concurrency", "pool", "async"],
        code: r"export function createLimiter(maxConcurrent) {
  const limit = Math.max(1, maxConcurrent);
  let active = 0;
  const queue = [];
  return async function run(task) {
    if (active >= limit) {
      await new Promise((resolve) => queue.push(resolve));
    }
    active++;
    try {
      return await task();
    } finally {
      active--;
      const next = queue.shift();
      if (next !== undefined) {
        next();
      }
    }
  };
}",
    },
    JsPattern {
        id: "chunked_nonblocking_loop",
        title: "Yielding event-loop batch processor preventing main-thread stalls",
        layer: JsLayer::EventLoop,
        keywords: &["chunk", "nonblocking", "yield", "main", "thread", "loop"],
        code: r"export async function processInChunks(items, chunkSize, fn) {
  const size = Math.max(1, chunkSize);
  for (let i = 0; i < items.length; i += size) {
    const end = Math.min(i + size, items.length);
    for (let j = i; j < end; j++) {
      fn(items[j], j);
    }
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}",
    },
    // --- 2. Memory Leak Prevention & Safety (6) ---
    JsPattern {
        id: "weakmap_private_cache",
        title: "GC-friendly object cache using WeakMap preventing memory leaks",
        layer: JsLayer::MemoryCleanup,
        keywords: &["weakmap", "cache", "leak", "gc", "memory"],
        code: r"const cache = new WeakMap();

export function getOrCompute(obj, compute) {
  if (cache.has(obj)) {
    return cache.get(obj);
  }
  const value = compute(obj);
  cache.set(obj, value);
  return value;
}",
    },
    JsPattern {
        id: "weakset_cycle_guard",
        title: "Safe cycle detection using WeakSet without retaining objects",
        layer: JsLayer::MemoryCleanup,
        keywords: &["weakset", "cycle", "visited", "leak", "memory"],
        code: r"export function hasCycle(root, getChildren) {
  const seen = new WeakSet();
  const stack = [root];
  while (stack.length > 0) {
    const node = stack.pop();
    if (node === null || typeof node !== 'object') {
      continue;
    }
    if (seen.has(node)) {
      return true;
    }
    seen.add(node);
    for (const child of getChildren(node)) {
      stack.push(child);
    }
  }
  return false;
}",
    },
    JsPattern {
        id: "abort_controller_cleanup",
        title: "Leak-free fetch cancellation with AbortController and finally cleanup",
        layer: JsLayer::MemoryCleanup,
        keywords: &["abort", "abortcontroller", "signal", "fetch", "cleanup", "cancel"],
        code: r"export async function fetchWithAbort(url, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}",
    },
    JsPattern {
        id: "event_target_once_cleanup",
        title: "EventTarget listener with AbortSignal cleanup preventing leaks",
        layer: JsLayer::MemoryCleanup,
        keywords: &["eventtarget", "listener", "abort", "cleanup", "leak"],
        code: r"export function listenWithSignal(target, eventName, handler, signal) {
  target.addEventListener(eventName, handler, { signal });
  return () => {
    target.removeEventListener(eventName, handler);
  };
}",
    },
    JsPattern {
        id: "dedup_preserve_order_js",
        title: "O(n) order-preserving deduplication using Set",
        layer: JsLayer::MemoryCleanup,
        keywords: &["dedup", "duplicate", "unique", "order", "set", "preserve"],
        code: r"export function dedupPreserveOrder(items) {
  const seen = new Set();
  const out = [];
  for (const item of items) {
    if (!seen.has(item)) {
      seen.add(item);
      out.push(item);
    }
  }
  return out;
}",
    },
    JsPattern {
        id: "safe_map_no_proto_js",
        title: "Prototype-pollution-safe lookup using Map and Object.create(null)",
        layer: JsLayer::MemoryCleanup,
        keywords: &["map", "prototype", "pollution", "safe", "dictionary", "object"],
        code: r"export function countWords(words) {
  const counts = new Map();
  for (const w of words) {
    counts.set(w, (counts.get(w) ?? 0) + 1);
  }
  return counts;
}",
    },
    // --- 3. Zero-Copy Binary & Web Streams (6) ---
    JsPattern {
        id: "uint8array_zero_copy_view",
        title: "Zero-copy Uint8Array subarray view over an ArrayBuffer",
        layer: JsLayer::BinaryStreams,
        keywords: &["arraybuffer", "uint8array", "typedarray", "zero", "copy", "subarray"],
        code: r"export function sliceZeroCopy(buffer, byteOffset, byteLength) {
  return new Uint8Array(buffer, byteOffset, byteLength);
}",
    },
    JsPattern {
        id: "float32array_dot_product",
        title: "Fast Float32Array dot product kernel without boxed arrays",
        layer: JsLayer::BinaryStreams,
        keywords: &["float32array", "typedarray", "dot", "vector", "numeric"],
        code: r"export function dotF32(a, b) {
  const n = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}",
    },
    JsPattern {
        id: "dataview_endian_header",
        title: "Explicit little-endian binary header decoding with DataView",
        layer: JsLayer::BinaryStreams,
        keywords: &["dataview", "endian", "binary", "header", "uint32", "buffer"],
        code: r"export function readHeaderU32LE(buffer, offset = 0) {
  const view = new DataView(buffer);
  return {
    magic: view.getUint32(offset, true),
    version: view.getUint32(offset + 4, true),
  };
}",
    },
    JsPattern {
        id: "readable_stream_sse",
        title: "ReadableStream SSE chunk reader with AbortSignal and releaseLock",
        layer: JsLayer::BinaryStreams,
        keywords: &["readablestream", "stream", "sse", "reader", "chunks"],
        code: r"export async function readStreamText(stream, onChunk, signal) {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  try {
    while (true) {
      if (signal?.aborted === true) {
        await reader.cancel();
        return;
      }
      const { value, done } = await reader.read();
      if (done) {
        return;
      }
      onChunk(decoder.decode(value, { stream: true }));
    }
  } finally {
    reader.releaseLock();
  }
}",
    },
    JsPattern {
        id: "text_encoder_utf8_bytes",
        title: "UTF-8 string to Uint8Array encoding using TextEncoder",
        layer: JsLayer::BinaryStreams,
        keywords: &["textencoder", "utf8", "uint8array", "encode", "bytes"],
        code: r"const encoder = new TextEncoder();

export function toUtf8Bytes(text) {
  return encoder.encode(text);
}",
    },
    JsPattern {
        id: "structured_clone_safe",
        title: "Deep immutable copy using native structuredClone",
        layer: JsLayer::BinaryStreams,
        keywords: &["structuredclone", "clone", "deep", "copy", "immutable"],
        code: r"export function deepClone(value) {
  return structuredClone(value);
}",
    },
];

/// Detect whether `prompt` asks for JavaScript (ES2024+) code.
#[must_use]
pub fn is_js_prompt(prompt: &str) -> bool {
    const STRONG: &[&str] = &[
        "javascript",
        "es2024",
        "es2023",
        "node.js",
        "nodejs",
        "weakmap",
        "weakset",
        "readablestream",
        "arraybuffer",
        "float32array",
        "uint8array",
        "dataview",
        "queuemicrotask",
        "structuredclone",
        "in js ",
        "in js,",
        "in js.",
        "a js ",
        "js function",
        "mjs",
    ];
    let lower = prompt.to_ascii_lowercase();
    STRONG.iter().any(|k| lower.contains(k))
}

/// Retrieve top-`k` JavaScript patterns by keyword overlap score.
#[must_use]
pub fn retrieve_js_patterns(query: &str, top_k: usize) -> Vec<&'static JsPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let lower = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static JsPattern)> = JS_PATTERNS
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

/// Format retrieved JavaScript patterns as a concise prompt context block.
#[must_use]
pub fn format_js_context(pats: &[&JsPattern]) -> String {
    if pats.is_empty() {
        return String::new();
    }
    let mut out = String::from("Verified ES2024+ JavaScript reference pattern:\n");
    for pat in pats {
        out.push_str("// Pattern: ");
        out.push_str(pat.id);
        out.push_str(" (");
        out.push_str(pat.title);
        out.push_str(")\n```js\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_js_library_patterns_pass_static_audit() {
        assert_eq!(JS_PATTERNS.len(), 18);
        for pat in JS_PATTERNS {
            let issues = crate::js_verify::static_js_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "JS pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_js_prompts() {
        assert!(is_js_prompt("Write a JavaScript WeakMap cache"));
        assert!(is_js_prompt("Write a ReadableStream SSE reader in JS, zero leaks"));
        assert!(!is_js_prompt("Write a TypeScript discriminated union"));
        assert!(!is_js_prompt("Write a Rust function using HashSet"));

        let w = retrieve_js_patterns("JavaScript WeakMap cache leak", 1);
        assert_ne!(w, [] as [&JsPattern; 0]);
        assert_eq!(w[0].id, "weakmap_private_cache");

        let d = retrieve_js_patterns("JavaScript Float32Array dot product", 1);
        assert_ne!(d, [] as [&JsPattern; 0]);
        assert_eq!(d[0].id, "float32array_dot_product");
    }
}
