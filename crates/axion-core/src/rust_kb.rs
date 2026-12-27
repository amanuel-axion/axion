//! Axion's own curated Senior Rust library and sub-millisecond pattern retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is a
//! battle-tested, idiomatic Rust building block that small models can compose
//! instead of guessing syntax from large pretrained weights.

/// Mastery layer from Pillar 5 (Rust).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RustLayer {
    /// Ownership, borrowing, zero-copy slices, `Option`/`Result`.
    Memory,
    /// Idiomatic checked arithmetic, iterators, `match`, inclusive ranges `..=`.
    Idiomatic,
    /// Atomics, `Arc`/`Mutex`, preallocation, cache-line awareness.
    ConcurrencyPerf,
    /// Custom error types, safe parsing, input guards, unit tests.
    Production,
    /// Classic core algorithms implemented cleanly without `.unwrap()`.
    Algorithm,
}

/// A single verified Rust building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RustPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: RustLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of panic-free, idiomatic Rust patterns.
pub const RUST_PATTERNS: &[RustPattern] = &[
    RustPattern {
        id: "checked_div",
        title: "Safe integer division without panic",
        layer: RustLayer::Idiomatic,
        keywords: &["div", "divide", "safe_div", "checked_div", "zero", "division", "option"],
        code: r"pub fn safe_div(a: i64, b: i64) -> Option<i64> {
    a.checked_div(b)
}",
    },
    RustPattern {
        id: "custom_error",
        title: "Production custom error enum (Display + Error)",
        layer: RustLayer::Production,
        keywords: &["error", "result", "enum", "display", "propagate", "parse"],
        code: r#"use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppError {
    InvalidInput(String),
    NotFound,
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NotFound => write!(f, "not found"),
        }
    }
}

impl std::error::Error for AppError {}"#,
    },
    RustPattern {
        id: "parse_hex_byte",
        title: "Hex byte parsing with inclusive range `..=` (no deprecated `...`)",
        layer: RustLayer::Production,
        keywords: &["hex", "byte", "parse", "parse_hex_byte", "u8", "ascii", "range"],
        code: r"pub fn parse_hex_byte(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.len() != 2 {
        return None;
    }
    let hi = hex_nibble(*bytes.first()?)?;
    let lo = hex_nibble(*bytes.get(1)?)?;
    Some((hi << 4) | lo)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}",
    },
    RustPattern {
        id: "is_prime",
        title: "Deterministic 6k±1 primality check",
        layer: RustLayer::Algorithm,
        keywords: &["prime", "is_prime", "number", "divisor", "math"],
        code: r"pub const fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut i = 5u64;
    while let Some(sq) = i.checked_mul(i) {
        if sq > n {
            break;
        }
        if n.is_multiple_of(i) || n.is_multiple_of(i + 2) {
            return false;
        }
        i += 6;
    }
    true
}",
    },
    RustPattern {
        id: "gcd",
        title: "Euclidean GCD without recursion or overflow",
        layer: RustLayer::Algorithm,
        keywords: &["gcd", "divisor", "lcm", "euclid", "math"],
        code: r"pub const fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}",
    },
    RustPattern {
        id: "binary_search",
        title: "Overflow-safe binary search on sorted slice",
        layer: RustLayer::Algorithm,
        keywords: &["binary_search", "search", "sorted", "slice", "index"],
        code: r"pub fn binary_search(sorted: &[i32], target: i32) -> Option<usize> {
    let mut lo = 0usize;
    let mut hi = sorted.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let val = *sorted.get(mid)?;
        match val.cmp(&target) {
            std::cmp::Ordering::Equal => return Some(mid),
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
        }
    }
    None
}",
    },
    RustPattern {
        id: "balanced_parens",
        title: "Stack-based balanced bracket checker",
        layer: RustLayer::Algorithm,
        keywords: &["balanced", "parens", "parentheses", "brackets", "stack", "valid"],
        code: r"pub fn balanced_parens(s: &str) -> bool {
    let mut stack = Vec::new();
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => stack.push(ch),
            ')' => if stack.pop() != Some('(') { return false; },
            ']' => if stack.pop() != Some('[') { return false; },
            '}' => if stack.pop() != Some('{') { return false; },
            _ => {}
        }
    }
    stack.is_empty()
}",
    },
    RustPattern {
        id: "reverse_words",
        title: "Zero-panic whitespace-normalized word reversal",
        layer: RustLayer::Idiomatic,
        keywords: &["reverse", "words", "reverse_words", "string", "split_whitespace"],
        code: r#"pub fn reverse_words(s: &str) -> String {
    s.split_whitespace().rev().collect::<Vec<_>>().join(" ")
}"#,
    },
    RustPattern {
        id: "run_length_encode",
        title: "Panic-free run-length encoding for strings",
        layer: RustLayer::Algorithm,
        keywords: &["rle", "run_length", "run_length_encode", "encode", "compress", "string"],
        code: r"pub fn run_length_encode(s: &str) -> Vec<(char, usize)> {
    let mut out: Vec<(char, usize)> = Vec::new();
    for ch in s.chars() {
        if let Some((last, count)) = out.last_mut() {
            if *last == ch {
                *count += 1;
                continue;
            }
        }
        out.push((ch, 1));
    }
    out
}",
    },
    RustPattern {
        id: "zero_copy_slice",
        title: "Zero-copy slice reading without indexing panics",
        layer: RustLayer::Memory,
        keywords: &["zero_copy", "borrow", "slice", "bytes", "reader", "cursor", "parse"],
        code: r"pub fn split_header(buf: &[u8], header_len: usize) -> Option<(&[u8], &[u8])> {
    if buf.len() < header_len {
        return None;
    }
    Some(buf.split_at(header_len))
}",
    },
    RustPattern {
        id: "atomic_counter",
        title: "Lock-free atomic counter with cache-line alignment",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["atomic", "lock_free", "counter", "thread", "concurrent", "cache"],
        code: r"use std::sync::atomic::{AtomicU64, Ordering};

#[repr(align(64))]
pub struct PaddedCounter {
    inner: AtomicU64,
}

impl PaddedCounter {
    pub const fn new(val: u64) -> Self {
        Self { inner: AtomicU64::new(val) }
    }

    pub fn inc(&self) -> u64 {
        self.inner.fetch_add(1, Ordering::Relaxed)
    }

    pub fn load(&self) -> u64 {
        self.inner.load(Ordering::Relaxed)
    }
}",
    },
    RustPattern {
        id: "ring_buffer",
        title: "Fixed-capacity ring buffer with no heap churn",
        layer: RustLayer::Memory,
        keywords: &["ring", "buffer", "queue", "circular", "fifo", "bounded"],
        code: r"pub struct RingBuffer<T> {
    buf: Vec<Option<T>>,
    head: usize,
    len: usize,
}

impl<T> RingBuffer<T> {
    pub fn new(capacity: usize) -> Self {
        let mut buf = Vec::with_capacity(capacity);
        buf.resize_with(capacity, || None);
        Self { buf, head: 0, len: 0 }
    }

    pub fn push(&mut self, item: T) -> bool {
        let cap = self.buf.len();
        if cap == 0 || self.len == cap {
            return false;
        }
        let idx = (self.head + self.len) % cap;
        if let Some(slot) = self.buf.get_mut(idx) {
            *slot = Some(item);
            self.len += 1;
            return true;
        }
        false
    }

    pub fn pop(&mut self) -> Option<T> {
        let cap = self.buf.len();
        if cap == 0 || self.len == 0 {
            return None;
        }
        let item = self.buf.get_mut(self.head)?.take();
        self.head = (self.head + 1) % cap;
        self.len -= 1;
        item
    }
}",
    },
];

/// Retrieve the top `top_k` most relevant verified Rust patterns for `query`.
#[must_use]
pub fn retrieve_rust_patterns(query: &str, top_k: usize) -> Vec<&'static RustPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let lower = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static RustPattern)> = RUST_PATTERNS
        .iter()
        .filter_map(|pat| {
            let mut score = 0usize;
            if lower.contains(pat.id) {
                score += 6;
            }
            for &kw in pat.keywords {
                if lower.contains(kw) {
                    score += 2;
                }
            }
            if score > 0 {
                Some((score, pat))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().take(top_k).map(|(_, p)| p).collect()
}

/// Format retrieved patterns as a compact reference block for prompt injection.
#[must_use]
pub fn format_rust_context(patterns: &[&RustPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("AXION VERIFIED RUST LIBRARY REFERENCE (zero unwrap/expect, idiomatic Rust):\n");
    for pat in patterns {
        out.push_str("// ");
        out.push_str(pat.title);
        out.push_str("\n```rust\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrieves_relevant_patterns_fast() {
        let hex = retrieve_rust_patterns("Write parse_hex_byte in Rust", 2);
        assert!(hex.first().is_some_and(|p| p.id == "parse_hex_byte"));

        let div = retrieve_rust_patterns("Implement safe_div without panic", 1);
        assert!(div.first().is_some_and(|p| p.id == "checked_div"));

        let rle = retrieve_rust_patterns("run_length_encode a string in Rust", 1);
        assert!(rle.first().is_some_and(|p| p.id == "run_length_encode"));

        let ctx = format_rust_context(&div);
        assert!(ctx.contains("checked_div"));
    }

    #[test]
    fn all_library_patterns_pass_static_audit() {
        for pat in RUST_PATTERNS {
            let issues = crate::rust_verify::static_rust_audit(pat.code);
            assert!(
                issues.is_empty(),
                "pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }
}
