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
        keywords: &["div", "divide", "safe_div", "checked_div", "division"],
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
        keywords: &["binary_search", "binary search", "sorted slice"],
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
        keywords: &["zero_copy", "zero-copy", "split_header", "header bytes", "cursor"],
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
    RustPattern {
        id: "from_str_trait",
        title: "Idiomatic std::str::FromStr with typed error",
        layer: RustLayer::Idiomatic,
        keywords: &["fromstr", "from_str", "parse", "trait", "impl", "struct"],
        code: r#"use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Port(pub u16);

impl FromStr for Port {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let val: u16 = s.trim().parse().map_err(|_| "invalid port number")?;
        if val == 0 {
            return Err("port must be >= 1");
        }
        Ok(Self(val))
    }
}"#,
    },
    RustPattern {
        id: "hashmap_entry",
        title: "Frequency counting with HashMap::entry API",
        layer: RustLayer::Idiomatic,
        keywords: &["hashmap", "entry", "count", "frequency", "map", "word"],
        code: r"use std::collections::HashMap;

pub fn word_counts(text: &str) -> HashMap<&str, usize> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for word in text.split_whitespace() {
        *counts.entry(word).or_insert(0) += 1;
    }
    counts
}",
    },
    RustPattern {
        id: "arc_mutex_shared",
        title: "Poison-safe Arc<Mutex<T>> across scoped threads",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["arc", "mutex", "thread", "spawn", "scope", "shared", "concurrent"],
        code: r"use std::sync::{Arc, Mutex};

pub fn parallel_push(items: &[i32]) -> Vec<i32> {
    let out = Arc::new(Mutex::new(Vec::with_capacity(items.len())));
    std::thread::scope(|s| {
        for &item in items {
            let out_ref = Arc::clone(&out);
            s.spawn(move || {
                if let Ok(mut guard) = out_ref.lock() {
                    guard.push(item * 2);
                }
            });
        }
    });
    out.lock().map_or_else(|e| e.into_inner().clone(), |g| g.clone())
}",
    },
    RustPattern {
        id: "bufread_lines",
        title: "Streaming line reader with BufReader (constant memory)",
        layer: RustLayer::Production,
        keywords: &["bufreader", "bufread", "read_line", "stdin", "stream lines", "file lines"],
        code: r"use std::io::{self, BufRead};

pub fn count_matching_lines<R: BufRead>(reader: R, needle: &str) -> io::Result<usize> {
    let mut count = 0usize;
    for line in reader.lines() {
        if line?.contains(needle) {
            count += 1;
        }
    }
    Ok(count)
}",
    },
    RustPattern {
        id: "iterator_pipeline",
        title: "Zero-panic iterator filter/map/sum pipeline",
        layer: RustLayer::Idiomatic,
        keywords: &["iterator", "filter", "map", "fold", "sum", "even", "positive"],
        code: r"pub fn sum_even_positives(nums: &[i64]) -> i64 {
    nums.iter()
        .copied()
        .filter(|&n| n > 0 && n % 2 == 0)
        .sum()
}",
    },
    RustPattern {
        id: "raii_guard",
        title: "RAII Drop scope guard for automatic resource cleanup",
        layer: RustLayer::Memory,
        keywords: &["raii", "drop", "cleanup", "guard", "temp", "resource", "defer"],
        code: r"use std::path::PathBuf;

pub struct TempFileGuard {
    pub path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}",
    },
    RustPattern {
        id: "lifetime_borrow",
        title: "Explicit lifetime returning borrowed slice without allocation",
        layer: RustLayer::Memory,
        keywords: &["lifetime", "borrow", "reference", "slice", "first_word", "zero_copy"],
        code: r"pub fn first_token<'a>(input: &'a str, sep: char) -> &'a str {
    let trimmed = input.trim();
    trimmed.split_once(sep).map_or(trimmed, |(head, _)| head)
}",
    },
    RustPattern {
        id: "mpsc_channel",
        title: "Lock-free producer/consumer pipeline with std::sync::mpsc",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["mpsc", "channel", "producer", "consumer", "worker", "thread", "pipeline"],
        code: r"use std::sync::mpsc;

pub fn parallel_sum(chunks: Vec<Vec<i64>>) -> i64 {
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|s| {
        for chunk in chunks {
            let sender = tx.clone();
            s.spawn(move || {
                let partial: i64 = chunk.into_iter().sum();
                let _ = sender.send(partial);
            });
        }
        drop(tx);
    });
    rx.iter().sum()
}",
    },
    RustPattern {
        id: "bit_flags",
        title: "Zero-cost bitmask flag operations (set, clear, toggle, test)",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["bit", "bitmask", "flags", "bitwise", "u32", "mask", "register"],
        code: r"#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Flags(u32);

impl Flags {
    pub const fn has(self, mask: u32) -> bool { (self.0 & mask) == mask }
    pub const fn set(self, mask: u32) -> Self { Self(self.0 | mask) }
    pub const fn clear(self, mask: u32) -> Self { Self(self.0 & !mask) }
    pub const fn toggle(self, mask: u32) -> Self { Self(self.0 ^ mask) }
}",
    },
    RustPattern {
        id: "custom_iterator",
        title: "Stateful struct implementing Iterator cleanly",
        layer: RustLayer::Idiomatic,
        keywords: &["iterator", "impl iterator", "next", "fib", "fibonacci", "sequence"],
        code: r"pub struct Fibonacci {
    curr: u64,
    next: u64,
}

impl Fibonacci {
    pub const fn new() -> Self {
        Self { curr: 0, next: 1 }
    }
}

impl Default for Fibonacci {
    fn default() -> Self {
        Self::new()
    }
}

impl Iterator for Fibonacci {
    type Item = u64;

    fn next(&mut self) -> Option<Self::Item> {
        let out = self.curr;
        let sum = self.curr.checked_add(self.next)?;
        self.curr = self.next;
        self.next = sum;
        Some(out)
    }
}",
    },
    RustPattern {
        id: "generic_trait_bound",
        title: "Generic helper using Ord + Copy trait bounds",
        layer: RustLayer::Idiomatic,
        keywords: &["generic", "trait bound", "slice_min_max", "clamp"],
        code: r"pub fn slice_min_max<T: Ord + Copy>(items: &[T]) -> Option<(T, T)> {
    let first = *items.first()?;
    let mut min_v = first;
    let mut max_v = first;
    for &item in items.iter().skip(1) {
        if item < min_v {
            min_v = item;
        }
        if item > max_v {
            max_v = item;
        }
    }
    Some((min_v, max_v))
}",
    },
    RustPattern {
        id: "zero_copy_kv",
        title: "Zero-copy key=value config line parser",
        layer: RustLayer::Production,
        keywords: &["config", "key", "value", "kv", "parse", "env", "ini"],
        code: r"pub fn parse_kv_pairs<'a>(input: &'a str) -> Vec<(&'a str, &'a str)> {
    input
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.trim(), v.trim()))
        .filter(|(k, _)| !k.is_empty())
        .collect()
}",
    },
    RustPattern {
        id: "float_sort_total_cmp",
        title: "Panic-free f64 sorting with f64::total_cmp (never partial_cmp().unwrap())",
        layer: RustLayer::Idiomatic,
        keywords: &["f64", "float", "median", "sort", "total_cmp", "partial_cmp", "nan"],
        code: r"pub fn sort_floats(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted
}",
    },
    RustPattern {
        id: "dedup_hashset",
        title: "Order-preserving deduplication using HashSet::insert (for &item in items)",
        layer: RustLayer::Algorithm,
        keywords: &["dedup", "duplicate", "duplicates", "unique", "hashset", "preserve order"],
        code: r"use std::collections::HashSet;

pub fn dedup_items(items: &[i32]) -> Vec<i32> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &item in items {
        if seen.insert(item) {
            out.push(item);
        }
    }
    out
}",
    },
    RustPattern {
        id: "result_combinators",
        title: "Result/Option chaining with map, and_then, and ok_or (zero unwrap)",
        layer: RustLayer::Idiomatic,
        keywords: &["combinator", "and_then", "ok_or", "map_err", "result chaining"],
        code: r#"pub fn parse_positive_even(s: &str) -> Result<u64, &'static str> {
    s.trim()
        .parse::<u64>()
        .map_err(|_| "not an integer")
        .and_then(|n| {
            if n > 0 && n.is_multiple_of(2) {
                Ok(n)
            } else {
                Err("must be positive and even")
            }
        })
}"#,
    },
    RustPattern {
        id: "cow_zero_alloc",
        title: "Cow<'a, str> returning borrowed input when no mutation is needed",
        layer: RustLayer::Memory,
        keywords: &["cow", "zero alloc", "borrowed", "to_owned", "normalize"],
        code: r#"use std::borrow::Cow;

pub fn strip_cr<'a>(input: &'a str) -> Cow<'a, str> {
    if input.contains('\r') {
        Cow::Owned(input.replace('\r', ""))
    } else {
        Cow::Borrowed(input)
    }
}"#,
    },
    RustPattern {
        id: "rwlock_cache",
        title: "Poison-safe read-heavy concurrent cache using RwLock<HashMap>",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["rwlock", "concurrent cache", "read lock", "write lock"],
        code: r"use std::collections::HashMap;
use std::sync::{Arc, RwLock};

#[derive(Clone, Default)]
pub struct SharedCache {
    inner: Arc<RwLock<HashMap<String, String>>>,
}

impl SharedCache {
    pub fn get(&self, key: &str) -> Option<String> {
        self.inner.read().ok()?.get(key).cloned()
    }

    pub fn insert(&self, key: String, val: String) -> bool {
        if let Ok(mut guard) = self.inner.write() {
            guard.insert(key, val);
            return true;
        }
        false
    }
}",
    },
    RustPattern {
        id: "endian_bytes",
        title: "Bounds-safe little-endian u32/u64 decoding with from_le_bytes",
        layer: RustLayer::Memory,
        keywords: &["endian", "little endian", "from_le_bytes", "to_le_bytes", "wire format"],
        code: r"pub fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}",
    },
    RustPattern {
        id: "bounded_deque",
        title: "Fixed-capacity sliding window queue with VecDeque",
        layer: RustLayer::Algorithm,
        keywords: &["vecdeque", "sliding window", "bounded queue", "deque"],
        code: r"use std::collections::VecDeque;

pub struct SlidingWindow<T> {
    cap: usize,
    items: VecDeque<T>,
}

impl<T> SlidingWindow<T> {
    pub fn new(cap: usize) -> Self {
        Self { cap, items: VecDeque::with_capacity(cap) }
    }

    pub fn push(&mut self, item: T) -> Option<T> {
        if self.cap == 0 {
            return None;
        }
        let evicted = if self.items.len() == self.cap {
            self.items.pop_front()
        } else {
            None
        };
        self.items.push_back(item);
        evicted
    }
}",
    },
    RustPattern {
        id: "trait_object_dyn",
        title: "Thread-safe dynamic dispatch plugin with Box<dyn Trait + Send + Sync>",
        layer: RustLayer::Idiomatic,
        keywords: &["dyn", "trait object", "plugin", "dynamic dispatch", "strategy"],
        code: r"pub trait Transform: Send + Sync {
    fn apply(&self, value: i64) -> i64;
}

pub fn run_pipeline(input: i64, stages: &[Box<dyn Transform>]) -> i64 {
    stages.iter().fold(input, |acc, stage| stage.apply(acc))
}",
    },
    RustPattern {
        id: "simd_avx2_dot",
        title: "AVX2+FMA dot product with runtime detection and scalar fallback",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["avx2", "simd", "fma", "dot product", "intrinsic", "vectorize"],
        code: r#"pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature check above guarantees AVX2 and FMA support.
            return unsafe { dot_f32_avx2(&a[..n], &b[..n]) };
        }
    }
    a.iter().zip(b.iter()).take(n).map(|(x, y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 readable f32s in both slices.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` holds exactly 8 writable f32s.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut sum: f32 = lanes.iter().sum();
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}"#,
    },
    RustPattern {
        id: "scoped_thread_map",
        title: "Zero-clone parallel chunk transform with std::thread::scope",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["parallel map", "chunks_mut", "thread scope", "scoped thread"],
        code: r"pub fn parallel_scale(data: &mut [i64], factor: i64, threads: usize) {
    if data.is_empty() || threads == 0 {
        return;
    }
    let chunk_size = data.len().div_ceil(threads);
    std::thread::scope(|s| {
        for chunk in data.chunks_mut(chunk_size) {
            s.spawn(move || {
                for v in chunk {
                    *v *= factor;
                }
            });
        }
    });
}",
    },
    RustPattern {
        id: "cli_arg_parse",
        title: "Zero-dependency CLI flag parser over &[String]",
        layer: RustLayer::Production,
        keywords: &["cli args", "argv", "flag parser", "env args", "no clap"],
        code: r"pub fn parse_flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            return iter.next().map(String::as_str);
        }
        if let Some(rest) = arg.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
            return Some(rest);
        }
    }
    None
}",
    },
    RustPattern {
        id: "atomic_spin_lock",
        title: "Minimal AtomicBool acquire/release spinlock helper",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["spinlock", "atomicbool", "acquire release", "spin loop"],
        code: r"use std::sync::atomic::{AtomicBool, Ordering};

pub struct SpinFlag(AtomicBool);

impl SpinFlag {
    pub const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    pub fn acquire(&self) {
        while self
            .0
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }

    pub fn release(&self) {
        self.0.store(false, Ordering::Release);
    }
}",
    },
    RustPattern {
        id: "lru_evict_simple",
        title: "Small panic-free Vec-backed LRU cache (no unsafe)",
        layer: RustLayer::Algorithm,
        keywords: &["lru", "lru cache", "evict", "least recently used"],
        code: r"pub struct SimpleLru<K: Eq, V> {
    cap: usize,
    entries: Vec<(K, V)>,
}

impl<K: Eq, V> SimpleLru<K, V> {
    pub const fn new(cap: usize) -> Self {
        Self { cap, entries: Vec::new() }
    }

    pub fn get(&mut self, key: &K) -> Option<&V> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos);
        self.entries.push(entry);
        self.entries.last().map(|(_, v)| v)
    }

    pub fn insert(&mut self, key: K, val: V) {
        if self.cap == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        } else if self.entries.len() == self.cap {
            self.entries.remove(0);
        }
        self.entries.push((key, val));
    }
}",
    },
    RustPattern {
        id: "graph_bfs",
        title: "BFS shortest path (hop count) on an adjacency list",
        layer: RustLayer::Algorithm,
        keywords: &["bfs", "breadth first", "shortest path", "graph", "adjacency"],
        code: r"use std::collections::VecDeque;

pub fn bfs_distance(adj: &[Vec<usize>], start: usize, goal: usize) -> Option<usize> {
    if start >= adj.len() || goal >= adj.len() {
        return None;
    }
    let mut dist: Vec<Option<usize>> = vec![None; adj.len()];
    let mut queue = VecDeque::new();
    if let Some(slot) = dist.get_mut(start) {
        *slot = Some(0);
    }
    queue.push_back(start);
    while let Some(node) = queue.pop_front() {
        let d = dist.get(node).copied().flatten()?;
        if node == goal {
            return Some(d);
        }
        if let Some(neighbors) = adj.get(node) {
            for &next in neighbors {
                if dist.get(next).copied().flatten().is_none() {
                    if let Some(slot) = dist.get_mut(next) {
                        *slot = Some(d + 1);
                    }
                    queue.push_back(next);
                }
            }
        }
    }
    None
}",
    },
    RustPattern {
        id: "const_lookup_table",
        title: "Compile-time const fn lookup table (zero runtime init)",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["const fn", "lookup table", "lut", "compile time"],
        code: r"pub const SQUARES: [u32; 16] = {
    let mut table = [0u32; 16];
    let mut i = 0usize;
    while i < 16 {
        table[i] = (i as u32) * (i as u32);
        i += 1;
    }
    table
};",
    },
    RustPattern {
        id: "json_escape_safe",
        title: "RFC 8259 JSON string escaping without serde",
        layer: RustLayer::Production,
        keywords: &["json escape", "rfc 8259", "no serde", "escape string"],
        code: "pub fn escape_json(input: &str) -> String {\n    let mut out = String::with_capacity(input.len());\n    for ch in input.chars() {\n        match ch {\n            '\"' => out.push_str(\"\\\"\"),\n            '\\\\' => out.push_str(\"\\\\\\\\\"),\n            '\\n' => out.push_str(\"\\\\n\"),\n            '\\r' => out.push_str(\"\\\\r\"),\n            '\\t' => out.push_str(\"\\\\t\"),\n            c => out.push(c),\n        }\n    }\n    out\n}",
    },
    // --- Gap 3: Unsafe Rust, FFI & SIMD ---
    RustPattern {
        id: "ffi_c_abi_repr_c",
        title: "C-ABI repr(C) struct and null-checked extern C helper",
        layer: RustLayer::Production,
        keywords: &["ffi", "extern", "repr", "c_abi", "abi", "raw", "pointer", "null"],
        code: r"#[repr(C)]
pub struct Vec2F {
    pub x: f32,
    pub y: f32,
}

/// # Safety
/// If `ptr` is non-null, it must be valid for reads of one initialized `Vec2F`.
pub unsafe fn vec2_dot_c(ptr: *const Vec2F) -> f32 {
    if ptr.is_null() {
        return 0.0;
    }
    // SAFETY: Caller guarantees non-null `ptr` is aligned and initialized.
    let v = unsafe { &*ptr };
    v.x.mul_add(v.x, v.y * v.y)
}",
    },
    RustPattern {
        id: "unsafe_nonnull_slice_ref",
        title: "Checked NonNull slice reconstruction with alignment guard",
        layer: RustLayer::Memory,
        keywords: &["nonnull", "unsafe", "raw", "pointer", "from_raw_parts", "aliasing", "align"],
        code: r"use std::mem::align_of;
use std::ptr::NonNull;

/// # Safety
/// `ptr` must point to `len` initialized, properly aligned `T` values valid for `'a`
/// with no mutable aliases during `'a`.
pub unsafe fn safe_slice_from_nonnull<'a, T>(ptr: NonNull<T>, len: usize) -> Option<&'a [T]> {
    let addr = ptr.as_ptr() as usize;
    if !addr.is_multiple_of(align_of::<T>()) {
        return None;
    }
    // SAFETY: Alignment verified above; validity, initialization, and aliasing upheld by caller.
    Some(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) })
}",
    },
    RustPattern {
        id: "simd_checked_slice_chunks",
        title: "SIMD-friendly chunks_exact dot product with scalar tail",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["simd", "dot", "chunks_exact", "vectorize", "avx", "neon", "kernel"],
        code: r"pub fn dot_f32_vectorizable(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [0.0_f32; 4];
    let ac = a[..n].chunks_exact(4);
    let bc = b[..n].chunks_exact(4);
    let a_rem = ac.remainder();
    let b_rem = bc.remainder();
    for (x, y) in ac.zip(bc) {
        acc[0] = x[0].mul_add(y[0], acc[0]);
        acc[1] = x[1].mul_add(y[1], acc[1]);
        acc[2] = x[2].mul_add(y[2], acc[2]);
        acc[3] = x[3].mul_add(y[3], acc[3]);
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in a_rem.iter().zip(b_rem.iter()) {
        sum = x.mul_add(*y, sum);
    }
    sum
}",
    },
    // --- Gap 4: Async Rust & Pinning ---
    RustPattern {
        id: "async_custom_future_pin",
        title: "Manual std Future implementation with Pin and Poll",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["async", "future", "pin", "poll", "waker", "context", "unpin"],
        code: r"use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

pub struct ReadyValue<T>(Option<T>);

impl<T> ReadyValue<T> {
    pub const fn new(val: T) -> Self {
        Self(Some(val))
    }
}

impl<T: Unpin> Future for ReadyValue<T> {
    type Output = Option<T>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready(self.get_mut().0.take())
    }
}",
    },
    RustPattern {
        id: "async_send_sync_bound",
        title: "Boxed Send Future helper enforcing Send across await",
        layer: RustLayer::ConcurrencyPerf,
        keywords: &["async", "send", "sync", "await", "pin", "box_future", "tokio"],
        code: r"use std::future::Future;
use std::pin::Pin;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub fn erase_send_future<'a, F, T>(fut: F) -> BoxFuture<'a, T>
where
    F: Future<Output = T> + Send + 'a,
{
    Box::pin(fut)
}",
    },
    // --- Gap 5: Traits, Generics & Type-State Pattern ---
    RustPattern {
        id: "typestate_phantom_data",
        title: "Zero-cost type-state pattern using PhantomData",
        layer: RustLayer::Idiomatic,
        keywords: &["typestate", "phantom", "phantomdata", "state_machine", "marker", "builder"],
        code: r"use std::marker::PhantomData;

pub struct Closed;
pub struct Open;

pub struct Channel<State> {
    id: u64,
    _state: PhantomData<State>,
}

impl Channel<Closed> {
    pub const fn new(id: u64) -> Self {
        Self { id, _state: PhantomData }
    }

    pub const fn open(self) -> Channel<Open> {
        Channel { id: self.id, _state: PhantomData }
    }
}

impl Channel<Open> {
    pub const fn id(&self) -> u64 {
        self.id
    }

    pub const fn close(self) -> Channel<Closed> {
        Channel { id: self.id, _state: PhantomData }
    }
}",
    },
    RustPattern {
        id: "associated_type_trait",
        title: "Trait with associated type and generic accumulator",
        layer: RustLayer::Idiomatic,
        keywords: &["associated", "trait", "generic", "bound", "abstraction", "where"],
        code: r"pub trait Reducer {
    type Item;
    type Output;

    fn init(&self) -> Self::Output;
    fn step(&self, acc: Self::Output, item: Self::Item) -> Self::Output;
}

pub fn fold_with<R: Reducer>(reducer: &R, items: impl IntoIterator<Item = R::Item>) -> R::Output {
    let mut acc = reducer.init();
    for item in items {
        acc = reducer.step(acc, item);
    }
    acc
}",
    },
    // --- Gap 6: Declarative Macros ---
    RustPattern {
        id: "macro_rules_hygienic",
        title: "Hygienic macro_rules helper returning Result without panic",
        layer: RustLayer::Production,
        keywords: &["macro", "macro_rules", "hygienic", "dsl", "declarative"],
        code: r#"#[macro_export]
macro_rules! ensure_ok {
    ($cond:expr, $err:expr $(,)?) => {
        if !$cond {
            return Err($err);
        }
    };
}

pub fn validate_positive(n: i64) -> Result<i64, &'static str> {
    ensure_ok!(n > 0, "value must be positive");
    Ok(n)
}"#,
    },
    RustPattern {
        id: "unsafe_maybe_uninit_array",
        title: "Safe MaybeUninit array initialization without UB",
        layer: RustLayer::Memory,
        keywords: &["maybeuninit", "miri", "uninit", "aliasing", "unsafe", "assume_init", "array"],
        code: r"use std::mem::MaybeUninit;

pub fn build_squares<const N: usize>() -> [usize; N] {
    let mut buf: [MaybeUninit<usize>; N] = [const { MaybeUninit::uninit() }; N];
    for (i, slot) in buf.iter_mut().enumerate() {
        slot.write(i.saturating_mul(i));
    }
    // SAFETY: Every element in `0..N` was explicitly initialized via `slot.write(...)`.
    unsafe { buf.map(|slot| slot.assume_init()) }
}",
    },
    RustPattern {
        id: "proc_macro_minimal_std",
        title: "Zero-dependency standalone proc-macro using std proc_macro",
        layer: RustLayer::Production,
        keywords: &["proc_macro", "procmacro", "derive", "tokenstream", "attribute", "macro"],
        code: r"extern crate proc_macro;
use proc_macro::TokenStream;

/// Minimal zero-dependency function-like proc-macro identity pass-through.
/// Compile with `rustc --crate-type proc-macro` or `[lib] proc-macro = true`.
#[proc_macro]
pub fn passthrough(input: TokenStream) -> TokenStream {
    input
}",
    },
];

fn contains_word(haystack: &str, needle: &str) -> bool {
    let n = needle.to_ascii_lowercase();
    let mut start = 0usize;
    let bytes = haystack.as_bytes();
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(&n)) {
        let idx = start + rel;
        let end = idx + n.len();
        let left_ok = idx == 0 || !bytes.get(idx - 1).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        let right_ok = !bytes.get(end).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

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
            if contains_word(&lower, pat.id) {
                score += 6;
            }
            for &kw in pat.keywords {
                if contains_word(&lower, kw) {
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
    let top_score = scored.first().map_or(0, |(s, _)| *s);
    let min_score = if top_score >= 6 { 4 } else { 1 };
    scored
        .into_iter()
        .filter(|(s, _)| *s >= min_score)
        .take(top_k)
        .map(|(_, p)| p)
        .collect()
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
        assert_eq!(hex.len(), 1);
        assert!(hex.first().is_some_and(|p| p.id == "parse_hex_byte"));

        let pal = retrieve_rust_patterns("Write a Rust function is_palindrome(s: &str) -> bool", 2);
        assert!(pal.is_empty(), "unrelated prompt should not inject noise, got {pal:?}");

        let med = retrieve_rust_patterns("Write a Rust function median_f64(values: &[f64]) -> Option<f64>", 2);
        assert!(med.first().is_some_and(|p| p.id == "float_sort_total_cmp"));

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
