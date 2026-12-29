//! Axion's curated Senior Python 3 pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::py_verify::static_py_audit`].

/// Mastery category from Pillar 5 (Python).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyLayer {
    /// Frozen/slotted dataclasses, `TypeGuard`, `Protocol`, and strict typing.
    TypingData,
    /// `O(1)` memory streaming generators (`yield`).
    Generators,
    /// `asyncio` concurrency, `Semaphore`, `TaskGroup`, and timeouts.
    Async,
    /// Vectorized `NumPy` numeric and ML kernels.
    Vectorized,
    /// Safe I/O, `json`, `subprocess` without `shell=True`, and error hygiene.
    Safety,
}

/// A single verified Python 3 building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: PyLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 35 verified Senior Python 3 patterns.
pub const PY_PATTERNS: &[PyPattern] = &[
    // --- 1. Typing & Dataclasses ---
    PyPattern {
        id: "dataclass_frozen_slots",
        title: "Immutable memory-efficient dataclass with frozen=True and slots=True",
        layer: PyLayer::TypingData,
        keywords: &["dataclass", "frozen", "slots", "immutable", "struct", "typing"],
        code: r"from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class TokenStats:
    model: str
    tokens: int
    seconds: float

    def tok_per_sec(self) -> float:
        if self.seconds <= 0.0:
            return 0.0
        return self.tokens / self.seconds",
    },
    PyPattern {
        id: "type_guard_list_str",
        title: "Runtime narrowing helper using typing.TypeGuard",
        layer: PyLayer::TypingData,
        keywords: &["typeguard", "typing", "narrow", "validate", "isinstance"],
        code: r"from typing import Any, TypeGuard

def is_str_list(val: object) -> TypeGuard[list[str]]:
    return isinstance(val, list) and all(isinstance(x, str) for x in val)

def normalize(payload: Any) -> list[str]:
    if is_str_list(payload):
        return [s.strip() for s in payload]
    return []",
    },
    PyPattern {
        id: "protocol_structural_typing",
        title: "Structural duck-typing interface via typing.Protocol",
        layer: PyLayer::TypingData,
        keywords: &["protocol", "interface", "typing", "duck", "generic"],
        code: r"from typing import Protocol

class Scorer(Protocol):
    def score(self, text: str) -> float: ...

def best_item(items: list[str], scorer: Scorer) -> str | None:
    if not items:
        return None
    return max(items, key=scorer.score)",
    },
    PyPattern {
        id: "safe_none_default_arg",
        title: "Avoiding mutable default arguments with None sentinel",
        layer: PyLayer::TypingData,
        keywords: &["default", "mutable", "none", "list", "dedup", "append"],
        code: r"def append_unique(value: int, items: list[int] | None = None) -> list[int]:
    result = [] if items is None else list(items)
    if value not in result:
        result.append(value)
    return result",
    },
    PyPattern {
        id: "dedup_preserve_order_py",
        title: "Order-preserving list deduplication using dict.fromkeys",
        layer: PyLayer::TypingData,
        keywords: &["dedup", "duplicate", "unique", "order", "list", "preserve"],
        code: r"def dedup_preserve_order(items: list[int]) -> list[int]:
    return list(dict.fromkeys(items))",
    },
    // --- 2. Memory-Efficient Generators ---
    PyPattern {
        id: "generator_stream_lines",
        title: "O(1) memory line-by-line file streaming generator with yield",
        layer: PyLayer::Generators,
        keywords: &["generator", "yield", "stream", "file", "lines", "memory", "large"],
        code: r#"from collections.abc import Iterator
from pathlib import Path

def stream_lines(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            yield line.rstrip("\r\n")"#,
    },
    PyPattern {
        id: "generator_stream_jsonl",
        title: "Streaming JSONL parser yielding parsed dicts without loading full file",
        layer: PyLayer::Generators,
        keywords: &["jsonl", "json", "stream", "yield", "generator", "parse"],
        code: r#"import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

def stream_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj"#,
    },
    PyPattern {
        id: "generator_batch_chunks",
        title: "Fixed-size batching generator using itertools.islice",
        layer: PyLayer::Generators,
        keywords: &["batch", "chunk", "islice", "generator", "yield", "iterator"],
        code: r"from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

T = TypeVar('T')

def batched(iterable: Iterable[T], size: int) -> Iterator[list[T]]:
    if size <= 0:
        raise ValueError('batch size must be positive')
    it = iter(iterable)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            return
        yield chunk",
    },
    PyPattern {
        id: "generator_sliding_window",
        title: "O(k) memory sliding window generator using collections.deque",
        layer: PyLayer::Generators,
        keywords: &["window", "sliding", "deque", "generator", "yield", "stream"],
        code: r"from collections import deque
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar('T')

def sliding_window(seq: Iterable[T], width: int) -> Iterator[tuple[T, ...]]:
    if width <= 0:
        raise ValueError('width must be positive')
    win: deque[T] = deque(maxlen=width)
    for item in seq:
        win.append(item)
        if len(win) == width:
            yield tuple(win)",
    },
    // --- 3. Asyncio Concurrency ---
    PyPattern {
        id: "asyncio_semaphore_gather",
        title: "Rate-limited concurrent worker pool with asyncio.Semaphore",
        layer: PyLayer::Async,
        keywords: &["asyncio", "semaphore", "gather", "concurrent", "rate_limit", "async"],
        code: r"import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar('T')
R = TypeVar('R')

async def run_bounded(
    items: list[T],
    worker: Callable[[T], Awaitable[R]],
    limit: int = 8,
) -> list[R]:
    sem = asyncio.Semaphore(max(1, limit))

    async def _run(item: T) -> R:
        async with sem:
            return await worker(item)

    return await asyncio.gather(*(_run(i) for i in items))",
    },
    PyPattern {
        id: "asyncio_timeout_retry",
        title: "Async retry with timeout and exponential backoff",
        layer: PyLayer::Async,
        keywords: &["asyncio", "retry", "backoff", "timeout", "wait_for", "async"],
        code: r"import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar('T')

async def retry_async(
    fn: Callable[[], Awaitable[T]],
    attempts: int = 3,
    timeout_s: float = 5.0,
) -> T:
    delay = 0.25
    last_exc: Exception | None = None
    for _ in range(max(1, attempts)):
        try:
            return await asyncio.wait_for(fn(), timeout=timeout_s)
        except (TimeoutError, OSError) as exc:
            last_exc = exc
            await asyncio.sleep(delay)
            delay *= 2.0
    if last_exc is not None:
        raise last_exc
    raise RuntimeError('retry_async exhausted without executing')",
    },
    PyPattern {
        id: "async_context_manager",
        title: "Async context manager using contextlib.asynccontextmanager",
        layer: PyLayer::Async,
        keywords: &["async", "asynccontextmanager", "context", "with", "resource"],
        code: r"from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

@asynccontextmanager
async def managed_flag(state: dict[str, bool], key: str) -> AsyncIterator[None]:
    state[key] = True
    try:
        yield
    finally:
        state[key] = False",
    },
    // --- 4. Vectorized NumPy / Math ---
    PyPattern {
        id: "numpy_stable_softmax",
        title: "Numerically stable vectorized NumPy softmax",
        layer: PyLayer::Vectorized,
        keywords: &["numpy", "softmax", "vectorized", "stable", "exp", "math", "ml"],
        code: r"import numpy as np
from numpy.typing import NDArray

def softmax(x: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)",
    },
    PyPattern {
        id: "numpy_cosine_similarity",
        title: "Vectorized NumPy cosine similarity with zero-norm guard",
        layer: PyLayer::Vectorized,
        keywords: &["numpy", "cosine", "similarity", "vector", "dot", "embedding"],
        code: r"import numpy as np
from numpy.typing import NDArray

def cosine_similarity(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)",
    },
    PyPattern {
        id: "numpy_rmsnorm",
        title: "Vectorized NumPy RMSNorm layer with epsilon guard",
        layer: PyLayer::Vectorized,
        keywords: &["numpy", "rmsnorm", "norm", "rms", "vectorized", "llm"],
        code: r"import numpy as np
from numpy.typing import NDArray

def rms_norm(
    x: NDArray[np.float64],
    weight: NDArray[np.float64],
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight",
    },
    PyPattern {
        id: "numpy_zscore",
        title: "Vectorized NumPy z-score standardization with zero-std guard",
        layer: PyLayer::Vectorized,
        keywords: &["numpy", "zscore", "normalize", "std", "mean", "vectorized"],
        code: r"import numpy as np
from numpy.typing import NDArray

def zscore(x: NDArray[np.float64]) -> NDArray[np.float64]:
    std = float(np.std(x))
    if std == 0.0:
        return np.zeros_like(x)
    return (x - np.mean(x)) / std",
    },
    // --- 5. Safety & Idiomatic Stdlib ---
    PyPattern {
        id: "safe_subprocess_args",
        title: "Safe subprocess execution using arg list and shell=False",
        layer: PyLayer::Safety,
        keywords: &["subprocess", "shell", "command", "security", "exec", "run"],
        code: r"import subprocess

def run_safe(args: list[str], timeout_s: float = 10.0) -> tuple[int, str]:
    if not args:
        raise ValueError('args must not be empty')
    proc = subprocess.run(
        args,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return proc.returncode, proc.stdout",
    },
    PyPattern {
        id: "safe_json_parse",
        title: "Safe JSON object loader catching JSONDecodeError",
        layer: PyLayer::Safety,
        keywords: &["json", "parse", "loads", "pickle", "safe", "deserialize"],
        code: r"import json
from typing import Any

def load_json_dict(raw: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None",
    },
    PyPattern {
        id: "safe_parse_int",
        title: "Strict integer parser returning None instead of bare except",
        layer: PyLayer::Safety,
        keywords: &["parse", "int", "except", "valueerror", "safe", "convert"],
        code: r"def parse_int(text: str) -> int | None:
    try:
        return int(text.strip())
    except ValueError:
        return None",
    },
    PyPattern {
        id: "lru_cache_fib",
        title: "Memoized recursion using functools.lru_cache",
        layer: PyLayer::TypingData,
        keywords: &["lru_cache", "cache", "memoize", "fib", "fibonacci", "functools"],
        code: r"from functools import lru_cache

@lru_cache(maxsize=256)
def fib(n: int) -> int:
    if n < 0:
        raise ValueError('n must be non-negative')
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)",
    },
    // --- 6. Additional Senior Python 3.14 Patterns (15) ---
    PyPattern {
        id: "strenum_safe_choices",
        title: "Type-safe string enum with StrEnum",
        layer: PyLayer::TypingData,
        keywords: &["enum", "strenum", "status", "choice", "literal"],
        code: r"from enum import StrEnum

class JobState(StrEnum):
    PENDING = 'pending'
    RUNNING = 'running'
    DONE = 'done'

def is_terminal(state: JobState) -> bool:
    return state == JobState.DONE",
    },
    PyPattern {
        id: "typeddict_payload_contract",
        title: "TypedDict schema contract for JSON payloads",
        layer: PyLayer::TypingData,
        keywords: &["typeddict", "json", "schema", "dict", "contract", "payload"],
        code: r#"from typing import TypedDict

class MetricRow(TypedDict):
    name: str
    value: float
    unit: str

def format_metric(row: MetricRow) -> str:
    return f"{row['name']}: {row['value']:.2f} {row['unit']}"
"#,
    },
    PyPattern {
        id: "counter_top_k_freq",
        title: "O(n) frequency counting and top-k with collections.Counter",
        layer: PyLayer::TypingData,
        keywords: &["counter", "frequency", "top", "most_common", "count"],
        code: r"from collections import Counter

def top_k_tokens(tokens: list[str], k: int) -> list[tuple[str, int]]:
    return Counter(tokens).most_common(k)",
    },
    PyPattern {
        id: "batched_stream_chunks",
        title: "Lazy fixed-size batching with itertools.batched",
        layer: PyLayer::Generators,
        keywords: &["batch", "batched", "chunk", "itertools", "stream", "iterator"],
        code: r"from collections.abc import Iterable, Iterator
from itertools import batched

def chunk_items(items: Iterable[int], size: int) -> Iterator[tuple[int, ...]]:
    return batched(items, size)",
    },
    PyPattern {
        id: "bisect_left_sorted_lookup",
        title: "O(log n) sorted boundary lookup with bisect_left",
        layer: PyLayer::Generators,
        keywords: &["bisect", "binary", "search", "sorted", "log"],
        code: r"from bisect import bisect_left

def index_of_sorted(values: list[int], target: int) -> int:
    idx = bisect_left(values, target)
    if idx < len(values) and values[idx] == target:
        return idx
    return -1",
    },
    PyPattern {
        id: "heapq_nlargest_stream",
        title: "Bounded top-k selection from an iterable using heapq.nlargest",
        layer: PyLayer::Generators,
        keywords: &["heapq", "nlargest", "topk", "priority", "heap"],
        code: r"import heapq
from collections.abc import Iterable

def largest_k(values: Iterable[float], k: int) -> list[float]:
    return heapq.nlargest(k, values)",
    },
    PyPattern {
        id: "async_taskgroup_structured",
        title: "Structured concurrency with asyncio.TaskGroup",
        layer: PyLayer::Async,
        keywords: &["asyncio", "taskgroup", "structured", "concurrent", "tasks"],
        code: r"import asyncio

async def fetch_all_squared(nums: list[int]) -> list[int]:
    async def work(n: int) -> int:
        await asyncio.sleep(0)
        return n * n

    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(work(n)) for n in nums]
    return [t.result() for t in tasks]",
    },
    PyPattern {
        id: "async_wait_for_timeout",
        title: "Bounded async operation timeout with asyncio.wait_for",
        layer: PyLayer::Async,
        keywords: &["asyncio", "timeout", "wait_for", "cancel", "deadline"],
        code: r"import asyncio
from collections.abc import Awaitable

async def with_timeout(coro: Awaitable[str], seconds: float) -> str | None:
    try:
        return await asyncio.wait_for(coro, timeout=seconds)
    except TimeoutError:
        return None",
    },
    PyPattern {
        id: "async_queue_worker_pool",
        title: "Bounded async producer-consumer queue worker",
        layer: PyLayer::Async,
        keywords: &["asyncio", "queue", "worker", "producer", "consumer"],
        code: r"import asyncio

async def drain_queue(q: asyncio.Queue[int]) -> int:
    total = 0
    while True:
        item = await q.get()
        try:
            if item < 0:
                return total
            total += item
        finally:
            q.task_done()",
    },
    PyPattern {
        id: "lru_cache_memoize",
        title: "Memoized pure recursion with functools.lru_cache",
        layer: PyLayer::Vectorized,
        keywords: &["lru_cache", "cache", "memoize", "dp", "fibonacci"],
        code: r"from functools import lru_cache

@lru_cache(maxsize=1024)
def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)",
    },
    PyPattern {
        id: "decimal_exact_currency",
        title: "Exact base-10 arithmetic with decimal.Decimal",
        layer: PyLayer::Vectorized,
        keywords: &["decimal", "money", "currency", "rounding", "float", "exact"],
        code: r"from decimal import Decimal, ROUND_HALF_UP

def apply_tax(amount: Decimal, rate: Decimal) -> Decimal:
    total = amount * (Decimal('1') + rate)
    return total.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)",
    },
    PyPattern {
        id: "secrets_constant_time_compare",
        title: "Constant-time token comparison with secrets.compare_digest",
        layer: PyLayer::Safety,
        keywords: &["secrets", "token", "hmac", "timing", "constant", "compare_digest"],
        code: r"import secrets

def verify_token(provided: str, expected: str) -> bool:
    return secrets.compare_digest(provided, expected)",
    },
    PyPattern {
        id: "path_traversal_guard",
        title: "Directory traversal protection with Path.resolve and is_relative_to",
        layer: PyLayer::Safety,
        keywords: &["path", "pathlib", "traversal", "sandbox", "security", "resolve"],
        code: r"from pathlib import Path

def safe_child_path(base_dir: Path, user_rel: str) -> Path:
    base = base_dir.resolve()
    target = (base / user_rel).resolve()
    if not target.is_relative_to(base):
        raise ValueError('Path escapes base directory')
    return target",
    },
    PyPattern {
        id: "sqlite_parameterized_query",
        title: "Parameterized sqlite3 query preventing SQL injection",
        layer: PyLayer::Safety,
        keywords: &["sqlite", "sqlite3", "sql", "query", "injection", "parameterized"],
        code: r"import sqlite3

def find_user_email(conn: sqlite3.Connection, user_id: int) -> str | None:
    cur = conn.execute('SELECT email FROM users WHERE id = ?', (user_id,))
    row = cur.fetchone()
    return None if row is None else str(row[0])",
    },
    PyPattern {
        id: "atomic_json_file_write",
        title: "Atomic JSON file write via temp file and os.replace",
        layer: PyLayer::Safety,
        keywords: &["json", "atomic", "write", "replace", "temp", "durable"],
        code: r"import json
import os
from pathlib import Path
from typing import Any

def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)",
    },
];

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(needle)) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0
            || haystack
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !c.is_ascii_alphanumeric());
        let after_ok = end == haystack.len()
            || haystack
                .get(end..)
                .and_then(|s| s.chars().next())
                .is_some_and(|c| !c.is_ascii_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = end;
    }
    false
}

/// Heuristic check whether a coding prompt is specifically asking for Python.
#[must_use]
pub fn is_py_prompt(prompt: &str) -> bool {
    const PY_HINTS: &[&str] = &[
        "python", "python3", "dataclass", "asyncio", "numpy", "typeguard", "lru_cache",
        "subprocess", "jsonl", "pytest",
    ];
    let q = prompt.to_ascii_lowercase();
    if contains_word(&q, "rust")
        || contains_word(&q, "cargo")
        || contains_word(&q, "zig")
        || q.contains("c++")
    {
        return false;
    }
    PY_HINTS.iter().any(|kw| contains_word(&q, kw))
}

/// Retrieve the top `top_k` most relevant verified Python patterns for `query` in `<0.1 ms`.
#[must_use]
pub fn retrieve_py_patterns(query: &str, top_k: usize) -> Vec<&'static PyPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let q = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static PyPattern)> = Vec::new();
    for pat in PY_PATTERNS {
        let mut score = 0usize;
        for kw in pat.keywords {
            if contains_word(&q, kw) {
                score += 2;
            }
        }
        if q.contains(&pat.id.to_ascii_lowercase()) {
            score += 4;
        }
        if score > 0 {
            scored.push((score, pat));
        }
    }
    scored.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    let min_score = scored
        .first()
        .map_or(0, |(top, _)| if *top >= 6 { 4 } else { 1 });
    scored
        .into_iter()
        .filter(|(s, _)| *s >= min_score)
        .take(top_k)
        .map(|(_, pat)| pat)
        .collect()
}

/// Format retrieved Python patterns as a compact prompt block.
#[must_use]
pub fn format_py_context(patterns: &[&PyPattern]) -> String {
    if patterns.is_empty() {
        return String::new();
    }
    let mut out = String::from("Reference verified Python 3 pattern (no eval/exec/pickle/shell=True, no mutable defaults, use `is None`):\n");
    for pat in patterns {
        out.push_str("\n# ");
        out.push_str(pat.title);
        out.push_str("\n```python\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_py_library_patterns_pass_static_audit() {
        assert_eq!(PY_PATTERNS.len(), 35);
        for pat in PY_PATTERNS {
            let issues = crate::py_verify::static_py_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "Python pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_py_prompts() {
        assert!(is_py_prompt("Write a Python asyncio Semaphore rate limiter"));
        assert!(!is_py_prompt("Write a Rust function using HashSet"));

        let s = retrieve_py_patterns("Python dataclass frozen slots", 1);
        assert_ne!(s, [] as [&PyPattern; 0]);
        assert_eq!(s[0].id, "dataclass_frozen_slots");

        let g = retrieve_py_patterns("Python generator yield stream lines from file", 1);
        assert_ne!(g, [] as [&PyPattern; 0]);
        assert_eq!(g[0].id, "generator_stream_lines");
    }
}
