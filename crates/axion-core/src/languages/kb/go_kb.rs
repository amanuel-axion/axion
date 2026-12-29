//! Axion's curated Senior Go 1.26 pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::go_verify::static_go_audit`].

/// Mastery category from Pillar 5 (Go).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoLayer {
    /// Explicit `%w` error wrapping, `errors.Is`/`errors.As`, and close error handling.
    ErrorHandling,
    /// Bounded worker pools, semaphores, `context.WithTimeout`, and lock-free atomics.
    Concurrency,
    /// Small idiomatic interfaces, `io.Reader`/`io.Writer` streaming, and HTTP timeouts.
    InterfacesIO,
    /// Pre-allocated slices, `sync.Pool`, and `strings.Builder`.
    MemoryPool,
    /// Safe `exec.Command` args, parameterized SQL, and constant-time compare.
    Safety,
}

/// A single verified Go 1.26 building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: GoLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 20 verified Senior Go 1.26 patterns.
pub const GO_PATTERNS: &[GoPattern] = &[
    // --- 1. Error Handling (4) ---
    GoPattern {
        id: "err_wrap_fmt_errorf",
        title: "Explicit error wrapping with fmt.Errorf %w",
        layer: GoLayer::ErrorHandling,
        keywords: &["error", "wrap", "errorf", "return", "err"],
        code: r#"package axioncheck

import (
	"fmt"
	"os"
)

func ReadConfigFile(path string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config %q: %w", path, err)
	}
	return data, nil
}"#,
    },
    GoPattern {
        id: "errors_is_sentinel",
        title: "Sentinel error matching with errors.Is",
        layer: GoLayer::ErrorHandling,
        keywords: &["errors.is", "sentinel", "notfound", "error"],
        code: r#"package axioncheck

import (
	"errors"
	"fmt"
)

var ErrNotFound = errors.New("not found")

func IsMissing(err error) bool {
	return errors.Is(err, ErrNotFound)
}

func WrapMissing(id string) error {
	return fmt.Errorf("item %s: %w", id, ErrNotFound)
}"#,
    },
    GoPattern {
        id: "errors_as_typed",
        title: "Typed error extraction with errors.As",
        layer: GoLayer::ErrorHandling,
        keywords: &["errors.as", "typed", "custom", "error", "status"],
        code: r#"package axioncheck

import (
	"errors"
	"fmt"
)

type StatusError struct {
	Code int
	Msg  string
}

func (e *StatusError) Error() string {
	return fmt.Sprintf("status %d: %s", e.Code, e.Msg)
}

func ExtractStatusCode(err error) (int, bool) {
	var se *StatusError
	if errors.As(err, &se) {
		return se.Code, true
	}
	return 0, false
}"#,
    },
    GoPattern {
        id: "defer_close_error_check",
        title: "Safe deferred Close capturing write errors",
        layer: GoLayer::ErrorHandling,
        keywords: &["defer", "close", "write", "file", "error"],
        code: r#"package axioncheck

import (
	"fmt"
	"os"
)

func WriteFileChecked(path string, data []byte) (retErr error) {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %q: %w", path, err)
	}
	defer func() {
		if cerr := f.Close(); cerr != nil && retErr == nil {
			retErr = fmt.Errorf("close %q: %w", path, cerr)
		}
	}()
	if _, err := f.Write(data); err != nil {
		return fmt.Errorf("write %q: %w", path, err)
	}
	return nil
}"#,
    },
    // --- 2. Concurrency & Context (5) ---
    GoPattern {
        id: "worker_pool_bounded",
        title: "Bounded worker pool using buffered channels and sync.WaitGroup",
        layer: GoLayer::Concurrency,
        keywords: &["worker", "pool", "goroutine", "waitgroup", "channel", "concurrent"],
        code: r#"package axioncheck

import "sync"

func RunWorkerPool(jobs []int, workers int, fn func(int) int) []int {
	if workers < 1 {
		workers = 1
	}
	type task struct {
		idx int
		val int
	}
	in := make(chan task, len(jobs))
	out := make([]int, len(jobs))
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for t := range in {
				out[t.idx] = fn(t.val)
			}
		}()
	}
	for i, v := range jobs {
		in <- task{idx: i, val: v}
	}
	close(in)
	wg.Wait()
	return out
}"#,
    },
    GoPattern {
        id: "semaphore_channel_limit",
        title: "Bounded concurrency semaphore with buffered chan struct{}",
        layer: GoLayer::Concurrency,
        keywords: &["semaphore", "limit", "bounded", "concurrency", "chan", "goroutine"],
        code: r#"package axioncheck

import (
	"context"
	"sync"
)

func RunBounded(ctx context.Context, maxWorkers int, items []int, fn func(context.Context, int)) {
	if maxWorkers < 1 {
		maxWorkers = 1
	}
	sem := make(chan struct{}, maxWorkers)
	var wg sync.WaitGroup
	for _, item := range items {
		select {
		case <-ctx.Done():
			wg.Wait()
			return
		case sem <- struct{}{}:
		}
		wg.Add(1)
		go func(v int) {
			defer wg.Done()
			defer func() { <-sem }()
			fn(ctx, v)
		}(item)
	}
	wg.Wait()
}"#,
    },
    GoPattern {
        id: "context_with_timeout",
        title: "Context deadline propagation with context.WithTimeout",
        layer: GoLayer::Concurrency,
        keywords: &["context", "timeout", "deadline", "cancel", "duration"],
        code: r#"package axioncheck

import (
	"context"
	"time"
)

func CallWithTimeout(parent context.Context, d time.Duration, fn func(context.Context) error) error {
	ctx, cancel := context.WithTimeout(parent, d)
	defer cancel()
	return fn(ctx)
}"#,
    },
    GoPattern {
        id: "graceful_cancel_select",
        title: "Goroutine loop respecting ctx.Done cancellation",
        layer: GoLayer::Concurrency,
        keywords: &["graceful", "shutdown", "cancel", "select", "done", "ticker"],
        code: r#"package axioncheck

import (
	"context"
	"time"
)

func PollUntilCancelled(ctx context.Context, interval time.Duration, tick func()) {
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			tick()
		}
	}
}"#,
    },
    GoPattern {
        id: "atomic_counter_lockfree",
        title: "Race-free counter using sync/atomic.Int64",
        layer: GoLayer::Concurrency,
        keywords: &["atomic", "sync/atomic", "atomic.int64", "counter", "increment", "race", "lockfree", "int64"],
        code: r#"package axioncheck

import (
	"sync"
	"sync/atomic"
)

func CountConcurrent(n int) int64 {
	var total atomic.Int64
	var wg sync.WaitGroup
	for range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			total.Add(1)
		}()
	}
	wg.Wait()
	return total.Load()
}"#,
    },
    // --- 3. Interfaces & Streaming I/O (4) ---
    GoPattern {
        id: "io_copy_stream_reader",
        title: "O(1) memory stream copy using io.Copy",
        layer: GoLayer::InterfacesIO,
        keywords: &["io", "copy", "stream", "reader", "writer", "memory"],
        code: r#"package axioncheck

import (
	"fmt"
	"io"
)

func StreamCopy(dst io.Writer, src io.Reader) (int64, error) {
	n, err := io.Copy(dst, src)
	if err != nil {
		return n, fmt.Errorf("stream copy: %w", err)
	}
	return n, nil
}"#,
    },
    GoPattern {
        id: "bufio_scanner_lines",
        title: "Line-by-line streaming with bufio.Scanner and Err check",
        layer: GoLayer::InterfacesIO,
        keywords: &["bufio", "scanner", "lines", "stream", "reader"],
        code: r#"package axioncheck

import (
	"bufio"
	"fmt"
	"io"
)

func CountLines(r io.Reader) (int, error) {
	sc := bufio.NewScanner(r)
	lines := 0
	for sc.Scan() {
		lines++
	}
	if err := sc.Err(); err != nil {
		return 0, fmt.Errorf("scan lines: %w", err)
	}
	return lines, nil
}"#,
    },
    GoPattern {
        id: "small_interface_accept",
        title: "Small idiomatic interface accepted by caller",
        layer: GoLayer::InterfacesIO,
        keywords: &["interface", "idiomatic", "small", "store", "mock"],
        code: r#"package axioncheck

import "fmt"

type Reader interface {
	Get(key string) (string, error)
}

func FetchOrError(r Reader, key string) (string, error) {
	val, err := r.Get(key)
	if err != nil {
		return "", fmt.Errorf("get %q: %w", key, err)
	}
	return val, nil
}"#,
    },
    GoPattern {
        id: "http_client_timeout",
        title: "HTTP client configured with explicit timeout",
        layer: GoLayer::InterfacesIO,
        keywords: &["http", "client", "timeout", "net", "get"],
        code: r#"package axioncheck

import (
	"net/http"
	"time"
)

func NewHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
	}
}"#,
    },
    // --- 4. Memory & Pools (4) ---
    GoPattern {
        id: "slice_prealloc_cap",
        title: "Zero-reallocation slice mapping with pre-allocated capacity",
        layer: GoLayer::MemoryPool,
        keywords: &["slice", "prealloc", "make", "capacity", "alloc", "zero"],
        code: r"package axioncheck

func DoubleAll(in []int) []int {
	out := make([]int, 0, len(in))
	for _, v := range in {
		out = append(out, v*2)
	}
	return out
}",
    },
    GoPattern {
        id: "sync_pool_bytes_buffer",
        title: "Reusable bytes.Buffer allocation pool with sync.Pool",
        layer: GoLayer::MemoryPool,
        keywords: &["sync.pool", "pool", "buffer", "bytes", "reuse", "alloc"],
        code: r#"package axioncheck

import (
	"bytes"
	"sync"
)

var bufPool = sync.Pool{
	New: func() any {
		return new(bytes.Buffer)
	},
}

func FormatWithPool(a, b string) string {
	buf, ok := bufPool.Get().(*bytes.Buffer)
	if !ok {
		buf = new(bytes.Buffer)
	}
	buf.Reset()
	buf.WriteString(a)
	buf.WriteByte(':')
	buf.WriteString(b)
	res := buf.String()
	bufPool.Put(buf)
	return res
}"#,
    },
    GoPattern {
        id: "dedup_preserve_order_go",
        title: "O(n) order-preserving slice deduplication with map[T]struct{}",
        layer: GoLayer::MemoryPool,
        keywords: &["dedup", "duplicate", "unique", "order", "slice", "preserve"],
        code: r"package axioncheck

func DedupPreserveOrder(items []int) []int {
	seen := make(map[int]struct{}, len(items))
	out := make([]int, 0, len(items))
	for _, item := range items {
		if _, ok := seen[item]; !ok {
			seen[item] = struct{}{}
			out = append(out, item)
		}
	}
	return out
}",
    },
    GoPattern {
        id: "strings_builder_prealloc",
        title: "Efficient string joining with strings.Builder Grow",
        layer: GoLayer::MemoryPool,
        keywords: &["strings", "builder", "concat", "join", "grow"],
        code: r#"package axioncheck

import "strings"

func JoinFast(parts []string, sep string) string {
	if len(parts) == 0 {
		return ""
	}
	size := (len(parts) - 1) * len(sep)
	for _, p := range parts {
		size += len(p)
	}
	var b strings.Builder
	b.Grow(size)
	for i, p := range parts {
		if i > 0 {
			b.WriteString(sep)
		}
		b.WriteString(p)
	}
	return b.String()
}"#,
    },
    // --- 5. Security & Safety (3) ---
    GoPattern {
        id: "exec_command_safe_args",
        title: "Safe subprocess execution with exec.CommandContext and explicit args",
        layer: GoLayer::Safety,
        keywords: &["exec", "command", "subprocess", "injection", "safe", "args"],
        code: r#"package axioncheck

import (
	"context"
	"fmt"
	"os/exec"
)

func RunEcho(ctx context.Context, msg string) (string, error) {
	cmd := exec.CommandContext(ctx, "echo", msg)
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("run echo: %w", err)
	}
	return string(out), nil
}"#,
    },
    GoPattern {
        id: "sql_parameterized_query_go",
        title: "Parameterized database/sql query preventing SQL injection",
        layer: GoLayer::Safety,
        keywords: &["sql", "database", "query", "injection", "parameterized", "scan"],
        code: r#"package axioncheck

import (
	"context"
	"database/sql"
	"fmt"
)

func FindUserEmail(ctx context.Context, db *sql.DB, id int64) (string, error) {
	var email string
	err := db.QueryRowContext(ctx, "SELECT email FROM users WHERE id = ?", id).Scan(&email)
	if err != nil {
		return "", fmt.Errorf("query user %d: %w", id, err)
	}
	return email, nil
}"#,
    },
    GoPattern {
        id: "crypto_constant_time_eq",
        title: "Constant-time token comparison using crypto/subtle",
        layer: GoLayer::Safety,
        keywords: &["crypto", "subtle", "constant", "token", "timing", "secret"],
        code: r#"package axioncheck

import "crypto/subtle"

func VerifyToken(provided, expected []byte) bool {
	return subtle.ConstantTimeCompare(provided, expected) == 1
}"#,
    },
];

/// Detect whether `prompt` asks for Go (Golang) code without false-matching plain English "go".
#[must_use]
pub fn is_go_prompt(prompt: &str) -> bool {
    const STRONG: &[&str] = &[
        "golang",
        "goroutine",
        "gofmt",
        "go vet",
        "go test",
        "waitgroup",
        "errgroup",
        "sync.mutex",
        "sync.rwmutex",
        "sync.pool",
        "context.context",
        "io.reader",
        "io.writer",
        "go func",
        "in go ",
        "in go,",
        "in go.",
        "a go ",
        "go function",
        "go struct",
        "go channel",
        "go slice",
        "go interface",
        "go worker",
        "go code",
    ];
    let lower = prompt.to_ascii_lowercase();
    STRONG.iter().any(|k| lower.contains(k))
}

/// Retrieve top-`k` Go patterns by simple keyword overlap score.
#[must_use]
pub fn retrieve_go_patterns(query: &str, top_k: usize) -> Vec<&'static GoPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let lower = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static GoPattern)> = GO_PATTERNS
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

/// Format retrieved Go patterns as a concise prompt context block.
#[must_use]
pub fn format_go_context(pats: &[&GoPattern]) -> String {
    if pats.is_empty() {
        return String::new();
    }
    let mut out = String::from("Verified Go 1.26 reference pattern:\n");
    for pat in pats {
        out.push_str("// Pattern: ");
        out.push_str(pat.id);
        out.push_str(" (");
        out.push_str(pat.title);
        out.push_str(")\n");
        out.push_str("```go\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_go_library_patterns_pass_static_audit() {
        assert_eq!(GO_PATTERNS.len(), 20);
        for pat in GO_PATTERNS {
            let issues = crate::go_verify::static_go_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "Go pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_go_prompts() {
        assert!(is_go_prompt("Write a Go worker pool with WaitGroup"));
        assert!(is_go_prompt("Implement a golang semaphore limiter"));
        assert!(!is_go_prompt("Let's go grab coffee tomorrow"));
        assert!(!is_go_prompt("Write a Rust function using HashSet"));

        let w = retrieve_go_patterns("Go worker pool waitgroup channel", 1);
        assert_ne!(w, [] as [&GoPattern; 0]);
        assert_eq!(w[0].id, "worker_pool_bounded");

        let d = retrieve_go_patterns("Go dedup preserve order slice", 1);
        assert_ne!(d, [] as [&GoPattern; 0]);
        assert_eq!(d[0].id, "dedup_preserve_order_go");
    }
}
