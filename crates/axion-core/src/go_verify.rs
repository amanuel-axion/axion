//! Static Go safety, concurrency, and idiom auditor.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of running static audit + `gofmt -e` + `go vet` + optional `go test -race`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoCheckResult {
    /// Whether static audit and Go toolchain checks passed.
    pub passed: bool,
    /// Whether `go test -race` executed test functions.
    pub ran_tests: bool,
    /// Violations returned by [`static_go_audit`].
    pub static_issues: Vec<String>,
    /// Combined `gofmt`/`go vet`/`go test -race` diagnostics on failure.
    pub diagnostics: String,
}

impl GoCheckResult {
    /// True when both static audit and Go compiler/vet/race checks succeeded.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first closed ```` ```go ```` or ```` ```golang ```` code block.
#[must_use]
pub fn extract_go_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            let lower = trimmed.to_ascii_lowercase();
            if lower == "```go" || lower == "```golang" {
                in_block = true;
            }
        } else if trimmed.starts_with("```") {
            let code = buf.join("\n");
            return if code.trim().is_empty() {
                None
            } else {
                Some(code)
            };
        } else {
            buf.push(line);
        }
    }
    None
}

/// Strip `//` and `/* ... */` comments while preserving `"..."` and `` `...` `` strings.
#[must_use]
pub fn strip_go_comments(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut in_dquote = false;
    let mut in_raw = false;
    let mut in_line_comment = false;
    let mut in_block_comment = false;

    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();

        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if in_block_comment {
            if b == b'*' && next == Some(b'/') {
                in_block_comment = false;
                i += 2;
            } else {
                if b == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if in_dquote {
            out.push(b as char);
            if b == b'\\' && next.is_some() {
                if let Some(nb) = next {
                    out.push(nb as char);
                }
                i += 2;
                continue;
            }
            if b == b'"' {
                in_dquote = false;
            }
            i += 1;
            continue;
        }
        if in_raw {
            out.push(b as char);
            if b == b'`' {
                in_raw = false;
            }
            i += 1;
            continue;
        }

        if b == b'/' && next == Some(b'/') {
            in_line_comment = true;
            i += 2;
            continue;
        }
        if b == b'/' && next == Some(b'*') {
            in_block_comment = true;
            i += 2;
            continue;
        }
        if b == b'"' {
            in_dquote = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'`' {
            in_raw = true;
            out.push('`');
            i += 1;
            continue;
        }

        out.push(b as char);
        i += 1;
    }
    out
}

fn is_secret_assignment(line_lower: &str) -> bool {
    const KEYS: &[&str] = &["password", "api_key", "apikey", "secret", "auth_token"];
    for key in KEYS {
        if let Some(pos) = line_lower.find(key) {
            let rest = &line_lower[pos + key.len()..];
            let trimmed = rest.trim_start();
            if trimmed.starts_with("= \"")
                || trimmed.starts_with(":= \"")
                || trimmed.starts_with("=\"")
                || trimmed.starts_with(":=\"")
            {
                return true;
            }
        }
    }
    line_lower.contains("\"sk-")
}

/// Statically audit Go code for ignored errors, concurrency leaks, mutex-by-value, and security traps.
#[must_use]
pub fn static_go_audit(code: &str) -> Vec<String> {
    let cleaned = strip_go_comments(code);
    let mut issues = Vec::new();
    let lower = cleaned.to_ascii_lowercase();

    for raw in cleaned.lines() {
        let trimmed = raw.trim();
        let line_lower = trimmed.to_ascii_lowercase();

        if trimmed.contains("panic(") {
            issues.push("Avoid `panic(` in library/service code; return an explicit `error`.".to_string());
        }
        if let Some(rhs) = trimmed.strip_prefix("_ = ") {
            if rhs.contains('(') {
                issues.push("Ignored call result (`_ = fn(...)`); handle returned `error` with `if err != nil`.".to_string());
            }
        }
        if (line_lower.contains("exec.command(\"sh\", \"-c\"")
            || line_lower.contains("exec.command(\"bash\", \"-c\""))
            && !issues.iter().any(|i| i.contains("Shell command"))
        {
            issues.push("Shell command injection risk: avoid `exec.Command(\"sh\"/\"bash\", \"-c\", ...)`; pass explicit args.".to_string());
        }
        if line_lower.contains("fmt.sprintf(")
            && (line_lower.contains("select ")
                || line_lower.contains("insert ")
                || line_lower.contains("update ")
                || line_lower.contains("delete "))
            && !issues.iter().any(|i| i.contains("SQL injection"))
        {
            issues.push("SQL injection risk: do not build SQL with `fmt.Sprintf`; use parameterized `$1`/`?` queries.".to_string());
        }
        if is_secret_assignment(&line_lower)
            && !issues.iter().any(|i| i.contains("Hardcoded secret"))
        {
            issues.push("Hardcoded secret detected; load credentials from environment or secret manager.".to_string());
        }
        if trimmed.starts_with("func ") {
            let has_val_mutex = (trimmed.contains("sync.Mutex") && !trimmed.contains("*sync.Mutex"))
                || (trimmed.contains("sync.RWMutex") && !trimmed.contains("*sync.RWMutex"));
            if has_val_mutex {
                issues.push("`sync.Mutex` / `sync.RWMutex` must be passed by pointer (`*sync.Mutex`), never by value.".to_string());
            }
        }
    }

    if lower.contains("go func(") {
        let has_sync = cleaned.contains("sync.WaitGroup")
            || cleaned.contains("wg.Add(")
            || cleaned.contains("wg.Done(")
            || cleaned.contains("errgroup")
            || cleaned.contains("context.Context")
            || cleaned.contains("ctx.Done()");
        if !has_sync {
            issues.push("Goroutine (`go func()`) spawned without `context.Context` cancellation or `sync.WaitGroup` tracking.".to_string());
        }
    }

    issues
}

/// Format a [`GoCheckResult`] into a concise verdict + diagnostic block for CLI/LLM repair.
#[must_use]
pub fn format_go_feedback(res: &GoCheckResult) -> String {
    if res.is_clean() {
        return if res.ran_tests {
            "[go-verify: PASS (gofmt + go vet + race tests)]".to_string()
        } else {
            "[go-verify: PASS (gofmt + go vet)]".to_string()
        };
    }

    let mut out = String::from("[go-verify: FAIL]");
    if !res.static_issues.is_empty() {
        out.push_str("\nStatic safety/concurrency violations:");
        for issue in &res.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    if !res.diagnostics.trim().is_empty() {
        out.push_str("\nGo diagnostics:\n");
        out.push_str(res.diagnostics.trim());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_go_block() {
        let txt = "Here:\n```go\npackage main\nfunc main() {}\n```\n";
        assert!(extract_go_block(txt).is_some());
        let txt2 = "```golang\nfunc add(a, b int) int { return a + b }\n```";
        assert!(extract_go_block(txt2).is_some());
        assert!(extract_go_block("```go\nunclosed").is_none());
    }

    #[test]
    fn catches_go_safety_and_concurrency_traps() {
        let bad = r#"
package main
import (
    "fmt"
    "os/exec"
    "sync"
)
func lockIt(mu sync.Mutex) {
    _ = doWork()
    exec.Command("sh", "-c", "ls")
    q := fmt.Sprintf("SELECT * FROM users WHERE name = '%s'", "bob")
    _ = q
    go func() { fmt.Println("leak") }()
    panic("boom")
}
"#;
        let issues = static_go_audit(bad);
        assert!(issues.iter().any(|i| i.contains("panic(")));
        assert!(issues.iter().any(|i| i.contains("_ = fn")));
        assert!(issues.iter().any(|i| i.contains("Shell command")));
        assert!(issues.iter().any(|i| i.contains("SQL injection")));
        assert!(issues.iter().any(|i| i.contains("*sync.Mutex")));
        assert!(issues.iter().any(|i| i.contains("Goroutine")));
    }

    #[test]
    fn clean_go_passes_static_audit() {
        let good = r#"
package demo
import (
    "context"
    "fmt"
    "sync"
)
// never call panic( or exec.Command("sh", "-c", ...)
func run(ctx context.Context, mu *sync.Mutex, wg *sync.WaitGroup) error {
    wg.Add(1)
    go func() {
        defer wg.Done()
        select {
        case <-ctx.Done():
        default:
            mu.Lock()
            mu.Unlock()
        }
    }()
    if err := ctx.Err(); err != nil {
        return fmt.Errorf("context failed: %w", err)
    }
    return nil
}
"#;
        assert_eq!(static_go_audit(good), Vec::<String>::new());
    }
}
