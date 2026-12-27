//! Static auditing, fenced code extraction, and compiler feedback formatting for Rust snippets.

use crate::systems::contains_secret_pattern;

/// Result of running static audits and `rustc` verification on a Rust snippet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RustCheckResult {
    /// Whether both static audit and compiler check succeeded.
    pub passed: bool,
    /// Whether the snippet was compiled with `--test` enabled.
    pub ran_tests: bool,
    /// Static policy violations found prior to invoking `rustc`.
    pub static_issues: Vec<String>,
    /// Captured `stderr` diagnostics from `rustc` (empty if skipped or clean).
    pub compiler_stderr: String,
}

impl RustCheckResult {
    /// Returns `true` when there are no static issues and `passed` is `true`.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extracts the first fenced Rust code block (` ```rust ` or ` ```rs `) from `text`.
///
/// Returns `None` if no properly closed Rust code fence is found.
#[must_use]
pub fn extract_rust_block(text: &str) -> Option<String> {
    let mut lines = text.lines();
    let mut inside = false;
    let mut extracted = Vec::new();

    for line in &mut lines {
        let trimmed = line.trim();
        if !inside {
            if let Some(lang) = trimmed.strip_prefix("```") {
                let tag = lang.trim();
                if tag.eq_ignore_ascii_case("rust") || tag.eq_ignore_ascii_case("rs") {
                    inside = true;
                }
            }
        } else if trimmed.starts_with("```") {
            return Some(extracted.join("\n"));
        } else {
            extracted.push(line);
        }
    }

    None
}

/// Runs a zero-cost static safety and policy audit on Rust source `code`.
///
/// Flags forbidden panic/unwrap calls, undocumented `unsafe` blocks, and hardcoded secrets.
#[must_use]
pub fn static_rust_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let lines: Vec<&str> = code.lines().collect();

    for (idx, line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();

        // Skip single-line comments when checking code tokens.
        let code_part = trimmed.split("//").next().unwrap_or("");

        if code_part.contains(".unwrap(") {
            issues.push(format!(
                "line {line_no}: `.unwrap(` is forbidden; propagate errors with `?` or handle explicitly"
            ));
        }
        if code_part.contains(".expect(") {
            issues.push(format!(
                "line {line_no}: `.expect(` is forbidden; propagate errors with `?` or handle explicitly"
            ));
        }
        if code_part.contains("panic!(") {
            issues.push(format!(
                "line {line_no}: `panic!(` is forbidden; return `Result` or `Option`"
            ));
        }
        if code_part.contains("todo!(") {
            issues.push(format!(
                "line {line_no}: `todo!(` is forbidden; provide a complete implementation"
            ));
        }
        if code_part.contains("unimplemented!(") {
            issues.push(format!(
                "line {line_no}: `unimplemented!(` is forbidden; provide a complete implementation"
            ));
        }

        if has_unsafe_block(code_part) {
            let prev_has_safety = idx
                .checked_sub(1)
                .and_then(|prev| lines.get(prev))
                .is_some_and(|prev_line| prev_line.contains("// SAFETY:"));
            let inline_has_safety = trimmed.contains("// SAFETY:");
            if !prev_has_safety && !inline_has_safety {
                issues.push(format!(
                    "line {line_no}: `unsafe` block requires a `// SAFETY:` invariant comment immediately above"
                ));
            }
        }

        if contains_secret_pattern(trimmed) {
            issues.push(format!(
                "line {line_no}: potential hardcoded secret or credential detected"
            ));
        }
    }

    if code.contains("transmute(") && !code.contains("SAFETY:") {
        issues.push(
            "Found `transmute(` without a `// SAFETY:` invariant comment documenting layout/validity.".to_string(),
        );
    }
    if code.contains("async fn") && code.contains(".lock(") && code.contains(".await") {
        issues.push(
            "Possible `MutexGuard` held across `.await` in `async fn` (can deadlock or drop `Send`). Scope the lock before `.await`.".to_string(),
        );
    }
    if code.contains("static mut ") {
        issues.push(
            "Found `static mut`: global mutable statics risk data races and aliasing UB (prefer `Atomic*`, `OnceLock`, or `Mutex`).".to_string(),
        );
    }
    if code.contains("assume_init(") && !code.contains("SAFETY:") {
        issues.push(
            "Found `assume_init(` without a `// SAFETY:` invariant comment proving all bytes are initialized.".to_string(),
        );
    }
    if code.contains("as *mut ") && code.contains("as_ptr()") && !code.contains("SAFETY:") {
        issues.push(
            "Found `as_ptr() as *mut`: mutating through a shared pointer violates Stacked Borrows/Tree Borrows aliasing unless proven with `// SAFETY:` (use `UnsafeCell` or `as_mut_ptr`).".to_string(),
        );
    }
    issues
}

/// Checks whether a code slice opens an `unsafe {` block on a token boundary without direct indexing.
fn has_unsafe_block(code_part: &str) -> bool {
    let mut search_from = 0;
    while let Some(rel_idx) = code_part.get(search_from..).and_then(|s| s.find("unsafe")) {
        let start = search_from + rel_idx;
        let before_ok = start == 0
            || !code_part
                .get(..start)
                .and_then(|prefix| prefix.chars().next_back())
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let after_start = start + "unsafe".len();
        let after_starts_brace = code_part
            .get(after_start..)
            .is_some_and(|after| after.trim_start().starts_with('{'));
        if before_ok && after_starts_brace {
            return true;
        }
        search_from = after_start;
    }
    false
}

/// Formats static audit findings and `rustc` `stderr` into a concise repair prompt block.
#[must_use]
pub fn format_compiler_feedback(result: &RustCheckResult) -> String {
    if result.is_clean() {
        return String::from("[rust-verify: PASS]");
    }

    let mut out = String::from("[rust-verify: FAIL]\n");

    if !result.static_issues.is_empty() {
        out.push_str("Static audit violations:\n");
        for issue in &result.static_issues {
            out.push_str("- ");
            out.push_str(issue);
            out.push('\n');
        }
    }

    let stderr = result.compiler_stderr.trim();
    if !stderr.is_empty() {
        out.push_str("rustc diagnostics:\n");
        for line in stderr.lines().take(40) {
            out.push_str(line);
            out.push('\n');
        }
    }

    out.push_str("Fix every violation and compiler error above. Return only a single ```rust code block.");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rust_and_rs_fences() {
        let reply = "Here is the function:\n```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\nDone.";
        let extracted = extract_rust_block(reply);
        assert_eq!(
            extracted.as_deref(),
            Some("pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}")
        );

        let rs_reply = "```rs\nfn id(x: u8) -> u8 { x }\n```";
        assert_eq!(
            extract_rust_block(rs_reply).as_deref(),
            Some("fn id(x: u8) -> u8 { x }")
        );
    }

    #[test]
    fn ignores_non_rust_or_unclosed_fences() {
        assert!(extract_rust_block("```python\nprint(1)\n```").is_none());
        assert!(extract_rust_block("```rust\nfn incomplete() {}").is_none());
    }

    #[test]
    fn clean_rust_passes_static_audit() {
        let clean = r"
pub fn safe_div(a: i64, b: i64) -> Option<i64> {
    a.checked_div(b)
}

pub fn read_first(slice: &[u32]) -> u32 {
    if slice.is_empty() {
        return 0;
    }
    // SAFETY: `slice` is verified non-empty, so index 0 is in bounds.
    unsafe { *slice.get_unchecked(0) }
}
";
        let issues = static_rust_audit(clean);
        assert!(issues.is_empty(), "expected no issues, got: {issues:?}");
    }

    #[test]
    fn flags_unwrap_expect_panic_unsafe_and_secrets() {
        let bad = r#"
fn bad_code(x: Option<i32>) -> i32 {
    let api_key = "sk-1234567890abcdef1234567890abcdef";
    let _ = api_key;
    let raw = &x as *const Option<i32>;
    let _ = unsafe { *raw };
    if x.is_none() {
        panic!("boom");
    }
    x.unwrap() + x.expect("missing")
}
"#;
        let issues = static_rust_audit(bad);
        assert!(issues.iter().any(|s| s.contains(".unwrap(")));
        assert!(issues.iter().any(|s| s.contains(".expect(")));
        assert!(issues.iter().any(|s| s.contains("panic!(")));
        assert!(issues.iter().any(|s| s.contains("`unsafe` block")));
        assert!(issues.iter().any(|s| s.contains("secret")));
    }

    #[test]
    fn formats_feedback_clean_and_failed() {
        let ok = RustCheckResult {
            passed: true,
            ran_tests: false,
            static_issues: Vec::new(),
            compiler_stderr: String::new(),
        };
        assert_eq!(format_compiler_feedback(&ok), "[rust-verify: PASS]");

        let fail = RustCheckResult {
            passed: false,
            ran_tests: true,
            static_issues: vec![String::from("line 2: `.unwrap(` is forbidden")],
            compiler_stderr: String::from("error[E0308]: mismatched types"),
        };
        let msg = format_compiler_feedback(&fail);
        assert!(msg.contains("[rust-verify: FAIL]"));
        assert!(msg.contains("`.unwrap(` is forbidden"));
        assert!(msg.contains("error[E0308]"));
    }
}
