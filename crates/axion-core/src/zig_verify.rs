//! Static Zig safety auditor and compiler/test-runner feedback formatter.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of statically auditing and compiling/testing a Zig snippet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZigCheckResult {
    pub passed: bool,
    pub ran_tests: bool,
    pub static_issues: Vec<String>,
    pub compiler_stderr: String,
}

impl ZigCheckResult {
    /// Returns `true` only if both static audit and `zig` compiler/test checks passed.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first ```` ```zig ```` fenced code block from model output.
#[must_use]
pub fn extract_zig_block(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(pos) = rest.find("```") {
        let after = rest.get(pos + 3..)?;
        let nl = after.find('\n')?;
        let tag = after.get(..nl)?.trim().to_ascii_lowercase();
        let lang_end = nl + 1;
        if tag == "zig" {
            let body = after.get(lang_end..)?;
            if let Some(end) = body.find("```") {
                let code = body.get(..end)?.trim();
                if !code.is_empty() {
                    return Some(code.to_string());
                }
            }
            return None;
        }
        rest = after.get(lang_end..)?;
    }
    None
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack.get(start..).and_then(|s| s.find(needle)) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0
            || haystack
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        let after_ok = end == haystack.len()
            || haystack
                .get(end..)
                .and_then(|s| s.chars().next())
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if before_ok && after_ok {
            return true;
        }
        start = end;
    }
    false
}

/// Statically audit Zig code for panic/undefined traps, hidden global allocators,
/// missing `defer`/`errdefer`, banned `@cImport` C functions, and hardcoded secrets.
#[must_use]
pub fn static_zig_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    if code.contains("@panic(") {
        issues.push("Banned `@panic(`; return an explicit error union (`!T`) instead.".to_string());
    }
    if code.contains("catch unreachable") {
        issues.push(
            "Banned `catch unreachable` (equivalent to `.unwrap()`); propagate with `try` or handle with `catch |err|`.".to_string(),
        );
    } else if contains_word(code, "unreachable")
        && !code.contains("SAFETY:")
        && !code.contains("invariant:")
    {
        issues.push(
            "Found `unreachable` without a `// SAFETY:` or `// invariant:` explanation.".to_string(),
        );
    }
    let has_main = code.contains("pub fn main(") || code.contains("fn main(");
    if !has_main
        && (code.contains("std.heap.page_allocator")
            || code.contains("GeneralPurposeAllocator"))
    {
        issues.push(
            "Library code should accept `allocator: std.mem.Allocator` explicitly instead of creating `page_allocator` or `GeneralPurposeAllocator`.".to_string(),
        );
    }
    let has_alloc_call = code.contains(".alloc(")
        || code.contains(".create(")
        || code.contains(".dupe(")
        || code.contains(".dupeZ(");
    if has_alloc_call && !code.contains("defer ") && !code.contains("errdefer ") {
        issues.push(
            "Allocation detected without `defer` or `errdefer` cleanup.".to_string(),
        );
    }
    let banned_c = ["c.gets(", "c.strcpy(", "c.strcat(", "c.sprintf(", "c.malloc(", "c.free("];
    for pat in banned_c {
        if contains_word(code, pat.trim_end_matches('(')) && code.contains(pat) {
            issues.push(format!(
                "Banned legacy C call `{pat}` inside Zig; use `std.mem.Allocator` and Zig slices."
            ));
        }
    }
    if (code.contains("1099511628211") || code.contains("14695981039346656037"))
        && code.contains("*=")
    {
        issues.push(
            "FNV-1a hash uses trapping `*=`; Zig ReleaseSafe panics on overflow. Use wrapping `*%=` instead.".to_string(),
        );
    }
    if crate::systems::contains_secret_pattern(code) {
        issues.push("Possible hardcoded secret/token detected in Zig snippet.".to_string());
    }
    issues
}

/// Format static audit and `zig` compiler/test diagnostics for repair prompts.
#[must_use]
pub fn format_zig_feedback(result: &ZigCheckResult) -> String {
    if result.is_clean() {
        return if result.ran_tests {
            "[zig-verify: PASS (zig test + leak check)]".to_string()
        } else {
            "[zig-verify: PASS (ReleaseSafe)]".to_string()
        };
    }
    let mut out = String::from("[zig-verify: FAIL]");
    if !result.static_issues.is_empty() {
        out.push_str("\nStatic safety violations:");
        for issue in &result.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    let stderr = result.compiler_stderr.trim();
    if !stderr.is_empty() {
        out.push_str("\nCompiler/Test diagnostics:\n");
        let clipped: String = stderr.chars().take(1800).collect();
        out.push_str(&clipped);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_zig_block() {
        let txt = "Here:\n```zig\npub fn add(a: i32, b: i32) i32 { return a + b; }\n```\nDone.";
        assert_eq!(
            extract_zig_block(txt).as_deref(),
            Some("pub fn add(a: i32, b: i32) i32 { return a + b; }")
        );
    }

    #[test]
    fn catches_zig_traps() {
        let bad = r#"
const std = @import("std");
pub fn bad() void {
    const alloc = std.heap.page_allocator;
    const buf = alloc.alloc(u8, 16) catch unreachable;
    _ = buf;
    @panic("boom");
}
"#;
        let issues = static_zig_audit(bad);
        assert!(issues.iter().any(|i| i.contains("@panic(")));
        assert!(issues.iter().any(|i| i.contains("catch unreachable")));
        assert!(issues.iter().any(|i| i.contains("page_allocator")));
        assert!(issues.iter().any(|i| i.contains("errdefer")));
    }

    #[test]
    fn clean_zig_passes_static_audit() {
        let good = r#"
const std = @import("std");
pub fn dup(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    const copy = try allocator.dupe(u8, src);
    errdefer allocator.free(copy);
    return copy;
}
"#;
        assert_eq!(static_zig_audit(good), Vec::<String>::new());
    }
}
