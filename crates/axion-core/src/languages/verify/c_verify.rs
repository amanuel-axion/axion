//! Static C17 safety auditor and compiler/sanitizer feedback formatter.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of statically auditing, compiling, and optionally ASan+UBSan-running a C snippet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CCheckResult {
    pub passed: bool,
    pub ran_binary: bool,
    pub static_issues: Vec<String>,
    pub compiler_stderr: String,
}

impl CCheckResult {
    /// Returns `true` only if both static audit and compiler/sanitizer checks passed.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first ```` ```c ```` (or ```` ```C ````) fenced code block from model output.
#[must_use]
pub fn extract_c_block(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(pos) = rest.find("```") {
        let after = rest.get(pos + 3..)?;
        let nl = after.find('\n')?;
        let tag = after.get(..nl)?.trim().to_ascii_lowercase();
        let (lang_end, is_c) = (nl + 1, tag == "c" || tag == "c17" || tag == "c11" || tag == "c99");
        if is_c {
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

fn contains_call(code: &str, name: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = code.get(start..).and_then(|s| s.find(name)) {
        let idx = start + rel;
        let prev_ok = idx == 0
            || code
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if prev_ok {
            return true;
        }
        start = idx + name.len();
    }
    false
}

fn has_non_literal_printf(code: &str) -> bool {
    for fn_name in ["printf(", "fprintf("] {
        let mut start = 0;
        while let Some(rel) = code.get(start..).and_then(|s| s.find(fn_name)) {
            let idx = start + rel;
            let prev_ok = idx == 0
                || code
                    .get(..idx)
                    .and_then(|s| s.chars().next_back())
                    .is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_'));
            if prev_ok {
                let args = code.get(idx + fn_name.len()..).unwrap_or("");
                let first_arg = if fn_name == "fprintf(" {
                    args.split(',').nth(1).unwrap_or("").trim_start()
                } else {
                    args.trim_start()
                };
                if !first_arg.is_empty() && !first_arg.starts_with('"') {
                    return true;
                }
            }
            start = idx + fn_name.len();
        }
    }
    false
}

/// Statically audit C code for banned buffer-overflow APIs, missing NULL checks,
/// unsafe `free()`, format-string bugs, `alloca()`, and hardcoded secrets.
#[must_use]
pub fn static_c_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let banned = [
        ("gets(", "Banned unbounded input `gets(`; use `fgets(` with explicit buffer size."),
        ("strcpy(", "Banned unbounded `strcpy(`; use `snprintf(` or bounds-checked `memcpy(`."),
        ("strcat(", "Banned unbounded `strcat(`; use `snprintf(` with remaining capacity."),
        ("sprintf(", "Banned unbounded `sprintf(`; use `snprintf(` with buffer size."),
        ("vsprintf(", "Banned unbounded `vsprintf(`; use `vsnprintf(` with buffer size."),
        ("alloca(", "Banned `alloca(` (unbounded stack growth); use a fixed buffer or checked heap allocation."),
    ];
    for (pat, msg) in banned {
        if contains_call(code, pat) {
            issues.push(msg.to_string());
        }
    }
    if code.contains("scanf(\"%s") || code.contains("scanf( \"%s") {
        issues.push(
            "Unbounded `scanf(\"%s\")`; specify a width limit or use `fgets(`.".to_string(),
        );
    }
    if has_non_literal_printf(code) {
        issues.push(
            "Potential format-string vulnerability: pass a string literal format (e.g. `printf(\"%s\", msg)`).".to_string(),
        );
    }
    let has_alloc = contains_call(code, "malloc(")
        || contains_call(code, "calloc(")
        || contains_call(code, "realloc(");
    if has_alloc && !code.contains("NULL") && !code.contains("== 0") && !code.contains("!= 0") {
        issues.push(
            "Heap allocation (`malloc`/`calloc`/`realloc`) without a visible `NULL` check.".to_string(),
        );
    }
    if contains_call(code, "free(") && !code.contains("= NULL") {
        issues.push(
            "Found `free(` without resetting pointer to `NULL` (`ptr = NULL;`) to guard against use-after-free/double-free.".to_string(),
        );
    }
    if crate::systems::contains_secret_pattern(code) {
        issues.push("Possible hardcoded secret/token detected in C snippet.".to_string());
    }
    issues
}

/// Format static audit and compiler/sanitizer diagnostics for repair prompts.
#[must_use]
pub fn format_c_feedback(result: &CCheckResult) -> String {
    if result.is_clean() {
        return if result.ran_binary {
            "[c-verify: PASS (ASan+UBSan)]".to_string()
        } else {
            "[c-verify: PASS]".to_string()
        };
    }
    let mut out = String::from("[c-verify: FAIL]");
    if !result.static_issues.is_empty() {
        out.push_str("\nStatic safety violations:");
        for issue in &result.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    let stderr = result.compiler_stderr.trim();
    if !stderr.is_empty() {
        out.push_str("\nCompiler/Sanitizer diagnostics:\n");
        let clipped: String = stderr.chars().take(1800).collect();
        out.push_str(&clipped);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_c_block() {
        let txt = "Here:\n```c\nint add(int a, int b) { return a + b; }\n```\nDone.";
        assert_eq!(
            extract_c_block(txt).as_deref(),
            Some("int add(int a, int b) { return a + b; }")
        );
    }

    #[test]
    fn catches_banned_c_traps() {
        let bad = r"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void f(const char *s) {
    char buf[16];
    strcpy(buf, s);
    char *p = malloc(32);
    printf(buf);
    free(p);
}
";
        let issues = static_c_audit(bad);
        assert!(issues.iter().any(|i| i.contains("strcpy(")));
        assert!(issues.iter().any(|i| i.contains("format-string")));
        assert!(issues.iter().any(|i| i.contains("`NULL` check")));
        assert!(issues.iter().any(|i| i.contains("ptr = NULL")));
    }

    #[test]
    fn clean_c_passes_static_audit() {
        let good = r#"
#include <stdio.h>
#include <stdlib.h>
int f(void) {
    char *p = malloc(32);
    if (p == NULL) {
        return -1;
    }
    snprintf(p, 32, "%s", "ok");
    free(p);
    p = NULL;
    return 0;
}
"#;
        assert_eq!(static_c_audit(good), Vec::<String>::new());
    }
}
