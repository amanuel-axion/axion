//! Pure-Rust static safety, coroutine, security, and delimiter auditor for Kotlin 2.0+.

/// Result of verifying a Kotlin 2.0+ snippet via static audit and optional `kotlinc` check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KtCheckResult {
    /// True when static checks (and `kotlinc`, if installed) succeeded.
    pub passed: bool,
    /// True when a local `kotlinc` binary was invoked.
    pub used_kotlinc: bool,
    /// True when runtime checks executed.
    pub ran_tests: bool,
    /// Static null-safety, coroutine, security, or syntax findings.
    pub static_issues: Vec<String>,
    /// Compiler or runtime diagnostics (empty on clean pass).
    pub diagnostics: String,
}

impl KtCheckResult {
    /// Returns true if both static checks and compiler checks passed cleanly.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extracts the first fenced ```` ```kotlin ```` or ```` ```kt ```` code block from `text`.
#[must_use]
pub fn extract_kt_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            if let Some(rest) = trimmed.strip_prefix("```") {
                let lang = rest.trim().to_ascii_lowercase();
                if lang == "kotlin" || lang == "kt" {
                    in_block = true;
                }
            }
        } else if trimmed.starts_with("```") {
            return Some(buf);
        } else {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    None
}

/// Strips Kotlin `//` line comments, nested `/* ... */` block comments, and `"..."` / `"""..."""`
/// string bodies while preserving newlines so line numbers stay aligned.
#[must_use]
pub fn strip_kt_comments_and_strings(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut block_depth = 0usize;
    let mut in_line_comment = false;
    let mut in_string = false;
    let mut in_raw_string = false;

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

        if block_depth > 0 {
            if b == b'/' && next == Some(b'*') {
                block_depth += 1;
                i += 2;
                continue;
            }
            if b == b'*' && next == Some(b'/') {
                block_depth -= 1;
                i += 2;
                continue;
            }
            if b == b'\n' {
                out.push('\n');
            }
            i += 1;
            continue;
        }

        if in_raw_string {
            if bytes.get(i..i + 3) == Some(b"\"\"\"") {
                in_raw_string = false;
                out.push_str("\"\"\"");
                i += 3;
                continue;
            }
            if b == b'\n' {
                out.push('\n');
            }
            i += 1;
            continue;
        }

        if in_string {
            if b == b'\\' && next.is_some() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
                out.push('"');
            } else if b == b'\n' {
                out.push('\n');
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
            block_depth = 1;
            i += 2;
            continue;
        }
        if bytes.get(i..i + 3) == Some(b"\"\"\"") {
            in_raw_string = true;
            out.push_str("\"\"\"");
            i += 3;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }

        if let Some(ch) = code[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn check_balanced_delimiters(stripped: &str, issues: &mut Vec<String>) {
    let mut stack: Vec<(char, usize)> = Vec::new();
    for (idx, line) in stripped.lines().enumerate() {
        let lineno = idx + 1;
        for ch in line.chars() {
            match ch {
                '{' | '(' | '[' => stack.push((ch, lineno)),
                '}' | ')' | ']' => {
                    let expected = match ch {
                        '}' => '{',
                        ')' => '(',
                        _ => '[',
                    };
                    match stack.pop() {
                        Some((open, _)) if open == expected => {}
                        Some((open, open_line)) => {
                            issues.push(format!(
                                "syntax: mismatched delimiter `{ch}` on line {lineno} (expected closing match for `{open}` from line {open_line})"
                            ));
                            return;
                        }
                        None => {
                            issues.push(format!(
                                "syntax: unexpected closing delimiter `{ch}` on line {lineno}"
                            ));
                            return;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some((open, open_line)) = stack.last() {
        issues.push(format!(
            "syntax: unclosed delimiter `{open}` opened on line {open_line}"
        ));
    }
}

fn check_swallowed_cancellation(stripped: &str, issues: &mut Vec<String>) {
    let lines: Vec<&str> = stripped.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        if line.contains("catch") && line.contains("CancellationException") {
            let mut body = String::new();
            let mut depth = 0i32;
            let mut saw_brace = false;
            for (offset, scan) in lines.iter().skip(idx).take(12).enumerate() {
                let slice = if offset == 0 {
                    scan.find("CancellationException")
                        .map_or(*scan, |pos| &scan[pos..])
                } else {
                    *scan
                };
                body.push_str(slice);
                body.push('\n');
                for ch in slice.chars() {
                    if ch == '{' {
                        depth += 1;
                        saw_brace = true;
                    } else if ch == '}' {
                        depth -= 1;
                    }
                }
                if saw_brace && depth <= 0 {
                    break;
                }
            }
            if !body.contains("throw ") {
                issues.push(format!(
                    "line {}: `catch (CancellationException)` swallows coroutine cancellation without rethrowing (`throw e`)",
                    idx + 1
                ));
            }
        }
    }
}

fn has_hardcoded_secret(raw_line: &str) -> bool {
    let lower = raw_line.to_ascii_lowercase();
    let trimmed = lower.trim();
    if trimmed.starts_with("//") {
        return false;
    }
    let has_key = lower.contains("apikey")
        || lower.contains("api_key")
        || lower.contains("secret")
        || lower.contains("password")
        || lower.contains("auth_token");
    if !has_key {
        return false;
    }
    // Flag assignment to a non-empty quoted literal
    if let Some(eq_pos) = raw_line.find('=') {
        let rhs = raw_line[eq_pos + 1..].trim();
        if let Some(rest) = rhs.strip_prefix('"') {
            if let Some(end) = rest.find('"') {
                return end >= 6;
            }
        }
    }
    false
}

/// Runs pure-Rust Kotlin 2.0+ null-safety, coroutine, security, and delimiter checks on `code`.
#[must_use]
pub fn static_kt_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let stripped = strip_kt_comments_and_strings(code);
    let raw_lines: Vec<&str> = code.lines().collect();

    check_balanced_delimiters(&stripped, &mut issues);

    for (idx, line) in stripped.lines().enumerate() {
        let lineno = idx + 1;
        let raw = raw_lines.get(idx).copied().unwrap_or("");

        if line.contains("!!") {
            issues.push(format!(
                "line {lineno}: banned non-null assertion `!!`; use safe call `?.`, Elvis `?:`, or `?.let {{ ... }}`"
            ));
        }
        if line.contains("GlobalScope.launch") || line.contains("GlobalScope.async") {
            issues.push(format!(
                "line {lineno}: banned `GlobalScope`; use structured `CoroutineScope` / `viewModelScope` / `coroutineScope {{ ... }}`"
            ));
        }
        if line.contains("Runtime.getRuntime().exec(") {
            issues.push(format!(
                "line {lineno}: banned `Runtime.getRuntime().exec(` (command injection risk); pass explicit arg arrays or avoid shell exec"
            ));
        }
        if has_hardcoded_secret(raw) {
            issues.push(format!(
                "line {lineno}: possible hardcoded secret literal; load secrets from secure env/keystore"
            ));
        }
    }

    check_swallowed_cancellation(&stripped, &mut issues);
    issues
}

/// Formats a `KtCheckResult` into a single status header plus optional diagnostics.
#[must_use]
pub fn format_kt_feedback(res: &KtCheckResult) -> String {
    if res.is_clean() {
        let mode = if res.used_kotlinc {
            "kotlinc -Werror -nowarn"
        } else {
            "static-only; kotlinc not installed"
        };
        return format!("[kt-verify: PASS ({mode})]");
    }

    let mut out = String::from("[kt-verify: FAIL]\n");
    for issue in &res.static_issues {
        out.push_str("- ");
        out.push_str(issue);
        out.push('\n');
    }
    if !res.diagnostics.trim().is_empty() {
        out.push_str(res.diagnostics.trim());
        out.push('\n');
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_kotlin2_sealed_and_coroutine_pass() {
        let code = r#"
import kotlinx.coroutines.CancellationException

sealed interface LoadResult<out T> {
    data class Ok<T>(val value: T) : LoadResult<T>
    data class Err(val message: String) : LoadResult<Nothing>
}

suspend fun safeRun(block: suspend () -> Int): LoadResult<Int> =
    try {
        LoadResult.Ok(block())
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        LoadResult.Err(e.message ?: "unknown")
    }
"#;
        assert_eq!(static_kt_audit(code), Vec::<String>::new());
    }

    #[test]
    fn catches_double_bang_global_scope_exec_and_swallowed_cancellation() {
        let bad = r#"
fun bad(name: String?) {
    val len = name!!.length
    GlobalScope.launch { println(len) }
    Runtime.getRuntime().exec("sh -c ls")
    val apiKey = "super_secret_12345"
    try {
        println(apiKey)
    } catch (e: CancellationException) {
        println("ignored")
    }
}
"#;
        let issues = static_kt_audit(bad);
        assert!(issues.iter().any(|i| i.contains("`!!`")));
        assert!(issues.iter().any(|i| i.contains("GlobalScope")));
        assert!(issues.iter().any(|i| i.contains("Runtime.getRuntime().exec")));
        assert!(issues.iter().any(|i| i.contains("hardcoded secret")));
        assert!(issues.iter().any(|i| i.contains("CancellationException")));
    }

    #[test]
    fn ignores_comments_and_strings_and_catches_unclosed_brace() {
        let commented = r#"
// name!!.length GlobalScope.launch Runtime.getRuntime().exec("x")
val s = "not !! a trap"
val raw = """
also !! safe
"""
"#;
        assert_eq!(static_kt_audit(commented), Vec::<String>::new());

        let broken = "fun f() {\n    val x = 1\n";
        assert!(
            static_kt_audit(broken)
                .iter()
                .any(|i| i.contains("unclosed delimiter"))
        );
    }
}
