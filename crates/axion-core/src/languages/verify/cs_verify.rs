//! Pure-Rust static safety, async deadlock, nullability, security, and delimiter
//! auditor for C# (.NET 8/9).

/// Result of verifying a C# snippet via static audit and optional `dotnet build`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsCheckResult {
    /// True when static checks (and `dotnet build`, if installed) succeeded.
    pub passed: bool,
    /// True when a local `dotnet` SDK was invoked.
    pub used_dotnet: bool,
    /// True when runtime assertions executed via `dotnet run`.
    pub ran_tests: bool,
    /// Static safety, async-deadlock, nullability, security, or syntax findings.
    pub static_issues: Vec<String>,
    /// Compiler or runtime diagnostics (empty on clean pass).
    pub diagnostics: String,
}

impl CsCheckResult {
    /// Returns true if both static checks and compiler/runtime checks passed cleanly.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extracts the first fenced ```` ```csharp ```` or ```` ```cs ```` code block from `text`.
#[must_use]
pub fn extract_cs_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            if let Some(rest) = trimmed.strip_prefix("```") {
                let lang = rest.trim().to_ascii_lowercase();
                if lang == "csharp" || lang == "cs" || lang == "c#" {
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

/// Strips C# `//` line comments, `/* ... */` block comments, and `"..."` / `"""..."""`
/// string bodies while preserving newlines so line numbers stay aligned.
#[must_use]
pub fn strip_cs_comments_and_strings(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut in_block = false;
    let mut in_line = false;
    let mut in_string = false;
    let mut in_raw_string = false;

    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();

        if in_line {
            if b == b'\n' {
                in_line = false;
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if in_block {
            if b == b'*' && next == Some(b'/') {
                in_block = false;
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
            in_line = true;
            i += 2;
            continue;
        }
        if b == b'/' && next == Some(b'*') {
            in_block = true;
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

const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_dot_result(line: &str) -> bool {
    let bytes = line.as_bytes();
    let needle = ".Result";
    let mut start = 0;
    while let Some(rel) = line[start..].find(needle) {
        let pos = start + rel;
        let after = pos + needle.len();
        if after == bytes.len() || !is_ident_byte(bytes[after]) {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn has_sql_interpolation(raw_line: &str) -> bool {
    let trimmed = raw_line.trim();
    if trimmed.starts_with("//") {
        return false;
    }
    let upper = raw_line.to_ascii_uppercase();
    let has_sql = upper.contains("$\"SELECT ")
        || upper.contains("$\"INSERT ")
        || upper.contains("$\"UPDATE ")
        || upper.contains("$\"DELETE ");
    has_sql && raw_line.contains('{')
}

fn has_hardcoded_secret(raw_line: &str) -> bool {
    let lower = raw_line.to_ascii_lowercase();
    if lower.trim().starts_with("//") {
        return false;
    }
    let has_key = lower.contains("apikey")
        || lower.contains("api_key")
        || lower.contains("password")
        || lower.contains("secret")
        || lower.contains("connectionstring");
    if !has_key {
        return false;
    }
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
                                "syntax: mismatched delimiter `{ch}` on line {lineno} (expected match for `{open}` from line {open_line})"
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

/// Runs pure-Rust C# (.NET 8/9) async-deadlock, nullability, unsafe, security, and delimiter checks.
#[must_use]
pub fn static_cs_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let stripped = strip_cs_comments_and_strings(code);
    let raw_lines: Vec<&str> = code.lines().collect();
    let stripped_lines: Vec<&str> = stripped.lines().collect();

    check_balanced_delimiters(&stripped, &mut issues);

    for (idx, line) in stripped_lines.iter().enumerate() {
        let lineno = idx + 1;
        let raw = raw_lines.get(idx).copied().unwrap_or("");
        let has_safety_comment = raw.contains("// SAFETY:");

        if has_dot_result(line) || line.contains(".Wait(") {
            issues.push(format!(
                "line {lineno}: banned sync-over-async `.Result`/`.Wait()` (deadlock/ThreadPool starvation risk); use `await`"
            ));
        }
        if line.contains("async void ") && !line.contains("EventArgs") && !line.contains("object? sender") {
            issues.push(format!(
                "line {lineno}: banned `async void` outside event handlers; return `Task` or `ValueTask`"
            ));
        }
        if line.contains("!.") {
            issues.push(format!(
                "line {lineno}: banned null-forgiving operator `!.`; guard for null explicitly with `is {{}}` or `ArgumentNullException.ThrowIfNull`"
            ));
        }
        if line.contains("unsafe {") || line.trim() == "unsafe" {
            let next_has_fixed = stripped_lines
                .get(idx + 1)
                .is_some_and(|n| n.contains("fixed ("));
            if !has_safety_comment && !line.contains("fixed (") && !next_has_fixed {
                issues.push(format!(
                    "line {lineno}: `unsafe` block requires `fixed (` pinning or a `// SAFETY:` justification comment"
                ));
            }
        }
        if line.contains("BinaryFormatter") {
            issues.push(format!(
                "line {lineno}: banned `BinaryFormatter` (deprecated RCE vulnerability); use `System.Text.Json`"
            ));
        }
        if has_sql_interpolation(raw) {
            issues.push(format!(
                "line {lineno}: SQL string interpolation detected; use parameterized commands"
            ));
        }
        if has_hardcoded_secret(raw) {
            issues.push(format!(
                "line {lineno}: possible hardcoded secret literal; load secrets from configuration/env"
            ));
        }
    }

    issues
}

/// Formats a `CsCheckResult` into a status header plus optional diagnostics.
#[must_use]
pub fn format_cs_feedback(res: &CsCheckResult) -> String {
    if res.is_clean() {
        let mode = if res.used_dotnet && res.ran_tests {
            "dotnet build + run"
        } else if res.used_dotnet {
            "dotnet build -TreatWarningsAsErrors"
        } else {
            "static-only; dotnet not installed"
        };
        return format!("[cs-verify: PASS ({mode})]");
    }

    let mut out = String::from("[cs-verify: FAIL]\n");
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
    fn clean_csharp_span_and_record_pass() {
        let code = r"
public readonly record struct TokenCount(int Value);

public static class Slicer {
    public static ReadOnlySpan<char> TrimSlice(ReadOnlySpan<char> input) =>
        input.Trim();
}
";
        assert_eq!(static_cs_audit(code), Vec::<String>::new());
    }

    #[test]
    fn catches_deadlock_async_void_null_forgiving_unsafe_and_security() {
        let bad = r#"
class Bad {
    async void Fire() {
        var r = Task.FromResult(1).Result;
        var len = GetText()!.Length;
        var bf = new BinaryFormatter();
        var sql = $"SELECT * FROM users WHERE name = '{r}'";
        var apiKey = "super_secret_12345";
        unsafe {
            Console.WriteLine(len + sql.Length + apiKey.Length);
        }
    }
}
"#;
        let issues = static_cs_audit(bad);
        assert!(issues.iter().any(|i| i.contains(".Result")));
        assert!(issues.iter().any(|i| i.contains("async void")));
        assert!(issues.iter().any(|i| i.contains("null-forgiving")));
        assert!(issues.iter().any(|i| i.contains("BinaryFormatter")));
        assert!(issues.iter().any(|i| i.contains("SQL string interpolation")));
        assert!(issues.iter().any(|i| i.contains("hardcoded secret")));
        assert!(issues.iter().any(|i| i.contains("`unsafe` block")));
    }

    #[test]
    fn allows_documented_unsafe_and_ignores_comments() {
        let ok = r"
// Task.FromResult(1).Result BinaryFormatter
unsafe { // SAFETY: pointer validated non-null with bounded len
    int x = 1;
}
";
        assert_eq!(static_cs_audit(ok), Vec::<String>::new());
    }
}
