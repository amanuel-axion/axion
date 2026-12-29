//! Pure-Rust static safety, ARC retain-cycle, concurrency, and delimiter auditor for Swift 6.

/// Result of verifying a Swift 6 snippet via static audit and optional `swiftc` type-check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwiftCheckResult {
    /// True when static checks (and `swiftc`, if installed) succeeded.
    pub passed: bool,
    /// True when the local `swiftc` binary was invoked.
    pub used_swiftc: bool,
    /// True when runtime assertions were executed via `swift`.
    pub ran_tests: bool,
    /// Static safety, retain-cycle, or concurrency findings.
    pub static_issues: Vec<String>,
    /// Compiler or runtime diagnostics (empty on clean pass).
    pub diagnostics: String,
}

impl SwiftCheckResult {
    /// Returns true if both static checks and compiler/runtime checks passed cleanly.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extracts the first fenced ```` ```swift ```` code block from `text`.
#[must_use]
pub fn extract_swift_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            if let Some(rest) = trimmed.strip_prefix("```") {
                let lang = rest.trim().to_ascii_lowercase();
                if lang == "swift" {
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

/// Strips Swift `//` line comments, nested `/* ... */` block comments, and `"..."` string bodies
/// while preserving newlines so line-based checks stay aligned.
#[must_use]
pub fn strip_swift_comments_and_strings(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut block_depth = 0usize;
    let mut in_line_comment = false;
    let mut in_string = false;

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

fn has_word_bang(line: &str, keyword: &str) -> bool {
    let bytes = line.as_bytes();
    let kbytes = keyword.as_bytes();
    let mut start = 0;
    while let Some(rel) = line[start..].find(keyword) {
        let pos = start + rel;
        let before_ok = pos == 0 || !is_ident_byte(bytes[pos - 1]);
        let after_pos = pos + kbytes.len();
        if before_ok && bytes.get(after_pos) == Some(&b'!') {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn has_postfix_force_unwrap(line: &str) -> bool {
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b != b'!' {
            continue;
        }
        // Ignore != and !== operators
        if bytes.get(i + 1) == Some(&b'=') {
            continue;
        }
        if i == 0 {
            continue;
        }
        let prev = bytes[i - 1];
        // Ignore prefix negation after whitespace or operator/delimiter
        if !(is_ident_byte(prev) || prev == b')' || prev == b']' || prev == b'?') {
            continue;
        }
        // Skip `try!` and `as!` (reported separately with targeted guidance)
        if i >= 3 && &bytes[i - 3..i] == b"try" {
            let before_ok = i == 3 || !is_ident_byte(bytes[i - 4]);
            if before_ok {
                continue;
            }
        }
        if i >= 2 && &bytes[i - 2..i] == b"as" {
            let before_ok = i == 2 || !is_ident_byte(bytes[i - 3]);
            if before_ok {
                continue;
            }
        }
        // Ignore String! / Int! implicitly unwrapped optional only if user explicitly wrote it—still flag!
        return true;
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

fn check_closure_retain_cycles(stripped: &str, issues: &mut Vec<String>) {
    // Heuristic: scan lines inside `{ ... in ... }` closures that reference `self.`
    // without `[weak self]` or `[unowned self]` on the closure header.
    let lines: Vec<&str> = stripped.lines().collect();
    let mut in_type_body_only = false;
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("struct ") || trimmed.starts_with("enum ") {
            in_type_body_only = true;
        } else if trimmed.starts_with("class ") || trimmed.starts_with("actor ") {
            in_type_body_only = false;
        }

        if in_type_body_only {
            continue;
        }

        // Detect closure header line: contains `{` followed by `in` (or `[` capture list)
        if let Some(brace_pos) = line.find('{') {
            let after = &line[brace_pos + 1..];
            let looks_like_closure = after.contains(" in") || after.trim_end().ends_with("in");
            let has_capture_guard =
                after.contains("[weak self]") || after.contains("[unowned self]");
            if looks_like_closure && !has_capture_guard {
                // Check this line and up to 12 following lines up to closing `}`
                let mut depth = 0i32;
                let mut found_self_dot = false;
                for scan in lines.iter().skip(idx).take(13) {
                    if scan.contains("self.") {
                        found_self_dot = true;
                        break;
                    }
                    for c in scan.chars() {
                        if c == '{' {
                            depth += 1;
                        } else if c == '}' {
                            depth -= 1;
                        }
                    }
                    if depth <= 0 {
                        break;
                    }
                }
                if found_self_dot {
                    issues.push(format!(
                        "line {}: closure captures `self.` without `[weak self]` or `[unowned self]` (potential ARC retain cycle)",
                        idx + 1
                    ));
                }
            }
        }
    }
}

/// Runs pure-Rust Swift 6 safety, retain-cycle, concurrency, and delimiter checks on `code`.
#[must_use]
pub fn static_swift_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let stripped = strip_swift_comments_and_strings(code);
    let raw_lines: Vec<&str> = code.lines().collect();

    check_balanced_delimiters(&stripped, &mut issues);

    for (idx, line) in stripped.lines().enumerate() {
        let lineno = idx + 1;
        let raw = raw_lines.get(idx).copied().unwrap_or("");
        let has_justification = raw.contains("//");

        if has_word_bang(line, "try") {
            issues.push(format!(
                "line {lineno}: banned `try!` force-try; use `do {{ try ... }} catch` or `try?` with `guard let`"
            ));
        }
        if has_word_bang(line, "as") {
            issues.push(format!(
                "line {lineno}: banned `as!` force-cast; use conditional cast `as?` with `guard let`/`if let`"
            ));
        }
        if line.contains("fatalError(") && !has_justification {
            issues.push(format!(
                "line {lineno}: `fatalError(` without an inline `//` justification comment"
            ));
        }
        if has_postfix_force_unwrap(line) {
            issues.push(format!(
                "line {lineno}: banned force-unwrap `!`; use `guard let`, `if let`, or nil-coalescing `??`"
            ));
        }
        if line.contains("@unchecked Sendable") && !has_justification {
            issues.push(format!(
                "line {lineno}: `@unchecked Sendable` requires a `// SAFETY:` justification comment (prefer `actor` or immutable `Sendable` struct)"
            ));
        }
        if line.contains("nonisolated(unsafe)") && !has_justification {
            issues.push(format!(
                "line {lineno}: `nonisolated(unsafe)` requires a `// SAFETY:` justification comment"
            ));
        }
    }

    check_closure_retain_cycles(&stripped, &mut issues);
    issues
}

/// Formats a `SwiftCheckResult` into a single status header plus optional diagnostics.
#[must_use]
pub fn format_swift_feedback(res: &SwiftCheckResult) -> String {
    if res.is_clean() {
        let mode = if res.used_swiftc && res.ran_tests {
            "swiftc -strict-concurrency=complete + tests"
        } else if res.used_swiftc {
            "swiftc -strict-concurrency=complete"
        } else {
            "static-only; swiftc not installed"
        };
        return format!("[swift-verify: PASS ({mode})]");
    }

    let mut out = String::from("[swift-verify: FAIL]\n");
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
    fn clean_swift6_actor_and_enum_pass() {
        let code = r"
public enum LoadState<T: Sendable>: Sendable {
    case loading
    case loaded(T)
    case failed(String)
}

public actor Counter {
    private var value: Int = 0

    public func increment() -> Int {
        value += 1
        return value
    }
}
";
        let issues = static_swift_audit(code);
        assert!(issues.is_empty(), "expected clean audit, got: {issues:?}");
    }

    #[test]
    fn catches_force_unwrap_try_as_and_fatal_error() {
        let code = r#"
let x: Int? = 1
let a = x!
let b = try! JSONDecoder().decode(Int.self, from: Data())
let c = anyVal as! String
fatalError("boom")
"#;
        let issues = static_swift_audit(code);
        assert!(issues.iter().any(|i| i.contains("force-unwrap")));
        assert!(issues.iter().any(|i| i.contains("`try!`")));
        assert!(issues.iter().any(|i| i.contains("`as!`")));
        assert!(issues.iter().any(|i| i.contains("`fatalError(`")));
    }

    #[test]
    fn catches_unchecked_sendable_without_safety_comment() {
        let bad = "final class Box: @unchecked Sendable {}\n";
        assert!(
            static_swift_audit(bad)
                .iter()
                .any(|i| i.contains("@unchecked Sendable"))
        );

        let justified = "final class Box: @unchecked Sendable {} // SAFETY: guarded by NSLock\n";
        assert_eq!(static_swift_audit(justified), Vec::<String>::new());
    }

    #[test]
    fn catches_closure_retain_cycle_and_allows_weak_self() {
        let bad = r"
final class Service {
    var count = 0
    func schedule(run: @escaping () -> Void) {
        run { _ in
            self.count += 1
        }
    }
}
";
        assert!(
            static_swift_audit(bad)
                .iter()
                .any(|i| i.contains("ARC retain cycle"))
        );

        let good = r"
final class Service {
    var count = 0
    func schedule(run: @escaping () -> Void) {
        run { [weak self] in
            guard let self else { return }
            self.count += 1
        }
    }
}
";
        assert_eq!(static_swift_audit(good), Vec::<String>::new());
    }

    #[test]
    fn ignores_comments_and_strings_and_catches_unbalanced_braces() {
        let commented = r#"
// x! try! as! fatalError("nope")
let msg = "hello! world"
let neq = (1 != 2)
let neg = !true
"#;
        assert_eq!(static_swift_audit(commented), Vec::<String>::new());

        let broken = "func f() {\n    let x = 1\n";
        assert!(
            static_swift_audit(broken)
                .iter()
                .any(|i| i.contains("unclosed delimiter"))
        );
    }
}
