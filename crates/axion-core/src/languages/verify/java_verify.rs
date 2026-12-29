//! Pure-Rust static safety, Project Loom concurrency, security, performance, and delimiter
//! auditor for Java 21+.

/// Result of verifying a Java 21+ snippet via static audit and optional `javac`/`java -ea` run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JavaCheckResult {
    /// True when static checks (and `javac`/`java -ea`, if installed) succeeded.
    pub passed: bool,
    /// True when a local `javac` binary was invoked.
    pub used_javac: bool,
    /// True when runtime assertions executed via `java -ea`.
    pub ran_tests: bool,
    /// Static safety, concurrency, security, or syntax findings.
    pub static_issues: Vec<String>,
    /// Compiler or runtime diagnostics (empty on clean pass).
    pub diagnostics: String,
}

impl JavaCheckResult {
    /// Returns true if both static checks and compiler/runtime checks passed cleanly.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extracts the first fenced ```` ```java ```` code block from `text`.
#[must_use]
pub fn extract_java_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            if let Some(rest) = trimmed.strip_prefix("```") {
                let lang = rest.trim().to_ascii_lowercase();
                if lang == "java" {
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

/// Strips Java `//` line comments, `/* ... */` block comments, and `"..."` / `"""..."""`
/// string bodies while preserving newlines so line numbers stay aligned.
#[must_use]
pub fn strip_java_comments_and_strings(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut in_block = false;
    let mut in_line = false;
    let mut in_string = false;
    let mut in_text_block = false;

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
        if in_text_block {
            if bytes.get(i..i + 3) == Some(b"\"\"\"") {
                in_text_block = false;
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
            in_text_block = true;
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

fn has_sql_string_concat(raw_line: &str) -> bool {
    let trimmed = raw_line.trim();
    if trimmed.starts_with("//") {
        return false;
    }
    let upper = raw_line.to_ascii_uppercase();
    let has_sql = upper.contains("\"SELECT ")
        || upper.contains("\"INSERT ")
        || upper.contains("\"UPDATE ")
        || upper.contains("\"DELETE ");
    has_sql && raw_line.contains("\" +")
}

fn check_empty_catch(stripped: &str, issues: &mut Vec<String>) {
    let lines: Vec<&str> = stripped.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        if let Some(pos) = line.find("catch") {
            let tail = &line[pos..];
            if let Some(open_rel) = tail.find('{') {
                let after_open = &tail[open_rel + 1..];
                if let Some(close_rel) = after_open.find('}') {
                    if after_open[..close_rel].trim().is_empty() {
                        issues.push(format!(
                            "line {}: empty `catch {{}}` block silently swallows errors",
                            idx + 1
                        ));
                    }
                } else if let Some(next_line) = lines.get(idx + 1) {
                    if after_open.trim().is_empty() && next_line.trim() == "}" {
                        issues.push(format!(
                            "line {}: empty `catch {{}}` block silently swallows errors",
                            idx + 1
                        ));
                    }
                }
            }
        }
    }
}

fn check_sync_blocking(stripped: &str, issues: &mut Vec<String>) {
    let lines: Vec<&str> = stripped.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        if line.contains("synchronized") && line.contains('{') {
            let start_slice = line.find("synchronized").map_or(*line, |p| &line[p..]);
            let mut depth = 0i32;
            let mut saw_brace = false;
            for (offset, scan) in lines.iter().skip(idx).take(16).enumerate() {
                let slice = if offset == 0 { start_slice } else { *scan };
                if slice.contains("Thread.sleep(")
                    || slice.contains("Files.read")
                    || slice.contains("DriverManager.getConnection")
                {
                    issues.push(format!(
                        "line {}: blocking I/O or sleep inside `synchronized` block (pins virtual threads / risks deadlock)",
                        idx + offset + 1
                    ));
                    break;
                }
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
        }
    }
}

fn check_loop_string_concat(stripped: &str, issues: &mut Vec<String>) {
    let lines: Vec<&str> = stripped.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.starts_with("for ") || t.starts_with("for(") || t.starts_with("while ") || t.starts_with("while(") {
            let mut depth = 0i32;
            let mut saw_brace = false;
            for (offset, scan) in lines.iter().skip(idx).take(12).enumerate() {
                if offset > 0 && scan.contains("+=") && scan.contains("\"\"") {
                    issues.push(format!(
                        "line {}: `String` concatenation with `+=` inside loop; use `StringBuilder`",
                        idx + offset + 1
                    ));
                    break;
                }
                for ch in scan.chars() {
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
        }
    }
}

/// Runs pure-Rust Java 21+ safety, Project Loom, security, performance, and delimiter checks.
#[must_use]
pub fn static_java_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let stripped = strip_java_comments_and_strings(code);
    let raw_lines: Vec<&str> = code.lines().collect();

    check_balanced_delimiters(&stripped, &mut issues);

    for (idx, line) in stripped.lines().enumerate() {
        let lineno = idx + 1;
        let raw = raw_lines.get(idx).copied().unwrap_or("");

        if line.contains("new Thread(") {
            issues.push(format!(
                "line {lineno}: banned raw `new Thread(`; use `Executors.newVirtualThreadPerTaskExecutor()`"
            ));
        }
        if line.contains("Runtime.getRuntime().exec(") {
            issues.push(format!(
                "line {lineno}: banned `Runtime.getRuntime().exec(` (command injection risk); use `ProcessBuilder` with explicit arg list"
            ));
        }
        if line.contains("return null;") {
            issues.push(format!(
                "line {lineno}: banned `return null;`; return `Optional<T>` (`Optional.empty()`)"
            ));
        }
        if has_sql_string_concat(raw) {
            issues.push(format!(
                "line {lineno}: SQL string concatenation detected; use `PreparedStatement` with `?` placeholders"
            ));
        }
    }

    check_empty_catch(&stripped, &mut issues);
    check_sync_blocking(&stripped, &mut issues);
    check_loop_string_concat(&stripped, &mut issues);
    issues
}

/// Extracts the primary class/record/interface name to choose `<Name>.java`.
#[must_use]
pub fn detect_java_class_name(code: &str) -> Option<String> {
    for line in code.lines() {
        let trimmed = line.trim();
        for kw in ["public class ", "public record ", "public final class ", "class "] {
            if let Some(rest) = trimmed.strip_prefix(kw) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    return Some(name);
                }
            }
        }
    }
    None
}

/// Formats a `JavaCheckResult` into a status header plus optional diagnostics.
#[must_use]
pub fn format_java_feedback(res: &JavaCheckResult) -> String {
    if res.is_clean() {
        let mode = if res.used_javac && res.ran_tests {
            "javac -Xlint:all -Werror + java -ea"
        } else if res.used_javac {
            "javac -Xlint:all -Werror"
        } else {
            "static-only; javac not installed"
        };
        return format!("[java-verify: PASS ({mode})]");
    }

    let mut out = String::from("[java-verify: FAIL]\n");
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
    fn clean_java21_record_and_virtual_threads_pass() {
        let code = r#"
import java.util.Optional;
import java.util.concurrent.Executors;

public record User(String id, String name) {}

public final class Service {
    public Optional<User> find(String id) {
        return id.isBlank() ? Optional.empty() : Optional.of(new User(id, "ok"));
    }

    public void runTask(Runnable r) {
        try (var exec = Executors.newVirtualThreadPerTaskExecutor()) {
            exec.submit(r);
        }
    }
}
"#;
        assert_eq!(static_java_audit(code), Vec::<String>::new());
    }

    #[test]
    fn catches_legacy_thread_empty_catch_null_sql_exec_and_sync_sleep() {
        let bad = r#"
class Bad {
    synchronized void work(String user) {
        new Thread(() -> {}).start();
        String sql = "SELECT * FROM users WHERE name = '" + user + "'";
        try {
            Thread.sleep(10);
            Runtime.getRuntime().exec(sql);
        } catch (Exception e) {}
    }
    String get() {
        return null;
    }
}
"#;
        let issues = static_java_audit(bad);
        assert!(issues.iter().any(|i| i.contains("new Thread(")));
        assert!(issues.iter().any(|i| i.contains("SQL string concatenation")));
        assert!(issues.iter().any(|i| i.contains("Runtime.getRuntime().exec(")));
        assert!(issues.iter().any(|i| i.contains("empty `catch {}`")));
        assert!(issues.iter().any(|i| i.contains("return null;")));
        assert!(issues.iter().any(|i| i.contains("synchronized")));
    }

    #[test]
    fn detects_public_class_name_and_catches_unclosed_brace() {
        let code = "public class Main {\n    public static void main(String[] args) {}\n";
        assert_eq!(detect_java_class_name(code), Some("Main".to_string()));
        assert!(
            static_java_audit(code)
                .iter()
                .any(|i| i.contains("unclosed delimiter"))
        );
    }
}
