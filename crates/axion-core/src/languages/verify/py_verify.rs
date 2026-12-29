//! Static Python 3 safety & idiom auditor and verifier feedback formatter.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of statically auditing, compiling, and optionally running a Python snippet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyCheckResult {
    pub passed: bool,
    pub ran_tests: bool,
    pub static_issues: Vec<String>,
    pub diagnostics: String,
}

impl PyCheckResult {
    /// Returns `true` only if both static audit and Python checks passed.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first ```` ```python ```` or ```` ```py ```` fenced code block.
#[must_use]
pub fn extract_py_block(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(pos) = rest.find("```") {
        let after = rest.get(pos + 3..)?;
        let nl = after.find('\n')?;
        let tag = after.get(..nl)?.trim().to_ascii_lowercase();
        let lang_end = nl + 1;
        if tag == "python" || tag == "py" || tag == "python3" {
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

fn strip_py_comments(code: &str) -> String {
    let mut out = String::with_capacity(code.len());
    for line in code.lines() {
        let mut in_single = false;
        let mut in_double = false;
        let mut escaped = false;
        let mut cut = line.len();
        for (idx, ch) in line.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' && (in_single || in_double) {
                escaped = true;
                continue;
            }
            if ch == '\'' && !in_double {
                in_single = !in_single;
            } else if ch == '"' && !in_single {
                in_double = !in_double;
            } else if ch == '#' && !in_single && !in_double {
                cut = idx;
                break;
            }
        }
        out.push_str(line.get(..cut).unwrap_or(line));
        out.push('\n');
    }
    out
}

fn has_mutable_default_arg(code: &str) -> bool {
    for line in code.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("def ") && !trimmed.starts_with("async def ") {
            continue;
        }
        if trimmed.contains("=[]")
            || trimmed.contains("= []")
            || trimmed.contains("={}")
            || trimmed.contains("= {}")
            || trimmed.contains("=set()")
            || trimmed.contains("= set()")
        {
            return true;
        }
    }
    false
}

/// Statically audit Python code for security traps, mutable defaults, bare `except:`,
/// `== None` / `!= None`, and hardcoded secrets.
fn find_self_recursive_asserts(code: &str) -> Vec<String> {
    let mut findings = Vec::new();
    let mut current_fn: Option<String> = None;
    for raw in code.lines() {
        let trimmed_end = raw.trim_end();
        if trimmed_end.trim().is_empty() {
            continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        let trimmed = trimmed_end.trim_start();
        if indent == 0 {
            if let Some(rest) = trimmed.strip_prefix("def ") {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                current_fn = if name.is_empty() { None } else { Some(name) };
            } else {
                current_fn = None;
            }
            continue;
        }
        if let Some(ref name) = current_fn {
            if trimmed.starts_with("assert ") && trimmed.contains(&format!("{name}(")) {
                findings.push(format!(
                    "Self-recursive `assert` calling `{name}(` inside `def {name}` causes `RecursionError`; move the `assert` to module top level."
                ));
            }
        }
    }
    findings
}

#[must_use]
pub fn static_py_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let stripped = strip_py_comments(code);

    let security_bans = [
        ("eval(", "Banned `eval(` (code injection risk); use `ast.literal_eval(` or explicit parsing."),
        ("exec(", "Banned `exec(` (arbitrary code execution risk)."),
        ("pickle.loads(", "Banned `pickle.loads(` (unsafe deserialization); use `json.loads(`."),
        ("pickle.load(", "Banned `pickle.load(` (unsafe deserialization); use `json.load(`."),
    ];
    for (pat, msg) in security_bans {
        if stripped.contains(pat) {
            issues.push(msg.to_string());
        }
    }
    if stripped.contains("subprocess.") && stripped.contains("shell=True") {
        issues.push(
            "Banned `shell=True` in `subprocess`; pass an argument list with `shell=False`.".to_string(),
        );
    }
    if has_mutable_default_arg(&stripped) {
        issues.push(
            "Mutable default argument detected (`def f(x=[])` / `{}` / `set()`); default to `None` and initialize inside the body.".to_string(),
        );
    }
    if stripped.lines().any(|l| l.trim() == "except:") {
        issues.push(
            "Bare `except:` detected; catch a specific exception (e.g. `except ValueError:`) or `except Exception as exc:`.".to_string(),
        );
    }
    if stripped.contains("== None") || stripped.contains("!= None") {
        issues.push(
            "Use identity checks `is None` / `is not None` instead of `== None` / `!= None`.".to_string(),
        );
    }
    if crate::systems::contains_secret_pattern(code) {
        issues.push("Possible hardcoded secret/token detected in Python snippet.".to_string());
    }
    issues.extend(find_self_recursive_asserts(code));
    issues
}

/// Format static audit and Python compiler/runtime diagnostics for repair prompts.
#[must_use]
pub fn format_py_feedback(result: &PyCheckResult) -> String {
    if result.is_clean() {
        return if result.ran_tests {
            "[py-verify: PASS (py_compile + tests)]".to_string()
        } else {
            "[py-verify: PASS (py_compile)]".to_string()
        };
    }
    let mut out = String::from("[py-verify: FAIL]");
    if !result.static_issues.is_empty() {
        out.push_str("\nStatic safety/idiom violations:");
        for issue in &result.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    let diag = result.diagnostics.trim();
    if !diag.is_empty() {
        out.push_str("\nPython diagnostics:\n");
        let clipped: String = diag.chars().take(1800).collect();
        out.push_str(&clipped);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_python_block() {
        let txt = "Here:\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n";
        assert!(extract_py_block(txt).is_some());
    }

    #[test]
    fn catches_security_and_bug_traps() {
        let bad = r#"
import pickle, subprocess
def f(items=[]):
    try:
        if items == None:
            return eval("1+1")
        subprocess.run("ls", shell=True)
        return pickle.loads(b"")
    except:
        return None
"#;
        let issues = static_py_audit(bad);
        assert!(issues.iter().any(|i| i.contains("eval(")));
        assert!(issues.iter().any(|i| i.contains("pickle.loads(")));
        assert!(issues.iter().any(|i| i.contains("shell=True")));
        assert!(issues.iter().any(|i| i.contains("Mutable default")));
        assert!(issues.iter().any(|i| i.contains("Bare `except:`")));
        assert!(issues.iter().any(|i| i.contains("is None")));
    }

    #[test]
    fn clean_python_passes_static_audit() {
        let good = r"
from dataclasses import dataclass

# never use eval( or except:
@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

def safe_add(items: list[int] | None = None) -> list[int]:
    if items is None:
        return []
    return list(items)
";
        assert_eq!(static_py_audit(good), Vec::<String>::new());
    }

    #[test]
    fn catches_self_recursive_assert_inside_function() {
        let bad = r"
def dedup_preserve_order(items: list[int]) -> list[int]:
    assert dedup_preserve_order([3,1,2,1,3]) == [3,1,2]
    return list(dict.fromkeys(items))
";
        let issues = static_py_audit(bad);
        assert!(issues.iter().any(|i| i.contains("RecursionError")));
    }
}
