//! Static JavaScript (ES2024+) safety, coercion, and prototype-pollution auditor.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of running static audit + `node --check` + optional V8 `node` execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsCheckResult {
    /// Whether static audit and Node syntax/runtime checks passed.
    pub passed: bool,
    /// Whether Node executed runtime assertions.
    pub ran_tests: bool,
    /// Violations returned by [`static_js_audit`].
    pub static_issues: Vec<String>,
    /// Combined Node diagnostics on failure.
    pub diagnostics: String,
}

impl JsCheckResult {
    /// True when both static audit and Node checks succeeded.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first closed ```` ```js ````, ```` ```javascript ````, or ```` ```mjs ```` block.
#[must_use]
pub fn extract_js_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            let lower = trimmed.to_ascii_lowercase();
            if lower == "```js" || lower == "```javascript" || lower == "```mjs" {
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

fn has_loose_equality(line: &str) -> bool {
    let b = line.as_bytes();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] == b'=' && b[i + 1] == b'=' {
            let prev = i.checked_sub(1).map(|idx| b[idx]);
            let next = b.get(i + 2).copied();
            if prev != Some(b'=') && prev != Some(b'!') && next != Some(b'=') {
                return true;
            }
        } else if b[i] == b'!' && b[i + 1] == b'=' {
            let next = b.get(i + 2).copied();
            if next != Some(b'=') {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn has_var_decl(trimmed: &str) -> bool {
    trimmed.starts_with("var ") || trimmed.contains(" var ") || trimmed.contains("(var ")
}

fn is_secret_assignment(line_lower: &str) -> bool {
    const KEYS: &[&str] = &["apikey", "api_key", "secret", "password", "auth_token"];
    for key in KEYS {
        if let Some(pos) = line_lower.find(key) {
            let rest = line_lower[pos + key.len()..].trim_start();
            if rest.starts_with("= \"")
                || rest.starts_with("=\"")
                || rest.starts_with("= '")
                || rest.starts_with("='")
            {
                return true;
            }
        }
    }
    line_lower.contains("\"sk-") || line_lower.contains("'sk-")
}

/// Statically audit JavaScript code for `var`, loose `==`/`!=`, `eval`, XSS, prototype pollution, and secrets.
#[must_use]
pub fn static_js_audit(code: &str) -> Vec<String> {
    let cleaned = crate::ts_verify::strip_ts_comments(code);
    let mut issues: Vec<String> = Vec::new();

    for raw in cleaned.lines() {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();

        if has_var_decl(trimmed) && !issues.iter().any(|i| i.contains("`var`")) {
            issues.push("Avoid legacy `var`; use `const` or `let`.".to_string());
        }
        if has_loose_equality(trimmed) && !issues.iter().any(|i| i.contains("Loose equality")) {
            issues.push("Loose equality (`==` / `!=`) detected; use strict `===` / `!==`.".to_string());
        }
        if (trimmed.contains("eval(") || trimmed.contains("new Function("))
            && !issues.iter().any(|i| i.contains("`eval(`"))
        {
            issues.push("Security trap: banned `eval(` / `new Function(`.".to_string());
        }
        if (trimmed.contains(".innerHTML =")
            || trimmed.contains(".innerHTML=")
            || trimmed.contains(".outerHTML ="))
            && !issues.iter().any(|i| i.contains("XSS"))
        {
            issues.push("XSS risk: banned `innerHTML` / `outerHTML` assignment.".to_string());
        }
        if (trimmed.contains("__proto__") || trimmed.contains("constructor.prototype"))
            && !issues.iter().any(|i| i.contains("Prototype pollution"))
        {
            issues.push("Prototype pollution risk: banned `__proto__` / `constructor.prototype` mutation.".to_string());
        }
        if is_secret_assignment(&lower)
            && !issues.iter().any(|i| i.contains("Hardcoded secret"))
        {
            issues.push("Hardcoded secret detected; load credentials from environment variables.".to_string());
        }
    }

    issues
}

/// Format a [`JsCheckResult`] into a concise verdict + diagnostics block for CLI/LLM repair.
#[must_use]
pub fn format_js_feedback(res: &JsCheckResult) -> String {
    if res.is_clean() {
        return if res.ran_tests {
            "[js-verify: PASS (node --check + tests)]".to_string()
        } else {
            "[js-verify: PASS (node --check)]".to_string()
        };
    }

    let mut out = String::from("[js-verify: FAIL]");
    if !res.static_issues.is_empty() {
        out.push_str("\nStatic JavaScript violations:");
        for issue in &res.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    if !res.diagnostics.trim().is_empty() {
        out.push_str("\nJavaScript diagnostics:\n");
        out.push_str(res.diagnostics.trim());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_js_block() {
        let txt = "Here:\n```js\nconst x = 1;\n```\n";
        assert!(extract_js_block(txt).is_some());
        assert!(extract_js_block("```javascript\nexport const y = 2;\n```").is_some());
        assert!(extract_js_block("```js\nunclosed").is_none());
    }

    #[test]
    fn catches_legacy_coercion_xss_and_proto_traps() {
        let bad = r#"
var x = 1;
if (x == "1") {
    const obj = {};
    obj.__proto__.polluted = true;
    eval("1+1");
    obj.innerHTML = "<img src=x>";
}
"#;
        let issues = static_js_audit(bad);
        assert!(issues.iter().any(|i| i.contains("`var`")));
        assert!(issues.iter().any(|i| i.contains("Loose equality")));
        assert!(issues.iter().any(|i| i.contains("Prototype pollution")));
        assert!(issues.iter().any(|i| i.contains("`eval(`")));
        assert!(issues.iter().any(|i| i.contains("XSS")));
    }

    #[test]
    fn clean_js_passes_static_audit() {
        let good = r"
// never use var or == or __proto__
export function eq(a, b) {
    const ok = a === b && a !== null;
    return ok;
}
";
        assert_eq!(static_js_audit(good), Vec::<String>::new());
    }
}
