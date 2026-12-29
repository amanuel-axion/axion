//! Static TypeScript strictness, safety, and security auditor.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of running static audit + `tsc --strict` + optional `node --experimental-strip-types`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsCheckResult {
    /// Whether static audit and TypeScript compiler/runtime checks passed.
    pub passed: bool,
    /// Whether Node executed runtime assertions.
    pub ran_tests: bool,
    /// Violations returned by [`static_ts_audit`].
    pub static_issues: Vec<String>,
    /// Combined `tsc`/Node diagnostics on failure.
    pub diagnostics: String,
}

impl TsCheckResult {
    /// True when both static audit and `tsc`/runtime checks succeeded.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first closed ```` ```ts ````, ```` ```typescript ````, or ```` ```tsx ```` block.
#[must_use]
pub fn extract_ts_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            let lower = trimmed.to_ascii_lowercase();
            if lower == "```ts" || lower == "```typescript" || lower == "```tsx" {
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

/// Strip `//` and `/* ... */` comments while preserving `'...'`, `"..."`, and `` `...` `` strings.
#[must_use]
pub fn strip_ts_comments(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut quote: Option<u8> = None;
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
        if let Some(q) = quote {
            out.push(b as char);
            if b == b'\\' && next.is_some() {
                if let Some(nb) = next {
                    out.push(nb as char);
                }
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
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
        if b == b'\'' || b == b'"' || b == b'`' {
            quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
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

/// Statically audit TypeScript code for `any`, `@ts-ignore`, non-null `!.`, XSS, `eval`, and secrets.
#[must_use]
pub fn static_ts_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();

    // Check directives on raw source (since comment stripping removes `// @ts-ignore`).
    if code.contains("@ts-ignore") || code.contains("@ts-nocheck") {
        issues.push("Banned `@ts-ignore` / `@ts-nocheck`; fix the underlying type with `unknown` and type guards.".to_string());
    }

    let cleaned = strip_ts_comments(code);
    for raw in cleaned.lines() {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();

        if (trimmed.contains(": any") || trimmed.contains(":any"))
            && !issues.iter().any(|i| i.contains("`: any`"))
        {
            issues.push("Banned `: any`; use `unknown` plus a type guard or explicit generic.".to_string());
        }
        if trimmed.contains("as any") && !issues.iter().any(|i| i.contains("`as any`")) {
            issues.push("Banned `as any`; narrow from `unknown` with a type guard.".to_string());
        }
        if trimmed.contains("!.") && !issues.iter().any(|i| i.contains("non-null assertion")) {
            issues.push("Banned non-null assertion (`!.`); check for `undefined`/`null` explicitly.".to_string());
        }
        if (trimmed.contains("eval(") || trimmed.contains("new Function("))
            && !issues.iter().any(|i| i.contains("`eval(`"))
        {
            issues.push("Security trap: banned `eval(` / `new Function(`.".to_string());
        }
        if (trimmed.contains("dangerouslySetInnerHTML")
            || trimmed.contains(".innerHTML =")
            || trimmed.contains(".innerHTML=")
            || trimmed.contains(".outerHTML ="))
            && !issues.iter().any(|i| i.contains("XSS"))
        {
            issues.push("XSS risk: banned `dangerouslySetInnerHTML` / `innerHTML` assignment.".to_string());
        }
        if is_secret_assignment(&lower)
            && !issues.iter().any(|i| i.contains("Hardcoded secret"))
        {
            issues.push("Hardcoded secret detected; load credentials from environment variables.".to_string());
        }
    }

    issues
}

/// Format a [`TsCheckResult`] into a concise verdict + diagnostics block for CLI/LLM repair.
#[must_use]
pub fn format_ts_feedback(res: &TsCheckResult) -> String {
    if res.is_clean() {
        return if res.ran_tests {
            "[ts-verify: PASS (tsc --strict + node)]".to_string()
        } else {
            "[ts-verify: PASS (tsc --strict)]".to_string()
        };
    }

    let mut out = String::from("[ts-verify: FAIL]");
    if !res.static_issues.is_empty() {
        out.push_str("\nStatic TypeScript violations:");
        for issue in &res.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    if !res.diagnostics.trim().is_empty() {
        out.push_str("\nTypeScript diagnostics:\n");
        out.push_str(res.diagnostics.trim());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_ts_block() {
        let txt = "Here:\n```ts\nexport const x: number = 1;\n```\n";
        assert!(extract_ts_block(txt).is_some());
        assert!(extract_ts_block("```typescript\nconst a = 1;\n```").is_some());
        assert!(extract_ts_block("```ts\nunclosed").is_none());
    }

    #[test]
    fn catches_type_safety_and_xss_traps() {
        let bad = r#"
// @ts-ignore
export function f(x: any): string {
    const y = x as any;
    const z = eval("1");
    const el = { innerHTML: "" };
    el.innerHTML = y!.name;
    return z;
}
"#;
        let issues = static_ts_audit(bad);
        assert!(issues.iter().any(|i| i.contains("@ts-ignore")));
        assert!(issues.iter().any(|i| i.contains("`: any`")));
        assert!(issues.iter().any(|i| i.contains("`as any`")));
        assert!(issues.iter().any(|i| i.contains("non-null assertion")));
        assert!(issues.iter().any(|i| i.contains("`eval(`")));
        assert!(issues.iter().any(|i| i.contains("XSS")));
    }

    #[test]
    fn clean_ts_passes_static_audit() {
        let good = r"
// never use : any or eval(
export function isRecord(v: unknown): v is Record<string, unknown> {
    return typeof v === 'object' && v !== null && !Array.isArray(v);
}
";
        assert_eq!(static_ts_audit(good), Vec::<String>::new());
    }
}
