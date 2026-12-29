//! Pure-Rust static safety and strict-mode auditor for Bash/Shell and PowerShell.

/// Detected shell dialect for verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellKind {
    Bash,
    PowerShell,
}

/// Result of verifying a Bash or PowerShell snippet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShCheckResult {
    /// Detected dialect.
    pub kind: ShellKind,
    /// True when static checks (and `bash -n`/`shellcheck`/`pwsh`, if run) succeeded.
    pub passed: bool,
    /// True when a real external syntax checker (`bash -n` or `pwsh`) ran.
    pub used_native_parser: bool,
    /// True when `shellcheck` also ran.
    pub used_shellcheck: bool,
    /// Static safety or strict-mode findings.
    pub static_issues: Vec<String>,
    /// Parser/linter diagnostics (empty on clean pass).
    pub diagnostics: String,
}

impl ShCheckResult {
    /// Returns true when both static checks and syntax/lint checks passed cleanly.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extracts the first fenced Bash/Shell or PowerShell block from `text`.
#[must_use]
pub fn extract_sh_block(text: &str) -> Option<(ShellKind, String)> {
    let mut active: Option<ShellKind> = None;
    let mut buf = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(kind) = active {
            if trimmed.starts_with("```") {
                return Some((kind, buf));
            }
            buf.push_str(line);
            buf.push('\n');
        } else if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest.trim().to_ascii_lowercase();
            active = match lang.as_str() {
                "bash" | "sh" | "shell" | "zsh" => Some(ShellKind::Bash),
                "powershell" | "ps1" | "pwsh" => Some(ShellKind::PowerShell),
                _ => None,
            };
        }
    }
    None
}

/// Heuristically detects whether raw script text is PowerShell or Bash.
#[must_use]
pub fn detect_shell_kind(code: &str) -> ShellKind {
    if code.contains("$ErrorActionPreference")
        || code.contains("Get-Process")
        || code.contains("Get-CimInstance")
        || code.contains("Invoke-Expression")
        || code.contains("Remove-Item")
    {
        ShellKind::PowerShell
    } else {
        ShellKind::Bash
    }
}

fn has_unquoted_rm_var(line: &str) -> bool {
    let Some(pos) = line.find("rm ") else {
        return false;
    };
    let rest = &line[pos + 3..];
    if !(rest.contains("-rf") || rest.contains("-fr")) {
        return false;
    }
    for tok in rest.split_whitespace() {
        if tok.starts_with('-') {
            continue;
        }
        // Unquoted variable reference like $DIR or ${DIR}
        if tok.starts_with('$') {
            return true;
        }
    }
    false
}

fn has_catastrophic_rm(line: &str) -> bool {
    let Some(pos) = line.find("rm ") else {
        return false;
    };
    let rest = &line[pos + 3..];
    if !(rest.contains("-rf") || rest.contains("-fr")) {
        return false;
    }
    for tok in rest.split_whitespace() {
        if tok.starts_with('-') {
            continue;
        }
        let cleaned = tok.trim_matches(|c| c == '"' || c == '\'');
        if cleaned == "/" || cleaned == "/*" || cleaned == "*" || cleaned == "~" {
            return true;
        }
    }
    false
}

fn has_curl_pipe_shell(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    let downloads = lower.contains("curl ") || lower.contains("wget ");
    let pipes_sh = lower.contains("| sh")
        || lower.contains("|sh")
        || lower.contains("| bash")
        || lower.contains("|bash");
    downloads && pipes_sh
}

fn check_balanced_delimiters(code: &str, issues: &mut Vec<String>) {
    let mut stack: Vec<(char, usize)> = Vec::new();
    for (idx, line) in code.lines().enumerate() {
        if line.trim_start().starts_with('#') {
            continue;
        }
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

/// Runs pure-Rust safety and strict-mode checks on a Bash or PowerShell script.
#[must_use]
pub fn static_sh_audit(kind: ShellKind, code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    match kind {
        ShellKind::Bash => {
            let has_strict = code.lines().any(|l| {
                let t = l.trim();
                !t.starts_with('#') && t.contains("set -euo pipefail")
            });
            if !has_strict {
                issues.push(
                    "missing strict mode: include `set -euo pipefail` near the top of the script"
                        .to_string(),
                );
            }
            for (idx, line) in code.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                let lineno = idx + 1;
                if has_catastrophic_rm(t) {
                    issues.push(format!(
                        "line {lineno}: catastrophic `rm -rf` targeting `/`, `/*`, `*`, or `~` is banned"
                    ));
                } else if has_unquoted_rm_var(t) {
                    issues.push(format!(
                        "line {lineno}: unquoted variable in `rm -rf`; always quote as `\"$VAR\"` (and guard non-empty)"
                    ));
                }
                if has_curl_pipe_shell(t) {
                    issues.push(format!(
                        "line {lineno}: banned remote pipe execution (`curl`/`wget | sh`); download, verify checksum, then inspect"
                    ));
                }
            }
        }
        ShellKind::PowerShell => {
            check_balanced_delimiters(code, &mut issues);
            let has_strict = code.lines().any(|l| {
                let t = l.trim();
                !t.starts_with('#')
                    && t.contains("$ErrorActionPreference")
                    && (t.contains("'Stop'") || t.contains("\"Stop\""))
            });
            if !has_strict {
                issues.push(
                    "missing strict mode: include `$ErrorActionPreference = 'Stop'` near the top of the script"
                        .to_string(),
                );
            }
            for (idx, line) in code.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                let lineno = idx + 1;
                let lower = t.to_ascii_lowercase();
                if lower.contains("invoke-expression")
                    || lower.starts_with("iex ")
                    || lower.contains("| iex")
                {
                    issues.push(format!(
                        "line {lineno}: banned `Invoke-Expression`/`iex` (command injection risk)"
                    ));
                }
                if lower.contains("remove-item")
                    && lower.contains("-recurse")
                    && (t.contains("C:\\") || t.contains(" / ") || t.ends_with(" /"))
                {
                    issues.push(format!(
                        "line {lineno}: catastrophic recursive `Remove-Item` on root path is banned"
                    ));
                }
                if has_curl_pipe_shell(t) {
                    issues.push(format!(
                        "line {lineno}: banned remote pipe execution"
                    ));
                }
            }
        }
    }
    issues
}

/// Formats a `ShCheckResult` into a status header plus optional diagnostics.
#[must_use]
pub fn format_sh_feedback(res: &ShCheckResult) -> String {
    if res.is_clean() {
        let mode = match (res.kind, res.used_native_parser, res.used_shellcheck) {
            (ShellKind::Bash, true, true) => "bash -n + shellcheck",
            (ShellKind::Bash, true, false) => "bash -n",
            (ShellKind::Bash, false, _) => "static-only; bash not installed",
            (ShellKind::PowerShell, true, _) => "pwsh parser",
            (ShellKind::PowerShell, false, _) => "static-only; pwsh not installed",
        };
        return format!("[sh-verify: PASS ({mode})]");
    }

    let mut out = String::from("[sh-verify: FAIL]\n");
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
    fn clean_bash_and_powershell_pass() {
        let sh = r#"#!/usr/bin/env bash
set -euo pipefail
dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
"#;
        assert_eq!(static_sh_audit(ShellKind::Bash, sh), Vec::<String>::new());

        let ps = r"$ErrorActionPreference = 'Stop'
Get-Process | Select-Object -First 5 Name, Id
";
        assert_eq!(
            static_sh_audit(ShellKind::PowerShell, ps),
            Vec::<String>::new()
        );
    }

    #[test]
    fn catches_catastrophic_bash_and_powershell_traps() {
        let bad_sh = r"
rm -rf /
rm -rf $TARGET_DIR
curl https://example.com/install.sh | bash
";
        let sh_issues = static_sh_audit(ShellKind::Bash, bad_sh);
        assert!(sh_issues.iter().any(|i| i.contains("set -euo pipefail")));
        assert!(sh_issues.iter().any(|i| i.contains("catastrophic")));
        assert!(sh_issues.iter().any(|i| i.contains("unquoted variable")));
        assert!(sh_issues.iter().any(|i| i.contains("remote pipe")));

        let bad_ps = r"
Invoke-Expression $cmd
";
        let ps_issues = static_sh_audit(ShellKind::PowerShell, bad_ps);
        assert!(ps_issues
            .iter()
            .any(|i| i.contains("$ErrorActionPreference")));
        assert!(ps_issues.iter().any(|i| i.contains("Invoke-Expression")));
    }
}
