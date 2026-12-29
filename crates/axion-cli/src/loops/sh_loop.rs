use axion_core::sh_verify::{static_sh_audit, ShCheckResult, ShellKind};
use std::fs;
use std::process::Command;
use std::time::Duration;

use super::common::{run_with_timeout, tool_available, TempWorkspace};

/// Statically audits `code`, then runs `bash -n` (+ optional `shellcheck -S warning`) for Bash
/// or `pwsh` parser for PowerShell when available on `PATH`.
pub fn verify_sh_snippet(kind: ShellKind, code: &str, timeout_secs: u64) -> ShCheckResult {
    let static_issues = static_sh_audit(kind, code);
    let timeout = Duration::from_secs(timeout_secs.max(1));

    match kind {
        ShellKind::Bash => {
            if !tool_available("bash", "--version") {
                return ShCheckResult {
                    kind,
                    passed: static_issues.is_empty(),
                    used_native_parser: false,
                    used_shellcheck: false,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            let ws = match TempWorkspace::new("axion_sh_verify") {
                Ok(w) => w,
                Err(e) => {
                    return ShCheckResult {
                        kind,
                        passed: false,
                        used_native_parser: true,
                        used_shellcheck: false,
                        static_issues,
                        diagnostics: format!("Temp workspace error: {e}"),
                    };
                }
            };
            let src = ws.path().join("script.sh");
            if let Err(e) = fs::write(&src, code) {
                return ShCheckResult {
                    kind,
                    passed: false,
                    used_native_parser: true,
                    used_shellcheck: false,
                    static_issues,
                    diagnostics: format!("Failed to write script: {e}"),
                };
            }
            let mut bash_n = Command::new("bash");
            bash_n.arg("-n").arg(&src);
            match run_with_timeout(&mut bash_n, timeout) {
                Ok((true, _)) => {}
                Ok((false, stderr)) => {
                    return ShCheckResult {
                        kind,
                        passed: false,
                        used_native_parser: true,
                        used_shellcheck: false,
                        static_issues,
                        diagnostics: stderr,
                    };
                }
                Err(err_msg) => {
                    return ShCheckResult {
                        kind,
                        passed: false,
                        used_native_parser: true,
                        used_shellcheck: false,
                        static_issues,
                        diagnostics: err_msg,
                    };
                }
            }

            let has_shellcheck = tool_available("shellcheck", "--version");
            if has_shellcheck {
                let mut sc = Command::new("shellcheck");
                sc.arg("-S").arg("warning").arg(&src);
                if let Ok((false, out)) = run_with_timeout(&mut sc, timeout) {
                    return ShCheckResult {
                        kind,
                        passed: false,
                        used_native_parser: true,
                        used_shellcheck: true,
                        static_issues,
                        diagnostics: out,
                    };
                }
            }

            ShCheckResult {
                kind,
                passed: static_issues.is_empty(),
                used_native_parser: true,
                used_shellcheck: has_shellcheck,
                static_issues,
                diagnostics: String::new(),
            }
        }
        ShellKind::PowerShell => {
            if !tool_available("pwsh", "-Version") {
                return ShCheckResult {
                    kind,
                    passed: static_issues.is_empty(),
                    used_native_parser: false,
                    used_shellcheck: false,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            let ws = match TempWorkspace::new("axion_sh_verify") {
                Ok(w) => w,
                Err(e) => {
                    return ShCheckResult {
                        kind,
                        passed: false,
                        used_native_parser: true,
                        used_shellcheck: false,
                        static_issues,
                        diagnostics: format!("Temp workspace error: {e}"),
                    };
                }
            };
            let src = ws.path().join("script.ps1");
            if let Err(e) = fs::write(&src, code) {
                return ShCheckResult {
                    kind,
                    passed: false,
                    used_native_parser: true,
                    used_shellcheck: false,
                    static_issues,
                    diagnostics: format!("Failed to write script: {e}"),
                };
            }
            let parse_cmd = format!(
                "$errs = $null; [System.Management.Automation.Language.Parser]::ParseFile('{}', [ref]$null, [ref]$errs) | Out-Null; if ($errs.Count -gt 0) {{ $errs | ForEach-Object {{ Write-Error $_.Message }}; exit 1 }}",
                src.display()
            );
            let mut pwsh = Command::new("pwsh");
            pwsh.arg("-NoProfile").arg("-Command").arg(parse_cmd);
            match run_with_timeout(&mut pwsh, timeout) {
                Ok((true, _)) => ShCheckResult {
                    kind,
                    passed: static_issues.is_empty(),
                    used_native_parser: true,
                    used_shellcheck: false,
                    static_issues,
                    diagnostics: String::new(),
                },
                Ok((false, stderr)) => ShCheckResult {
                    kind,
                    passed: false,
                    used_native_parser: true,
                    used_shellcheck: false,
                    static_issues,
                    diagnostics: stderr,
                },
                Err(err_msg) => ShCheckResult {
                    kind,
                    passed: false,
                    used_native_parser: true,
                    used_shellcheck: false,
                    static_issues,
                    diagnostics: err_msg,
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_bash_script_passes_real_bash_n() {
        let code = "#!/usr/bin/env bash\nset -euo pipefail\necho \"ok\"\n";
        let res = verify_sh_snippet(ShellKind::Bash, code, 15);
        assert!(res.is_clean(), "expected clean bash -n pass, got: {res:?}");
        assert!(res.used_native_parser);
    }

    #[test]
    fn bash_syntax_error_is_caught_by_bash_n() {
        let bad = "#!/usr/bin/env bash\nset -euo pipefail\nif true; then\n  echo hi\n";
        let res = verify_sh_snippet(ShellKind::Bash, bad, 15);
        assert!(!res.is_clean());
        assert_ne!(res.diagnostics, "");
    }

    #[test]
    fn all_bash_kb_patterns_pass_bash_n() {
        for p in axion_core::sh_kb::SH_PATTERNS {
            if p.kind == ShellKind::Bash {
                let res = verify_sh_snippet(ShellKind::Bash, p.code, 15);
                assert!(
                    res.is_clean(),
                    "Bash KB pattern `{}` failed bash -n: {res:?}",
                    p.id
                );
            }
        }
    }
}
