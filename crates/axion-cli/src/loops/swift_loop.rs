use axion_core::swift_verify::{static_swift_audit, SwiftCheckResult};
use std::fs;
use std::process::Command;
use std::time::Duration;

use super::common::{run_with_timeout, tool_available, TempWorkspace};

/// Statically audits `code`, and if `swiftc` is available on `PATH`, runs
/// `swiftc -typecheck -strict-concurrency=complete` (plus `swift` for `assert`/`precondition` snippets).
pub fn verify_swift_snippet(code: &str, timeout_secs: u64) -> SwiftCheckResult {
    let static_issues = static_swift_audit(code);
    if !tool_available("swiftc", "--version") {
        return SwiftCheckResult {
            passed: static_issues.is_empty(),
            used_swiftc: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempWorkspace::new("axion_swift_verify") {
        Ok(w) => w,
        Err(e) => {
            return SwiftCheckResult {
                passed: false,
                used_swiftc: true,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };
    let src_path = ws.path().join("snippet.swift");
    if let Err(e) = fs::write(&src_path, code) {
        return SwiftCheckResult {
            passed: false,
            used_swiftc: true,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write snippet: {e}"),
        };
    }

    let mut tc = Command::new("swiftc");
    tc.arg("-typecheck")
        .arg("-strict-concurrency=complete")
        .arg(&src_path);
    match run_with_timeout(&mut tc, timeout) {
        Ok((true, _)) => {}
        Ok((false, stderr)) => {
            return SwiftCheckResult {
                passed: false,
                used_swiftc: true,
                ran_tests: false,
                static_issues,
                diagnostics: stderr,
            };
        }
        Err(err_msg) => {
            return SwiftCheckResult {
                passed: false,
                used_swiftc: true,
                ran_tests: false,
                static_issues,
                diagnostics: err_msg,
            };
        }
    }

    let has_tests = code.contains("assert(") || code.contains("precondition(");
    if has_tests && static_issues.is_empty() {
        let mut run = Command::new("swift");
        run.arg(&src_path);
        match run_with_timeout(&mut run, timeout) {
            Ok((true, _)) => {
                return SwiftCheckResult {
                    passed: true,
                    used_swiftc: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            Ok((false, stderr)) => {
                return SwiftCheckResult {
                    passed: false,
                    used_swiftc: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: stderr,
                };
            }
            Err(err_msg) => {
                return SwiftCheckResult {
                    passed: false,
                    used_swiftc: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: err_msg,
                };
            }
        }
    }

    SwiftCheckResult {
        passed: static_issues.is_empty(),
        used_swiftc: true,
        ran_tests: false,
        static_issues,
        diagnostics: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_swift_snippet_passes_static_or_compiler() {
        let code = "public struct Point: Sendable { public let x: Int; public let y: Int }\n";
        let res = verify_swift_snippet(code, 15);
        assert!(res.is_clean(), "expected clean Swift result, got: {res:?}");
    }

    #[test]
    fn force_unwrap_snippet_fails_verification() {
        let bad = "let x: Int? = 1\nlet y = x!\n";
        assert!(!verify_swift_snippet(bad, 15).is_clean());
    }
}
