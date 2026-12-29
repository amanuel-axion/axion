use axion_core::kt_verify::{static_kt_audit, KtCheckResult};
use std::fs;
use std::process::Command;
use std::time::Duration;

use super::common::{run_with_timeout, tool_available, TempWorkspace};

/// Statically audits `code`, and if `kotlinc` is available on `PATH`, compiles with
/// `kotlinc -Werror -nowarn`.
pub fn verify_kt_snippet(code: &str, timeout_secs: u64) -> KtCheckResult {
    let static_issues = static_kt_audit(code);
    if !tool_available("kotlinc", "-version") {
        return KtCheckResult {
            passed: static_issues.is_empty(),
            used_kotlinc: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempWorkspace::new("axion_kt_verify") {
        Ok(w) => w,
        Err(e) => {
            return KtCheckResult {
                passed: false,
                used_kotlinc: true,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };
    let src_path = ws.path().join("Snippet.kt");
    let jar_path = ws.path().join("snippet.jar");
    if let Err(e) = fs::write(&src_path, code) {
        return KtCheckResult {
            passed: false,
            used_kotlinc: true,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write snippet: {e}"),
        };
    }

    let mut kc = Command::new("kotlinc");
    kc.arg("-Werror")
        .arg("-nowarn")
        .arg(&src_path)
        .arg("-d")
        .arg(&jar_path);
    match run_with_timeout(&mut kc, timeout) {
        Ok((true, _)) => KtCheckResult {
            passed: static_issues.is_empty(),
            used_kotlinc: true,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        },
        Ok((false, stderr)) => KtCheckResult {
            passed: false,
            used_kotlinc: true,
            ran_tests: false,
            static_issues,
            diagnostics: stderr,
        },
        Err(err_msg) => KtCheckResult {
            passed: false,
            used_kotlinc: true,
            ran_tests: false,
            static_issues,
            diagnostics: err_msg,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_kotlin_snippet_passes_static_or_compiler() {
        let code = "@JvmInline value class UserId(val raw: String)\n";
        let res = verify_kt_snippet(code, 20);
        assert!(res.is_clean(), "expected clean Kotlin result, got: {res:?}");
    }

    #[test]
    fn double_bang_fails_verification() {
        let bad = "fun f(x: String?): Int = x!!.length\n";
        assert!(!verify_kt_snippet(bad, 20).is_clean());
    }
}
