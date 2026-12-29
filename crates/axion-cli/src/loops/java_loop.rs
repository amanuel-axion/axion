use axion_core::java_verify::{detect_java_class_name, static_java_audit, JavaCheckResult};
use std::fs;
use std::process::Command;
use std::time::Duration;

use super::common::{run_with_timeout, tool_available, TempWorkspace};

/// Statically audits `code`, and if `javac` is on `PATH`, compiles with
/// `javac -Xlint:all -Werror` and runs `java -ea` when `main` + `assert` are present.
pub fn verify_java_snippet(code: &str, timeout_secs: u64) -> JavaCheckResult {
    let static_issues = static_java_audit(code);
    if !tool_available("javac", "-version") {
        return JavaCheckResult {
            passed: static_issues.is_empty(),
            used_javac: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempWorkspace::new("axion_java_verify") {
        Ok(w) => w,
        Err(e) => {
            return JavaCheckResult {
                passed: false,
                used_javac: true,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };

    let class_name = detect_java_class_name(code).unwrap_or_else(|| "Snippet".to_string());
    let src_path = ws.path().join(format!("{class_name}.java"));
    let out_dir = ws.path().join("out");
    if let Err(e) = fs::create_dir_all(&out_dir) {
        return JavaCheckResult {
            passed: false,
            used_javac: true,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to create out dir: {e}"),
        };
    }
    if let Err(e) = fs::write(&src_path, code) {
        return JavaCheckResult {
            passed: false,
            used_javac: true,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write snippet: {e}"),
        };
    }

    let mut jc = Command::new("javac");
    jc.arg("-Xlint:all")
        .arg("-Werror")
        .arg("-d")
        .arg(&out_dir)
        .arg(&src_path);
    match run_with_timeout(&mut jc, timeout) {
        Ok((true, _)) => {}
        Ok((false, stderr)) => {
            return JavaCheckResult {
                passed: false,
                used_javac: true,
                ran_tests: false,
                static_issues,
                diagnostics: stderr,
            };
        }
        Err(err_msg) => {
            return JavaCheckResult {
                passed: false,
                used_javac: true,
                ran_tests: false,
                static_issues,
                diagnostics: err_msg,
            };
        }
    }

    let has_tests = code.contains("static void main(") && (code.contains("assert ") || code.contains("assert("));
    if has_tests && static_issues.is_empty() {
        let mut run = Command::new("java");
        run.arg("-ea").arg("-cp").arg(&out_dir).arg(&class_name);
        match run_with_timeout(&mut run, timeout) {
            Ok((true, _)) => {
                return JavaCheckResult {
                    passed: true,
                    used_javac: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            Ok((false, stderr)) => {
                return JavaCheckResult {
                    passed: false,
                    used_javac: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: stderr,
                };
            }
            Err(err_msg) => {
                return JavaCheckResult {
                    passed: false,
                    used_javac: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: err_msg,
                };
            }
        }
    }

    JavaCheckResult {
        passed: static_issues.is_empty(),
        used_javac: true,
        ran_tests: false,
        static_issues,
        diagnostics: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_java_snippet_passes_static_or_javac() {
        let code = "public record Point(int x, int y) {}\n";
        let res = verify_java_snippet(code, 20);
        assert!(res.is_clean(), "expected clean Java result, got: {res:?}");
    }

    #[test]
    fn raw_thread_fails_verification() {
        let bad = "class T { void go() { new Thread(() -> {}).start(); } }\n";
        assert!(!verify_java_snippet(bad, 20).is_clean());
    }
}
