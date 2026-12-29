use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::js_verify::{static_js_audit, JsCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempJsWorkspace {
    dir: PathBuf,
}

impl TempJsWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_js_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempJsWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn run_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<(bool, String), String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Err(format!("Failed to spawn node: {e}")),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => match child.wait_with_output() {
                Ok(out) => {
                    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
                    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                    let combined = if stderr.trim().is_empty() {
                        stdout
                    } else if stdout.trim().is_empty() {
                        stderr
                    } else {
                        format!("{stdout}\n{stderr}")
                    };
                    return Ok((out.status.success(), combined));
                }
                Err(e) => return Err(format!("Failed reading node output: {e}")),
            },
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("Timed out after {}s", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Process wait error: {e}"));
            }
        }
    }
}

/// Statically audits `code`, runs `node --check`, and executes `node <file.mjs>`
/// when `node:assert` assertions are present.
pub fn verify_js_snippet(code: &str, timeout_secs: u64) -> JsCheckResult {
    let static_issues = static_js_audit(code);
    let has_tests = code.contains("node:assert")
        || code.contains("assert.strictEqual(")
        || code.contains("assert.deepStrictEqual(");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempJsWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return JsCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };

    let src_path = ws.dir.join("snippet.mjs");
    if let Err(e) = fs::write(&src_path, code) {
        return JsCheckResult {
            passed: false,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write JS snippet: {e}"),
        };
    }

    let mut check_cmd = Command::new("node");
    check_cmd.arg("--check").arg(&src_path);
    match run_with_timeout(&mut check_cmd, timeout) {
        Ok((true, _)) => {}
        Ok((false, out)) | Err(out) => {
            return JsCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: out,
            };
        }
    }

    if has_tests && static_issues.is_empty() {
        let mut run_cmd = Command::new("node");
        run_cmd.arg(&src_path);
        match run_with_timeout(&mut run_cmd, timeout) {
            Ok((true, _)) => {
                return JsCheckResult {
                    passed: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            Ok((false, out)) | Err(out) => {
                return JsCheckResult {
                    passed: false,
                    ran_tests: true,
                    static_issues,
                    diagnostics: out,
                };
            }
        }
    }

    JsCheckResult {
        passed: static_issues.is_empty(),
        ran_tests: false,
        static_issues,
        diagnostics: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_js_with_node_assert_passes() {
        let code = r"
import assert from 'node:assert/strict';
export const add = (a, b) => a + b;
assert.strictEqual(add(2, 3), 5);
";
        let res = verify_js_snippet(code, 10);
        assert!(res.is_clean(), "expected clean JS test to pass, got: {res:?}");
        assert!(res.ran_tests);
    }

    #[test]
    fn catches_syntax_and_runtime_assertion_errors() {
        assert!(!verify_js_snippet("const x = (;\n", 10).is_clean());
        let bad = "import assert from 'node:assert/strict';\nassert.strictEqual(1, 2);\n";
        let res = verify_js_snippet(bad, 10);
        assert!(!res.is_clean());
        assert!(res.ran_tests);
    }

    #[test]
    fn all_js_kb_patterns_pass_node_check() {
        let mut failed = Vec::new();
        for pat in axion_core::js_kb::JS_PATTERNS {
            let res = verify_js_snippet(pat.code, 10);
            if !res.is_clean() {
                failed.push(format!("{}: {res:?}", pat.id));
            }
        }
        assert!(failed.is_empty(), "js_kb patterns failed node --check:\n{}", failed.join("\n"));
    }
}
