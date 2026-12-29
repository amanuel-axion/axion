use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::swift_verify::{static_swift_audit, SwiftCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempSwiftWorkspace {
    dir: PathBuf,
}

impl TempSwiftWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_swift_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempSwiftWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn run_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<(bool, String), String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Err(format!("Failed to spawn process: {e}")),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => match child.wait_with_output() {
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
                    let combined = if stderr.trim().is_empty() {
                        stdout
                    } else {
                        stderr
                    };
                    return Ok((out.status.success(), combined));
                }
                Err(e) => return Err(format!("Failed reading process output: {e}")),
            },
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("Timed out after {}s", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Process wait error: {e}"));
            }
        }
    }
}

fn swiftc_available() -> bool {
    Command::new("swiftc")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Statically audits `code`, and if `swiftc` is available on `PATH`, runs
/// `swiftc -typecheck -strict-concurrency=complete` (plus `swift` for `assert`/`precondition` snippets).
pub fn verify_swift_snippet(code: &str, timeout_secs: u64) -> SwiftCheckResult {
    let static_issues = static_swift_audit(code);
    if !swiftc_available() {
        return SwiftCheckResult {
            passed: static_issues.is_empty(),
            used_swiftc: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempSwiftWorkspace::new() {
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
    let src_path = ws.dir.join("snippet.swift");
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
