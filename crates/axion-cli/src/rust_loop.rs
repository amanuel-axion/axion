use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::rust_verify::{static_rust_audit, RustCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempWorkspace {
    dir: PathBuf,
}

impl TempWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_rust_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempWorkspace {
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

/// Audits `code` statically, compiles it with `rustc --edition 2021`, and runs tests if `#[test]` is present.
pub fn verify_rust_snippet(code: &str, timeout_secs: u64) -> RustCheckResult {
    let static_issues = static_rust_audit(code);
    let has_tests = code.contains("#[test]");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return RustCheckResult {
                passed: false,
                ran_tests: has_tests,
                static_issues,
                compiler_stderr: format!("Temp workspace error: {e}"),
            };
        }
    };

    let src_path = ws.dir.join("snippet.rs");
    if let Err(e) = fs::write(&src_path, code) {
        return RustCheckResult {
            passed: false,
            ran_tests: has_tests,
            static_issues,
            compiler_stderr: format!("Failed to write snippet: {e}"),
        };
    }

    let out_bin = ws.dir.join("snippet_out");
    let mut rustc = Command::new("rustc");
    rustc
        .arg("--edition")
        .arg("2021")
        .arg(&src_path)
        .arg("-o")
        .arg(&out_bin);

    if has_tests {
        rustc.arg("--test");
    } else {
        rustc.arg("--crate-type").arg("lib");
    }

    let mut compiler_stderr = match run_with_timeout(&mut rustc, timeout) {
        Ok((true, stderr)) => stderr,
        Ok((false, stderr)) => {
            return RustCheckResult {
                passed: false,
                ran_tests: has_tests,
                static_issues,
                compiler_stderr: stderr,
            };
        }
        Err(err_msg) => {
            return RustCheckResult {
                passed: false,
                ran_tests: has_tests,
                static_issues,
                compiler_stderr: err_msg,
            };
        }
    };

    if has_tests {
        let mut test_cmd = Command::new(&out_bin);
        match run_with_timeout(&mut test_cmd, timeout) {
            Ok((true, _)) => {}
            Ok((false, output)) => {
                if !output.trim().is_empty() {
                    if !compiler_stderr.is_empty() {
                        compiler_stderr.push('\n');
                    }
                    compiler_stderr.push_str(&output);
                }
                return RustCheckResult {
                    passed: false,
                    ran_tests: true,
                    static_issues,
                    compiler_stderr,
                };
            }
            Err(err_msg) => {
                if !compiler_stderr.is_empty() {
                    compiler_stderr.push('\n');
                }
                compiler_stderr.push_str(&err_msg);
                return RustCheckResult {
                    passed: false,
                    ran_tests: true,
                    static_issues,
                    compiler_stderr,
                };
            }
        }
    }

    RustCheckResult {
        passed: static_issues.is_empty(),
        ran_tests: has_tests,
        static_issues,
        compiler_stderr,
    }
}

/// Verifies a multi-crate Rust workspace using `cargo clippy --workspace --all-targets -- -D warnings`.
pub fn verify_rust_workspace(manifest_path: &std::path::Path, timeout_secs: u64) -> RustCheckResult {
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut cmd = Command::new("cargo");
    cmd.arg("clippy")
        .arg("--manifest-path")
        .arg(manifest_path)
        .arg("--workspace")
        .arg("--all-targets")
        .arg("--")
        .arg("-D")
        .arg("warnings");

    match run_with_timeout(&mut cmd, timeout) {
        Ok((passed, stderr)) => RustCheckResult {
            passed,
            ran_tests: false,
            static_issues: Vec::new(),
            compiler_stderr: stderr,
        },
        Err(err_msg) => RustCheckResult {
            passed: false,
            ran_tests: false,
            static_issues: Vec::new(),
            compiler_stderr: err_msg,
        },
    }
}

/// Runs Miri (`cargo +nightly miri test`) on a workspace manifest if installed.
pub fn verify_rust_miri(manifest_path: &std::path::Path, timeout_secs: u64) -> RustCheckResult {
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut cmd = Command::new("cargo");
    cmd.arg("+nightly")
        .arg("miri")
        .arg("test")
        .arg("--manifest-path")
        .arg(manifest_path);

    match run_with_timeout(&mut cmd, timeout) {
        Ok((passed, stderr)) => RustCheckResult {
            passed,
            ran_tests: passed,
            static_issues: Vec::new(),
            compiler_stderr: stderr,
        },
        Err(err_msg) => RustCheckResult {
            passed: false,
            ran_tests: false,
            static_issues: Vec::new(),
            compiler_stderr: format!(
                "{err_msg} (install Miri with: rustup +nightly component add miri)"
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_rust_snippet_passes_and_cleans_temp() {
        let code = r"
pub fn add(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}

#[test]
fn test_add() {
    assert_eq!(add(2, 3), 5);
}
";
        let res = verify_rust_snippet(code, 10);
        assert!(res.is_clean(), "expected clean result, got: {res:?}");
        assert!(res.ran_tests);
    }

    #[test]
    fn failing_test_or_unwrap_is_caught() {
        let bad = r"
pub fn risky(v: Option<i32>) -> i32 {
    v.unwrap()
}
";
        let res = verify_rust_snippet(bad, 10);
        assert!(!res.is_clean());
        assert!(res.static_issues.iter().any(|issue| issue.contains(".unwrap(")));
    }
}
