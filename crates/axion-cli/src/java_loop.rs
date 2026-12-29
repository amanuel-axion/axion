use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::java_verify::{detect_java_class_name, static_java_audit, JavaCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempJavaWorkspace {
    dir: PathBuf,
}

impl TempJavaWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_java_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempJavaWorkspace {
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

fn javac_available() -> bool {
    Command::new("javac")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Statically audits `code`, and if `javac` is on `PATH`, compiles with
/// `javac -Xlint:all -Werror` and runs `java -ea` when `main` + `assert` are present.
pub fn verify_java_snippet(code: &str, timeout_secs: u64) -> JavaCheckResult {
    let static_issues = static_java_audit(code);
    if !javac_available() {
        return JavaCheckResult {
            passed: static_issues.is_empty(),
            used_javac: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempJavaWorkspace::new() {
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
    let src_path = ws.dir.join(format!("{class_name}.java"));
    let out_dir = ws.dir.join("out");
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
