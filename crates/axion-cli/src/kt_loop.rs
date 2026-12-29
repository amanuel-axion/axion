use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::kt_verify::{static_kt_audit, KtCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempKtWorkspace {
    dir: PathBuf,
}

impl TempKtWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_kt_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempKtWorkspace {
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

fn kotlinc_available() -> bool {
    Command::new("kotlinc")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Statically audits `code`, and if `kotlinc` is available on `PATH`, compiles with
/// `kotlinc -Werror -nowarn`.
pub fn verify_kt_snippet(code: &str, timeout_secs: u64) -> KtCheckResult {
    let static_issues = static_kt_audit(code);
    if !kotlinc_available() {
        return KtCheckResult {
            passed: static_issues.is_empty(),
            used_kotlinc: false,
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        };
    }

    let timeout = Duration::from_secs(timeout_secs.max(1));
    let ws = match TempKtWorkspace::new() {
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
    let src_path = ws.dir.join("Snippet.kt");
    let jar_path = ws.dir.join("snippet.jar");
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
