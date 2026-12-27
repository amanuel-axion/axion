use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::c_verify::{static_c_audit, CCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempCWorkspace {
    dir: PathBuf,
}

impl TempCWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_c_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempCWorkspace {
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
                    let combined = if stderr.trim().is_empty() { stdout } else { stderr };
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

/// Statically audits `code`, compiles with strict C17 flags (`gcc -std=c17 -O2 -Wall -Wextra
/// -Werror -pedantic -Wshadow -Wconversion -Wformat=2`), and runs with ASan+UBSan when `main(`
/// is present.
pub fn verify_c_snippet(code: &str, timeout_secs: u64) -> CCheckResult {
    let static_issues = static_c_audit(code);
    let has_main = code.contains("main(");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempCWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return CCheckResult {
                passed: false,
                ran_binary: false,
                static_issues,
                compiler_stderr: format!("Temp workspace error: {e}"),
            };
        }
    };

    let src_path = ws.dir.join("snippet.c");
    if let Err(e) = fs::write(&src_path, code) {
        return CCheckResult {
            passed: false,
            ran_binary: false,
            static_issues,
            compiler_stderr: format!("Failed to write snippet: {e}"),
        };
    }

    let out_path = ws.dir.join(if has_main { "snippet_bin" } else { "snippet.o" });
    let mut gcc = Command::new("gcc");
    gcc.arg("-std=c17")
        .arg(if has_main { "-O1" } else { "-O2" })
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-pedantic")
        .arg("-Wshadow")
        .arg("-Wconversion")
        .arg("-Wformat=2");

    if has_main {
        gcc.arg("-fsanitize=address,undefined")
            .arg("-fno-omit-frame-pointer")
            .arg(&src_path)
            .arg("-o")
            .arg(&out_path);
    } else {
        gcc.arg("-c").arg(&src_path).arg("-o").arg(&out_path);
    }

    let mut compiler_stderr = match run_with_timeout(&mut gcc, timeout) {
        Ok((true, stderr)) => stderr,
        Ok((false, stderr)) => {
            return CCheckResult {
                passed: false,
                ran_binary: false,
                static_issues,
                compiler_stderr: stderr,
            };
        }
        Err(err_msg) => {
            return CCheckResult {
                passed: false,
                ran_binary: false,
                static_issues,
                compiler_stderr: err_msg,
            };
        }
    };

    if has_main {
        let mut run_cmd = Command::new(&out_path);
        match run_with_timeout(&mut run_cmd, timeout) {
            Ok((true, _)) => {}
            Ok((false, output)) => {
                if !output.trim().is_empty() {
                    if !compiler_stderr.is_empty() {
                        compiler_stderr.push('\n');
                    }
                    compiler_stderr.push_str(&output);
                }
                return CCheckResult {
                    passed: false,
                    ran_binary: true,
                    static_issues,
                    compiler_stderr,
                };
            }
            Err(err_msg) => {
                if !compiler_stderr.is_empty() {
                    compiler_stderr.push('\n');
                }
                compiler_stderr.push_str(&err_msg);
                return CCheckResult {
                    passed: false,
                    ran_binary: true,
                    static_issues,
                    compiler_stderr,
                };
            }
        }
    }

    CCheckResult {
        passed: static_issues.is_empty(),
        ran_binary: has_main,
        static_issues,
        compiler_stderr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_c17_with_asan_ubsan_passes() {
        let code = r"
#include <assert.h>
#include <stdlib.h>

int main(void) {
    int *buf = calloc(4, sizeof(int));
    if (buf == NULL) {
        return 1;
    }
    buf[0] = 42;
    assert(buf[0] == 42);
    free(buf);
    buf = NULL;
    return 0;
}
";
        let res = verify_c_snippet(code, 15);
        assert!(res.is_clean(), "expected clean C result, got: {res:?}");
        assert!(res.ran_binary);
    }

    #[test]
    fn asan_catches_heap_buffer_overflow() {
        let bad = r"
#include <stdlib.h>

int main(void) {
    int *buf = malloc(sizeof(int) * 2);
    if (buf == NULL) {
        return 1;
    }
    volatile size_t idx = 2;
    buf[idx] = 99;
    int out = buf[idx];
    free(buf);
    buf = NULL;
    return out;
}
";
        let res = verify_c_snippet(bad, 15);
        assert!(!res.is_clean(), "ASan should catch heap-buffer-overflow");
    }
}
