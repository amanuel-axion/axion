use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::cpp_verify::{static_cpp_audit, CppCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempCppWorkspace {
    dir: PathBuf,
}

impl TempCppWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_cpp_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempCppWorkspace {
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

/// Statically audits, compiles (strict C++20), and optionally sanitizes a snippet.
///
/// Flags: `g++ -std=c++20 -O1 -Wall -Wextra -Werror -pedantic -Wshadow -Wconversion
/// -Wnon-virtual-dtor -Wold-style-cast`, plus ASan+UBSan when `main(` is present.
pub fn verify_cpp_snippet(code: &str, timeout_secs: u64) -> CppCheckResult {
    let static_issues = static_cpp_audit(code);
    let has_main = code.contains("main(");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempCppWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return CppCheckResult {
                passed: false,
                ran_binary: false,
                static_issues,
                compiler_stderr: format!("Temp workspace error: {e}"),
            };
        }
    };

    let src_path = ws.dir.join("snippet.cpp");
    if let Err(e) = fs::write(&src_path, code) {
        return CppCheckResult {
            passed: false,
            ran_binary: false,
            static_issues,
            compiler_stderr: format!("Failed to write snippet: {e}"),
        };
    }

    let out_path = ws.dir.join(if has_main { "snippet_bin" } else { "snippet.o" });
    let mut gpp = Command::new("g++");
    gpp.arg("-std=c++20")
        .arg("-O1")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-pedantic")
        .arg("-Wshadow")
        .arg("-Wconversion")
        .arg("-Wnon-virtual-dtor")
        .arg("-Wold-style-cast");

    if has_main {
        gpp.arg("-fsanitize=address,undefined")
            .arg("-fno-omit-frame-pointer")
            .arg(&src_path)
            .arg("-o")
            .arg(&out_path);
    } else {
        gpp.arg("-c").arg(&src_path).arg("-o").arg(&out_path);
    }

    let mut compiler_stderr = match run_with_timeout(&mut gpp, timeout) {
        Ok((true, stderr)) => stderr,
        Ok((false, stderr)) => {
            return CppCheckResult {
                passed: false,
                ran_binary: false,
                static_issues,
                compiler_stderr: stderr,
            };
        }
        Err(err_msg) => {
            return CppCheckResult {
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
                return CppCheckResult {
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
                return CppCheckResult {
                    passed: false,
                    ran_binary: true,
                    static_issues,
                    compiler_stderr,
                };
            }
        }
    }

    CppCheckResult {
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
    fn clean_cpp20_span_with_asan_ubsan_passes() {
        let code = r"
#include <cassert>
#include <span>
#include <vector>

int sum(std::span<const int> xs) {
    int total = 0;
    for (int x : xs) {
        total += x;
    }
    return total;
}

int main() {
    std::vector<int> v{1, 2, 3, 4};
    assert(sum(v) == 10);
    return 0;
}
";
        let res = verify_cpp_snippet(code, 20);
        assert!(res.is_clean(), "expected clean C++20 result, got: {res:?}");
        assert!(res.ran_binary);
    }

    #[test]
    fn gpp_catches_old_style_cast_and_non_virtual_dtor() {
        let old_cast = "int f(double x) { return (int)x; }";
        let r1 = verify_cpp_snippet(old_cast, 20);
        assert!(!r1.is_clean());
        assert!(r1.compiler_stderr.contains("old-style-cast"));

        let non_virt = r"
struct Base {
    virtual int val() const { return 1; }
    ~Base() = default;
};
";
        let r2 = verify_cpp_snippet(non_virt, 20);
        assert!(!r2.is_clean());
        assert!(r2.compiler_stderr.contains("non-virtual-dtor"));
    }
}
