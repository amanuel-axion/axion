use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::py_verify::{static_py_audit, PyCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempPyWorkspace {
    dir: PathBuf,
}

impl TempPyWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_py_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempPyWorkspace {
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

/// Statically audits `code`, runs `python3 -m py_compile`, optionally runs `ruff`/`mypy`
/// if installed on `PATH`, and executes the script when `assert ` is present.
pub fn verify_py_snippet(code: &str, timeout_secs: u64) -> PyCheckResult {
    let static_issues = static_py_audit(code);
    let has_top_level_assert = code.lines().any(|line| line.starts_with("assert "));
    let has_main_assert = code.contains("__main__") && code.contains("assert ");
    let has_tests = has_top_level_assert || has_main_assert || code.contains("unittest.main(");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempPyWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return PyCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };

    let src_path = ws.dir.join("snippet.py");
    if let Err(e) = fs::write(&src_path, code) {
        return PyCheckResult {
            passed: false,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write snippet: {e}"),
        };
    }

    let mut pyc = Command::new("python3");
    pyc.arg("-m").arg("py_compile").arg(&src_path);
    match run_with_timeout(&mut pyc, timeout) {
        Ok((true, _)) => {}
        Ok((false, stderr)) => {
            return PyCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: stderr,
            };
        }
        Err(err_msg) => {
            return PyCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: err_msg,
            };
        }
    }

    // Optional ruff check if installed
    if let Ok((ok, out)) = run_with_timeout(Command::new("ruff").arg("check").arg(&src_path), timeout) {
        if !ok {
            return PyCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: out,
            };
        }
    }

    // Optional mypy --strict check if installed
    if let Ok((ok, out)) = run_with_timeout(
        Command::new("mypy")
            .arg("--strict")
            .arg("--ignore-missing-imports")
            .arg(&src_path),
        timeout,
    ) {
        if !ok {
            return PyCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: out,
            };
        }
    }

    // Optional runtime execution for assert/unittest snippets (skip if static security failed)
    if has_tests && static_issues.is_empty() {
        let mut run_cmd = Command::new("python3");
        run_cmd.arg(&src_path);
        match run_with_timeout(&mut run_cmd, timeout) {
            Ok((true, _)) => {}
            Ok((false, stderr)) => {
                return PyCheckResult {
                    passed: false,
                    ran_tests: true,
                    static_issues,
                    diagnostics: stderr,
                };
            }
            Err(err_msg) => {
                return PyCheckResult {
                    passed: false,
                    ran_tests: true,
                    static_issues,
                    diagnostics: err_msg,
                };
            }
        }
    }

    PyCheckResult {
        passed: static_issues.is_empty(),
        ran_tests: has_tests && static_issues.is_empty(),
        static_issues,
        diagnostics: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_python_with_assert_passes() {
        let code = r"
def add(a: int, b: int) -> int:
    return a + b

assert add(2, 3) == 5
";
        let res = verify_py_snippet(code, 10);
        assert!(res.is_clean(), "expected clean Python result, got: {res:?}");
        assert!(res.ran_tests);
    }

    #[test]
    fn syntax_error_or_failing_assert_is_caught() {
        let bad_syn = "def f(:\n    pass\n";
        assert!(!verify_py_snippet(bad_syn, 10).is_clean());

        let bad_assert = "assert 1 == 2\n";
        assert!(!verify_py_snippet(bad_assert, 10).is_clean());
    }

    #[test]
    fn dedup_preserve_order_with_strict_annotations_passes() {
        let code = r"
def dedup_preserve_order(items: list[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for item in items:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result

assert dedup_preserve_order([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]
assert dedup_preserve_order([]) == []
";
        let res = verify_py_snippet(code, 10);
        assert!(res.is_clean(), "expected strict dedup Python to pass, got: {res:?}");
        assert!(res.ran_tests);
    }

    #[test]
    fn unexecuted_assert_inside_def_is_caught() {
        let bad = r"
def dedup_preserve_order(items: list[int]) -> list[int]:
    assert dedup_preserve_order([3,1,2,1,3]) == [3,1,2]
    return list(dict.fromkeys(items))
";
        let res = verify_py_snippet(bad, 10);
        assert!(!res.is_clean(), "expected self-recursive assert inside def to fail");
        assert!(!res.ran_tests, "should not report ran_tests for assert buried inside def");
    }
}
