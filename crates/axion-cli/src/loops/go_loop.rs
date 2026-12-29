use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::go_verify::{static_go_audit, GoCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempGoWorkspace {
    dir: PathBuf,
}

impl TempGoWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_go_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempGoWorkspace {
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
                    } else if stdout.trim().is_empty() {
                        stderr
                    } else {
                        format!("{stdout}\n{stderr}")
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

fn prepare_go_source(code: &str, is_test: bool, has_main: bool) -> String {
    let trimmed = code.trim_start();
    if trimmed.starts_with("package ") {
        return code.to_string();
    }
    let pkg = if has_main && !is_test {
        "package main\n\n"
    } else {
        "package axioncheck\n\n"
    };
    format!("{pkg}{code}")
}

/// Statically audits `code`, runs `gofmt -e`, `go vet ./...`, and `go test -race ./...`
/// when `func Test` is present (or `go build ./...` otherwise).
pub fn verify_go_snippet(code: &str, timeout_secs: u64) -> GoCheckResult {
    let static_issues = static_go_audit(code);
    let is_test = code.contains("func Test");
    let has_main = code.contains("func main(");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempGoWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return GoCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };

    if let Err(e) = fs::write(ws.dir.join("go.mod"), "module axioncheck\n\ngo 1.26\n") {
        return GoCheckResult {
            passed: false,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write go.mod: {e}"),
        };
    }

    let filename = if is_test {
        "snippet_test.go"
    } else if has_main {
        "main.go"
    } else {
        "snippet.go"
    };
    let src_path = ws.dir.join(filename);
    let full_src = prepare_go_source(code, is_test, has_main);
    if let Err(e) = fs::write(&src_path, full_src) {
        return GoCheckResult {
            passed: false,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write Go snippet: {e}"),
        };
    }

    // 1. gofmt -e syntax check
    let mut fmt_cmd = Command::new("gofmt");
    fmt_cmd.arg("-e").arg(&src_path);
    match run_with_timeout(&mut fmt_cmd, timeout) {
        Ok((true, _)) => {}
        Ok((false, out)) | Err(out) => {
            return GoCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: out,
            };
        }
    }

    // 2. go vet ./...
    let mut vet_cmd = Command::new("go");
    vet_cmd.current_dir(&ws.dir).arg("vet").arg("./...");
    match run_with_timeout(&mut vet_cmd, timeout) {
        Ok((true, _)) => {}
        Ok((false, out)) | Err(out) => {
            return GoCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: out,
            };
        }
    }

    // 3. go test -race ./... (if tests exist) or go build ./...
    if is_test && static_issues.is_empty() {
        let mut test_cmd = Command::new("go");
        test_cmd
            .current_dir(&ws.dir)
            .arg("test")
            .arg("-race")
            .arg("./...");
        match run_with_timeout(&mut test_cmd, timeout) {
            Ok((true, _)) => {
                return GoCheckResult {
                    passed: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            Ok((false, out)) | Err(out) => {
                return GoCheckResult {
                    passed: false,
                    ran_tests: true,
                    static_issues,
                    diagnostics: out,
                };
            }
        }
    }

    let mut build_cmd = Command::new("go");
    build_cmd.current_dir(&ws.dir).arg("build").arg("./...");
    match run_with_timeout(&mut build_cmd, timeout) {
        Ok((true, _)) => GoCheckResult {
            passed: static_issues.is_empty(),
            ran_tests: false,
            static_issues,
            diagnostics: String::new(),
        },
        Ok((false, out)) | Err(out) => GoCheckResult {
            passed: false,
            ran_tests: false,
            static_issues,
            diagnostics: out,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_go_test_passes_with_race_detector() {
        let code = r#"
package axioncheck

import (
    "sync"
    "testing"
)

func TestSafeCounter(t *testing.T) {
    var mu sync.Mutex
    var wg sync.WaitGroup
    count := 0
    for i := 0; i < 4; i++ {
        wg.Add(1)
        go func() {
            defer wg.Done()
            mu.Lock()
            count++
            mu.Unlock()
        }()
    }
    wg.Wait()
    if count != 4 {
        t.Fatalf("expected 4, got %d", count)
    }
}
"#;
        let res = verify_go_snippet(code, 30);
        assert!(res.is_clean(), "expected clean Go race test to pass, got: {res:?}");
        assert!(res.ran_tests);
    }

    #[test]
    fn race_detector_catches_real_data_race() {
        let racy = r#"
package axioncheck

import (
    "sync"
    "testing"
)

func TestDataRace(t *testing.T) {
    var wg sync.WaitGroup
    x := 0
    wg.Add(2)
    go func() {
        defer wg.Done()
        x++
    }()
    go func() {
        defer wg.Done()
        x++
    }()
    wg.Wait()
}
"#;
        let res = verify_go_snippet(racy, 30);
        assert!(!res.is_clean(), "expected race detector to catch data race");
        assert!(res.diagnostics.contains("DATA RACE"), "diagnostics: {}", res.diagnostics);
    }

    #[test]
    fn go_vet_catches_printf_mismatch() {
        let bad = r#"
package main

import "fmt"

func main() {
    fmt.Printf("%d\n", "not-an-int")
}
"#;
        let res = verify_go_snippet(bad, 30);
        assert!(!res.is_clean(), "expected go vet to catch printf mismatch");
    }

    #[test]
    fn all_go_kb_patterns_vet_and_build_cleanly() {
        let mut failed = Vec::new();
        for pat in axion_core::go_kb::GO_PATTERNS {
            let res = verify_go_snippet(pat.code, 30);
            if !res.is_clean() {
                failed.push(format!("{}: {res:?}", pat.id));
            }
        }
        assert!(failed.is_empty(), "go_kb patterns failed verification:\n{}", failed.join("\n"));
    }
}
