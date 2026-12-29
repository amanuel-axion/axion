use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::zig_verify::{static_zig_audit, ZigCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempZigWorkspace {
    dir: PathBuf,
}

impl TempZigWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_zig_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempZigWorkspace {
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

/// Statically audits `code` and runs `zig test` (when `test "` is present, enabling
/// `std.testing.allocator` leak detection) or `zig build-obj -O ReleaseSafe`.
pub fn verify_zig_snippet(code: &str, timeout_secs: u64) -> ZigCheckResult {
    let static_issues = static_zig_audit(code);
    let has_tests = code.contains("test \"");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempZigWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return ZigCheckResult {
                passed: false,
                ran_tests: has_tests,
                static_issues,
                compiler_stderr: format!("Temp workspace error: {e}"),
            };
        }
    };

    let src_path = ws.dir.join("snippet.zig");
    if let Err(e) = fs::write(&src_path, code) {
        return ZigCheckResult {
            passed: false,
            ran_tests: has_tests,
            static_issues,
            compiler_stderr: format!("Failed to write snippet: {e}"),
        };
    }

    let mut zig = Command::new("zig");
    zig.current_dir(&ws.dir);
    if has_tests {
        zig.arg("test").arg(&src_path);
    } else {
        let obj_path = ws.dir.join("snippet.o");
        zig.arg("build-obj")
            .arg("-O")
            .arg("ReleaseSafe")
            .arg(format!("-femit-bin={}", obj_path.display()))
            .arg(&src_path);
    }

    match run_with_timeout(&mut zig, timeout) {
        Ok((ok, stderr)) => ZigCheckResult {
            passed: ok && static_issues.is_empty(),
            ran_tests: has_tests,
            static_issues,
            compiler_stderr: stderr,
        },
        Err(err_msg) => ZigCheckResult {
            passed: false,
            ran_tests: has_tests,
            static_issues,
            compiler_stderr: err_msg,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_zig_test_passes_with_leak_detector() {
        let code = r#"
const std = @import("std");

pub fn sumSlice(xs: []const i32) i64 {
    var total: i64 = 0;
    for (xs) |x| {
        total += x;
    }
    return total;
}

test "sumSlice allocates and frees cleanly" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(i32, 3);
    defer allocator.free(buf);
    buf[0] = 10;
    buf[1] = 20;
    buf[2] = 12;
    try std.testing.expectEqual(@as(i64, 42), sumSlice(buf));
}
"#;
        let res = verify_zig_snippet(code, 30);
        assert!(res.is_clean(), "expected clean Zig result, got: {res:?}");
        assert!(res.ran_tests);
    }

    #[test]
    fn zig_testing_allocator_catches_real_memory_leak() {
        let leak = r#"
const std = @import("std");

test "intentional leak" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 4);
    buf[0] = 1;
    try std.testing.expectEqual(@as(u8, 1), buf[0]);
}
"#;
        let res = verify_zig_snippet(leak, 30);
        assert!(!res.is_clean(), "zig test should catch memory leak");
    }
}
