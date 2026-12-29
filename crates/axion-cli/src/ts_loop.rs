use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axion_core::ts_verify::{static_ts_audit, TsCheckResult};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempTsWorkspace {
    dir: PathBuf,
}

impl TempTsWorkspace {
    fn new() -> std::io::Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "axion_ts_verify_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for TempTsWorkspace {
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

/// Statically audits `code`, runs `tsc --noEmit --strict --noUncheckedIndexedAccess --exactOptionalPropertyTypes`,
/// and runs `node --experimental-strip-types` when `node:assert` tests are present.
pub fn verify_ts_snippet(code: &str, timeout_secs: u64) -> TsCheckResult {
    let static_issues = static_ts_audit(code);
    let has_tests = code.contains("node:assert")
        || code.contains("assert.strictEqual(")
        || code.contains("assert.deepStrictEqual(")
        || code.contains("assert.equal(");
    let timeout = Duration::from_secs(timeout_secs.max(1));

    let ws = match TempTsWorkspace::new() {
        Ok(w) => w,
        Err(e) => {
            return TsCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: format!("Temp workspace error: {e}"),
            };
        }
    };

    let filename = if has_tests { "snippet.mts" } else { "snippet.ts" };
    let src_path = ws.dir.join(filename);
    if let Err(e) = fs::write(&src_path, code) {
        return TsCheckResult {
            passed: false,
            ran_tests: false,
            static_issues,
            diagnostics: format!("Failed to write TypeScript snippet: {e}"),
        };
    }

    let mut tsc_cmd = Command::new("tsc");
    if has_tests {
        let dts = r"declare module 'node:assert/strict' {
  const assert: {
    strictEqual<T>(actual: T, expected: T, message?: string): void;
    deepStrictEqual<T>(actual: T, expected: T, message?: string): void;
    equal<T>(actual: T, expected: T, message?: string): void;
    ok(value: unknown, message?: string): void;
  };
  export default assert;
}
";
        let dts_path = ws.dir.join("node_assert.d.ts");
        let _ = fs::write(&dts_path, dts);
        tsc_cmd.arg(&dts_path);
    }
    tsc_cmd
        .arg("--noEmit")
        .arg("--strict")
        .arg("--noUncheckedIndexedAccess")
        .arg("--exactOptionalPropertyTypes")
        .arg("--target")
        .arg("ES2022")
        .arg("--module")
        .arg("ESNext")
        .arg("--moduleResolution")
        .arg("bundler")
        .arg("--skipLibCheck")
        .arg(&src_path);
    match run_with_timeout(&mut tsc_cmd, timeout) {
        Ok((true, _)) => {}
        Ok((false, out)) | Err(out) => {
            return TsCheckResult {
                passed: false,
                ran_tests: false,
                static_issues,
                diagnostics: out,
            };
        }
    }

    if has_tests && static_issues.is_empty() {
        let mut node_cmd = Command::new("node");
        node_cmd.arg("--experimental-strip-types").arg(&src_path);
        match run_with_timeout(&mut node_cmd, timeout) {
            Ok((true, _)) => {
                return TsCheckResult {
                    passed: true,
                    ran_tests: true,
                    static_issues,
                    diagnostics: String::new(),
                };
            }
            Ok((false, out)) | Err(out) => {
                return TsCheckResult {
                    passed: false,
                    ran_tests: true,
                    static_issues,
                    diagnostics: out,
                };
            }
        }
    }

    TsCheckResult {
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
    fn strict_tsc_catches_unchecked_indexed_access() {
        let bad = r"
export function firstUpper(items: string[]): string {
    return items[0].toUpperCase();
}
";
        let res = verify_ts_snippet(bad, 20);
        assert!(!res.is_clean(), "expected noUncheckedIndexedAccess to catch items[0]");
        assert!(res.diagnostics.contains("possibly 'undefined'"), "diagnostics: {}", res.diagnostics);
    }

    #[test]
    fn clean_discriminated_union_and_branded_types_pass() {
        let good = r"
type Brand<K, T> = K & { readonly __brand: T };
export type UserId = Brand<string, 'UserId'>;

export type State<T> =
    | { status: 'loading' }
    | { status: 'ok'; data: T }
    | { status: 'err'; error: Error };

function assertNever(x: never): never {
    throw new Error(`Unhandled variant: ${String(x)}`);
}

export function render<T>(s: State<T>): string {
    switch (s.status) {
        case 'loading': return 'loading';
        case 'ok': return 'ok';
        case 'err': return s.error.message;
        default: return assertNever(s);
    }
}
";
        let res = verify_ts_snippet(good, 20);
        assert!(res.is_clean(), "expected strict TS union/brand to pass, got: {res:?}");
    }

    #[test]
    fn runtime_node_assert_executes_and_catches_failure() {
        let bad_run = r"
import assert from 'node:assert/strict';
assert.strictEqual(1 + 1, 3);
";
        let res = verify_ts_snippet(bad_run, 20);
        assert!(!res.is_clean(), "expected failing node:assert to fail");
        assert!(res.ran_tests);
    }

    #[test]
    fn all_ts_kb_patterns_pass_strict_tsc() {
        let mut failed = Vec::new();
        for pat in axion_core::ts_kb::TS_PATTERNS {
            let res = verify_ts_snippet(pat.code, 20);
            if !res.is_clean() {
                failed.push(format!("{}: {res:?}", pat.id));
            }
        }
        assert!(failed.is_empty(), "ts_kb patterns failed strict tsc:\n{}", failed.join("\n"));
    }
}
