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

const PY_AST_CHECK: &str = r#"
import ast, sys
path = sys.argv[1]
with open(path, "r", encoding="utf-8") as fh:
    tree = ast.parse(fh.read(), filename=path)

issues = []

def is_mutable_default(node):
    if isinstance(node, (ast.List, ast.Dict, ast.Set)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "dict", "set"):
        return True
    return False

with_open_ids = set()
for node in ast.walk(tree):
    if isinstance(node, ast.With) or isinstance(node, ast.AsyncWith):
        for item in node.items:
            if isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name) and item.context_expr.func.id == "open":
                with_open_ids.add(id(item.context_expr))

for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
            if is_mutable_default(d):
                issues.append(f"AST line {node.lineno}: mutable default argument in `{node.name}` (use `None` sentinel).")
        fname = node.name.lower()
        preserves_order = ("order" in fname) or ("preserve" in fname)
        for sub in node.body:
            if isinstance(sub, ast.Assert):
                for call in ast.walk(sub.test):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == node.name:
                        issues.append(f"AST line {sub.lineno}: self-recursive `assert` calling `{node.name}(` inside `def {node.name}` causes RecursionError.")
        if preserves_order:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Attribute) and sub.func.attr == "sort":
                        has_key = any(k.arg == "key" for k in sub.keywords)
                        if not has_key:
                            issues.append(f"AST line {sub.lineno}: bare `.sort()` inside `{node.name}` destroys original order; use `list(dict.fromkeys(...))`.")
                    if isinstance(sub.func, ast.Name) and sub.func.id == "list" and len(sub.args) == 1:
                        arg = sub.args[0]
                        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "set":
                            issues.append(f"AST line {sub.lineno}: `list(set(...))` inside `{node.name}` destroys original order; use `list(dict.fromkeys(...))`.")
    if isinstance(node, ast.AsyncFunctionDef):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "sleep":
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id == "time":
                    issues.append(f"AST line {sub.lineno}: blocking `time.sleep()` inside `async def {node.name}`; use `await asyncio.sleep()`.")
    if isinstance(node, ast.ExceptHandler):
        if node.type is None:
            issues.append(f"AST line {node.lineno}: bare `except:` catches SystemExit/KeyboardInterrupt.")
        elif isinstance(node.type, ast.Name) and node.type.id == "Exception":
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                issues.append(f"AST line {node.lineno}: `except Exception: pass` silently swallows errors.")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
        if id(node) not in with_open_ids:
            issues.append(f"AST line {node.lineno}: `open()` used outside a `with` context manager.")

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
        if node.args and isinstance(node.args[0], ast.JoinedStr):
            issues.append(f"AST line {node.lineno}: f-string passed to `.execute()` risks SQL injection; use parameterized `?` placeholders.")
    if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
        if len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq) and len(node.test.comparators) == 1:
            if ast.dump(node.test.left) == ast.dump(node.test.comparators[0]):
                issues.append(f"AST line {node.lineno}: tautological `assert x == x` always passes.")

if issues:
    for msg in issues:
        print(msg, file=sys.stderr)
    sys.exit(1)
"#;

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

    // Built-in Python 3.14 AST structural check (zero external deps)
    let mut ast_cmd = Command::new("python3");
    ast_cmd.arg("-c").arg(PY_AST_CHECK).arg(&src_path);
    match run_with_timeout(&mut ast_cmd, timeout) {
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

    #[test]
    fn ast_catches_blocking_sleep_order_sort_and_typed_mutable_default() {
        let bad_async = r"
import time
async def fetch() -> None:
    time.sleep(1)
";
        let r1 = verify_py_snippet(bad_async, 10);
        assert!(!r1.is_clean(), "expected time.sleep in async def to fail");
        assert!(r1.diagnostics.contains("asyncio.sleep"));

        let bad_sort = r"
def dedup_preserve_order(items: list[int]) -> list[int]:
    out = list(dict.fromkeys(items))
    out.sort()
    return out
";
        let r2 = verify_py_snippet(bad_sort, 10);
        assert!(!r2.is_clean(), "expected .sort() in order-preserving fn to fail");
        assert!(r2.diagnostics.contains("dict.fromkeys"));

        let bad_default = r"
def append_item(x: int, buf: list[int] = []) -> list[int]:
    buf.append(x)
    return buf
";
        let r3 = verify_py_snippet(bad_default, 10);
        assert!(!r3.is_clean(), "expected typed mutable default to fail");
        assert!(r3.diagnostics.contains("mutable default"));

        let bad_open = r#"
def read_all(p: str) -> str:
    f = open(p, "r", encoding="utf-8")
    return f.read()
"#;
        let r4 = verify_py_snippet(bad_open, 10);
        assert!(!r4.is_clean(), "expected open() outside with to fail");
        assert!(r4.diagnostics.contains("with"));
    }

    #[test]
    fn all_py_kb_patterns_compile_and_pass_audit() {
        let mut failed = Vec::new();
        for pat in axion_core::py_kb::PY_PATTERNS {
            let res = verify_py_snippet(pat.code, 10);
            if !res.is_clean() {
                failed.push(format!("{}: {res:?}", pat.id));
            }
        }
        assert!(failed.is_empty(), "py_kb patterns failed verification:
{}", failed.join("
"));
    }

    #[test]
    fn ast_allows_sort_with_key_when_assert_passes() {
        let code = r"
def dedup_preserve_order(items: list[int]) -> list[int]:
    out = list(dict.fromkeys(items))
    out.sort(key=lambda x: items.index(x))
    return out

assert dedup_preserve_order([3, 1, 2, 1, 3]) == [3, 1, 2]
";
        let res = verify_py_snippet(code, 10);
        assert!(res.is_clean(), "expected sort(key=...) with passing assert to pass, got: {res:?}");
        assert!(res.ran_tests);
    }

    #[test]
    fn ast_catches_sql_fstring_and_tautological_assert() {
        let bad_sql = r#"
import sqlite3
def get_user(conn: sqlite3.Connection, uid: str) -> None:
    conn.execute(f"SELECT * FROM users WHERE id = {uid}")
"#;
        let r1 = verify_py_snippet(bad_sql, 10);
        assert!(!r1.is_clean(), "expected SQL f-string injection to fail");
        assert!(r1.diagnostics.contains("SQL injection"));

        let bad_assert = "x = 1
assert x == x
";
        let r2 = verify_py_snippet(bad_assert, 10);
        assert!(!r2.is_clean(), "expected tautological assert to fail");
        assert!(r2.diagnostics.contains("tautological"));
    }
}
