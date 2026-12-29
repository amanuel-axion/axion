use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use axion_core::sql_verify::{split_sql_statements, static_sql_audit, SqlCheckResult};

fn run_sqlite_with_timeout(sql: &str, timeout: Duration) -> Result<(bool, String), String> {
    let mut cmd = Command::new("sqlite3");
    cmd.arg("-bail")
        .arg(":memory:")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Err(format!("Failed to spawn sqlite3: {e}")),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(sql.as_bytes());
    }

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
                Err(e) => return Err(format!("Failed reading sqlite3 output: {e}")),
            },
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("sqlite3 timed out after {}s", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("sqlite3 wait error: {e}"));
            }
        }
    }
}

fn is_postgres_only(sql: &str) -> bool {
    let upper = sql.to_ascii_uppercase();
    upper.contains("FOR UPDATE")
        || upper.contains("BIGSERIAL")
        || upper.contains("SERIAL PRIMARY KEY")
        || upper.contains("TIMESTAMPTZ")
        || upper.contains("JSONB")
        || upper.contains("ILIKE")
        || upper.contains("CREATE EXTENSION")
}

/// Statically audits SQL, executes it in `sqlite3 -bail :memory:`, and runs
/// `EXPLAIN QUERY PLAN` on `SELECT` queries to warn on full table scans.
pub fn verify_sql_snippet(code: &str, timeout_secs: u64) -> SqlCheckResult {
    let static_issues = static_sql_audit(code);
    let timeout = Duration::from_secs(timeout_secs.max(1));

    // Skip SQLite execution for PostgreSQL-only DDL/locking snippets.
    if is_postgres_only(code) {
        return SqlCheckResult {
            passed: static_issues.is_empty(),
            ran_explain: false,
            warnings: vec!["PostgreSQL-specific syntax detected; skipped sqlite3 runtime execution.".to_string()],
            static_issues,
            diagnostics: String::new(),
        };
    }

    // Build script that executes all statements plus EXPLAIN QUERY PLAN for each SELECT.
    let stmts = split_sql_statements(code);
    let mut script = String::new();
    let mut has_select = false;
    for stmt in &stmts {
        let upper = stmt.trim_start().to_ascii_uppercase();
        if upper.starts_with("SELECT ") || upper.starts_with("WITH ") {
            has_select = true;
            script.push_str("EXPLAIN QUERY PLAN ");
            script.push_str(stmt);
            script.push_str(";\n");
        }
        script.push_str(stmt);
        script.push_str(";\n");
    }

    match run_sqlite_with_timeout(&script, timeout) {
        Ok((true, output)) => {
            let mut warnings = Vec::new();
            for line in output.lines() {
                if line.contains("SCAN ") {
                    warnings.push(format!("Full table scan in query plan: `{}` (add a covering/composite index).", line.trim()));
                }
            }
            SqlCheckResult {
                passed: static_issues.is_empty(),
                ran_explain: has_select,
                warnings,
                static_issues,
                diagnostics: String::new(),
            }
        }
        Ok((false, stderr)) => SqlCheckResult {
            passed: false,
            ran_explain: false,
            warnings: Vec::new(),
            static_issues,
            diagnostics: stderr,
        },
        Err(err_msg) => SqlCheckResult {
            passed: false,
            ran_explain: false,
            warnings: Vec::new(),
            static_issues,
            diagnostics: err_msg,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_sqlite_with_index_uses_index_search() {
        let sql = r"
CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL, org_id INTEGER NOT NULL);
CREATE INDEX idx_users_org_email ON users (org_id, email);
INSERT INTO users (id, email, org_id) VALUES (1, 'a@b.com', 42);
SELECT id, email FROM users WHERE org_id = 42 ORDER BY email;
";
        let res = verify_sql_snippet(sql, 10);
        assert!(res.is_clean(), "expected clean SQLite result, got: {res:?}");
        assert!(res.ran_explain);
        assert!(res.warnings.is_empty(), "expected index search without SCAN warning, got: {:?}", res.warnings);
    }

    #[test]
    fn sqlite_explain_warns_on_full_table_scan() {
        let sql = r"
CREATE TABLE events (id INTEGER PRIMARY KEY, kind TEXT NOT NULL);
INSERT INTO events (id, kind) VALUES (1, 'click');
SELECT id, kind FROM events WHERE kind = 'click';
";
        let res = verify_sql_snippet(sql, 10);
        assert!(res.is_clean(), "expected valid SQL with warning, got: {res:?}");
        assert!(res.warnings.iter().any(|w| w.contains("Full table scan")));
    }

    #[test]
    fn sqlite_catches_syntax_and_missing_table_errors() {
        let bad = "SELECT id FROM nonexistent_table;";
        let res = verify_sql_snippet(bad, 10);
        assert!(!res.is_clean(), "expected missing table error");
        assert!(res.diagnostics.contains("no such table"));
    }

    #[test]
    fn all_sql_kb_patterns_execute_on_sqlite() {
        let mut failed = Vec::new();
        for pat in axion_core::sql_kb::SQL_PATTERNS {
            let res = verify_sql_snippet(pat.code, 10);
            if !res.is_clean() {
                failed.push(format!("{}: {res:?}", pat.id));
            }
        }
        assert!(failed.is_empty(), "sql_kb patterns failed verification:\n{}", failed.join("\n"));
    }
}
