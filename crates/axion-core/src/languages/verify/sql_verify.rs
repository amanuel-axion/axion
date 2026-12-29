//! Static SQL safety, performance, and anti-pattern auditor (PostgreSQL & SQLite).
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Result of running static SQL audit + `sqlite3 :memory:` execution + `EXPLAIN QUERY PLAN`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlCheckResult {
    /// Whether static audit and SQLite execution succeeded.
    pub passed: bool,
    /// Whether `EXPLAIN QUERY PLAN` ran for at least one `SELECT`.
    pub ran_explain: bool,
    /// Non-fatal planner warnings (e.g., full table `SCAN`).
    pub warnings: Vec<String>,
    /// Violations returned by [`static_sql_audit`].
    pub static_issues: Vec<String>,
    /// Combined `sqlite3` diagnostics on failure.
    pub diagnostics: String,
}

impl SqlCheckResult {
    /// True when both static audit and `sqlite3` execution succeeded.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.passed && self.static_issues.is_empty()
    }
}

/// Extract the first closed ```` ```sql ````, ```` ```sqlite ````, or ```` ```postgres ```` block.
#[must_use]
pub fn extract_sql_block(text: &str) -> Option<String> {
    let mut in_block = false;
    let mut buf = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !in_block {
            let lower = trimmed.to_ascii_lowercase();
            if lower == "```sql"
                || lower == "```sqlite"
                || lower == "```postgres"
                || lower == "```postgresql"
            {
                in_block = true;
            }
        } else if trimmed.starts_with("```") {
            let code = buf.join("\n");
            return if code.trim().is_empty() {
                None
            } else {
                Some(code)
            };
        } else {
            buf.push(line);
        }
    }
    None
}

/// Strip `-- ...` and `/* ... */` SQL comments while preserving `'...'` string literals.
#[must_use]
pub fn strip_sql_comments(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    let mut in_squote = false;
    let mut in_line_comment = false;
    let mut in_block_comment = false;

    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();

        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if in_block_comment {
            if b == b'*' && next == Some(b'/') {
                in_block_comment = false;
                i += 2;
            } else {
                if b == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if in_squote {
            out.push(b as char);
            if b == b'\'' {
                if next == Some(b'\'') {
                    out.push('\'');
                    i += 2;
                    continue;
                }
                in_squote = false;
            }
            i += 1;
            continue;
        }

        if b == b'-' && next == Some(b'-') {
            in_line_comment = true;
            i += 2;
            continue;
        }
        if b == b'/' && next == Some(b'*') {
            in_block_comment = true;
            i += 2;
            continue;
        }
        if b == b'\'' {
            in_squote = true;
            out.push('\'');
            i += 1;
            continue;
        }

        out.push(b as char);
        i += 1;
    }
    out
}

/// Split SQL text into individual statements on `;` outside single-quoted literals.
#[must_use]
pub fn split_sql_statements(code: &str) -> Vec<String> {
    let cleaned = strip_sql_comments(code);
    let mut stmts = Vec::new();
    let mut cur = String::new();
    let bytes = cleaned.as_bytes();
    let mut i = 0;
    let mut in_squote = false;

    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        if in_squote {
            cur.push(b as char);
            if b == b'\'' {
                if next == Some(b'\'') {
                    cur.push('\'');
                    i += 2;
                    continue;
                }
                in_squote = false;
            }
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_squote = true;
            cur.push('\'');
        } else if b == b';' {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                stmts.push(trimmed.to_string());
            }
            cur.clear();
        } else {
            cur.push(b as char);
        }
        i += 1;
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        stmts.push(tail.to_string());
    }
    stmts
}

fn contains_word(haystack_upper: &str, word: &str) -> bool {
    let bytes = haystack_upper.as_bytes();
    let w = word.as_bytes();
    let mut pos = 0;
    while pos + w.len() <= bytes.len() {
        if let Some(rel) = haystack_upper[pos..].find(word) {
            let start = pos + rel;
            let end = start + w.len();
            let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric() && bytes[start - 1] != b'_';
            let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_';
            if left_ok && right_ok {
                return true;
            }
            pos = start + 1;
        } else {
            break;
        }
    }
    false
}

/// Statically audit SQL statements for destructive queries, `SELECT *`, interpolation, and Cartesian joins.
#[must_use]
pub fn static_sql_audit(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let stmts = split_sql_statements(code);

    for stmt in stmts {
        let norm: String = stmt.split_whitespace().collect::<Vec<_>>().join(" ");
        let upper = norm.to_ascii_uppercase();

        if upper.starts_with("DROP TABLE")
            || upper.starts_with("DROP DATABASE")
            || upper.starts_with("TRUNCATE ")
            || upper == "TRUNCATE"
        {
            issues.push("Destructive DDL (`DROP TABLE` / `DROP DATABASE` / `TRUNCATE`) is blocked in generated SQL.".to_string());
        }
        if upper.starts_with("DELETE FROM") && !contains_word(&upper, "WHERE") {
            issues.push("Destructive `DELETE FROM` without a `WHERE` clause is blocked.".to_string());
        }
        if upper.starts_with("UPDATE ")
            && contains_word(&upper, "SET")
            && !contains_word(&upper, "WHERE")
        {
            issues.push("Destructive `UPDATE ... SET` without a `WHERE` clause is blocked.".to_string());
        }
        if upper.contains("SELECT *") || upper.contains("SELECT DISTINCT *") {
            issues.push("Avoid `SELECT *`; specify explicit column names.".to_string());
        }
        if upper.contains("CROSS JOIN") {
            issues.push("Cartesian `CROSS JOIN` detected; use an explicit `JOIN ... ON` condition.".to_string());
        } else if contains_word(&upper, "JOIN")
            && !contains_word(&upper, "ON")
            && !contains_word(&upper, "USING")
            && !upper.contains("NATURAL JOIN")
        {
            issues.push("`JOIN` missing explicit `ON` / `USING` condition.".to_string());
        }
        if stmt.contains("'%s'")
            || stmt.contains("\"%s\"")
            || stmt.contains("{}")
            || stmt.contains("${")
        {
            issues.push("String interpolation placeholder (`%s`/`{}`/`${`) detected; use parameterized `$1`/`?` bindings.".to_string());
        }
    }

    issues
}

/// Format a [`SqlCheckResult`] into a concise verdict + warnings/diagnostics block.
#[must_use]
pub fn format_sql_feedback(res: &SqlCheckResult) -> String {
    if res.is_clean() {
        let mut out = if res.ran_explain {
            "[sql-verify: PASS (sqlite3 :memory: + query plan)]".to_string()
        } else {
            "[sql-verify: PASS (sqlite3 :memory:)]".to_string()
        };
        for w in &res.warnings {
            out.push_str("\n[sql-warn] ");
            out.push_str(w);
        }
        return out;
    }

    let mut out = String::from("[sql-verify: FAIL]");
    if !res.static_issues.is_empty() {
        out.push_str("\nStatic safety/anti-pattern violations:");
        for issue in &res.static_issues {
            out.push_str("\n- ");
            out.push_str(issue);
        }
    }
    if !res.diagnostics.trim().is_empty() {
        out.push_str("\nSQL diagnostics:\n");
        out.push_str(res.diagnostics.trim());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_sql_block() {
        let txt = "Query:\n```sql\nSELECT id FROM users;\n```\n";
        assert!(extract_sql_block(txt).is_some());
        assert!(extract_sql_block("```postgres\nSELECT 1;\n```").is_some());
        assert!(extract_sql_block("```sql\nunclosed").is_none());
    }

    #[test]
    fn catches_destructive_and_antipattern_sql() {
        let bad = r"
DELETE FROM users;
UPDATE users SET active = 0;
DROP TABLE sessions;
SELECT * FROM users WHERE name = '%s';
SELECT u.id FROM users u CROSS JOIN orders o;
";
        let issues = static_sql_audit(bad);
        assert!(issues.iter().any(|i| i.contains("DELETE FROM")));
        assert!(issues.iter().any(|i| i.contains("UPDATE ... SET")));
        assert!(issues.iter().any(|i| i.contains("DROP TABLE")));
        assert!(issues.iter().any(|i| i.contains("SELECT *")));
        assert!(issues.iter().any(|i| i.contains("interpolation")));
        assert!(issues.iter().any(|i| i.contains("CROSS JOIN")));
    }

    #[test]
    fn clean_sql_passes_static_audit() {
        let good = r"
-- Never use SELECT * or DROP TABLE
CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE);
SELECT COUNT(*) FROM users;
SELECT u.id, u.email FROM users u JOIN orders o ON o.user_id = u.id WHERE u.id = ?;
DELETE FROM users WHERE id = ?;
UPDATE users SET email = ? WHERE id = ?;
";
        assert_eq!(static_sql_audit(good), Vec::<String>::new());
    }
}
