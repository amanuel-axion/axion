//! Axion's curated Senior SQL (PostgreSQL & SQLite) pattern library and `<0.1 ms` retriever.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Every entry is auto-audited
//! against [`crate::sql_verify::static_sql_audit`].

/// Mastery category from Pillar 5 (SQL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlLayer {
    /// Composite, covering, partial, and expression indexes.
    Indexing,
    /// CTEs (`WITH ... AS`), window functions, and upserts.
    Analytics,
    /// ACID transactions, locking (`BEGIN IMMEDIATE`, `FOR UPDATE`), and safe writes.
    Transactions,
    /// SQLite WAL pragmas, `STRICT` tables, keyset pagination, and local RAG schema.
    PragmasSchema,
}

/// A single verified SQL building block in Axion's local library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqlPattern {
    pub id: &'static str,
    pub title: &'static str,
    pub layer: SqlLayer,
    pub keywords: &'static [&'static str],
    pub code: &'static str,
}

/// Curated library of 20 verified Senior SQL (PostgreSQL & SQLite) patterns.
pub const SQL_PATTERNS: &[SqlPattern] = &[
    // --- 1. Indexing (5) ---
    SqlPattern {
        id: "composite_covering_index",
        title: "Composite covering index matching WHERE and ORDER BY order",
        layer: SqlLayer::Indexing,
        keywords: &["index", "composite", "covering", "where", "order", "scan"],
        code: r"CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    org_id INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    kind TEXT NOT NULL
);
CREATE INDEX idx_events_org_created_kind ON events (org_id, created_at DESC, kind);
SELECT id, created_at, kind
FROM events
WHERE org_id = 42
ORDER BY created_at DESC;",
    },
    SqlPattern {
        id: "partial_active_index",
        title: "Partial index covering only active rows",
        layer: SqlLayer::Indexing,
        keywords: &["partial", "index", "active", "status", "filter"],
        code: r"CREATE TABLE jobs (
    id INTEGER PRIMARY KEY,
    status TEXT NOT NULL,
    run_at INTEGER NOT NULL
);
CREATE INDEX idx_jobs_pending ON jobs (run_at) WHERE status = 'pending';
SELECT id, run_at
FROM jobs
WHERE status = 'pending'
ORDER BY run_at ASC;",
    },
    SqlPattern {
        id: "unique_email_constraint",
        title: "Unique indexed constraint for case-insensitive user emails",
        layer: SqlLayer::Indexing,
        keywords: &["unique", "email", "constraint", "users", "index"],
        code: r"CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL COLLATE NOCASE UNIQUE
);
INSERT INTO users (id, email) VALUES (1, 'Alice@Example.com');
SELECT id, email FROM users WHERE email = 'alice@example.com';",
    },
    SqlPattern {
        id: "expression_lower_index",
        title: "Expression index for case-insensitive lookup without full scan",
        layer: SqlLayer::Indexing,
        keywords: &["expression", "lower", "index", "insensitive", "lookup"],
        code: r"CREATE TABLE accounts (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL
);
CREATE INDEX idx_accounts_lower_user ON accounts (lower(username));
SELECT id, username FROM accounts WHERE lower(username) = 'aman';",
    },
    SqlPattern {
        id: "foreign_key_join_index",
        title: "Indexed foreign key preventing slow join scans",
        layer: SqlLayer::Indexing,
        keywords: &["foreign", "join", "index", "orders", "users"],
        code: r"PRAGMA foreign_keys = ON;
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    total_cents INTEGER NOT NULL
);
CREATE INDEX idx_orders_user_id ON orders (user_id);
SELECT u.id, u.name, o.total_cents
FROM users u
JOIN orders o ON o.user_id = u.id
WHERE u.id = 1;",
    },
    // --- 2. CTEs & Window Functions (5) ---
    SqlPattern {
        id: "cte_top_per_group_row_number",
        title: "Top-1 per group using CTE and ROW_NUMBER() window function",
        layer: SqlLayer::Analytics,
        keywords: &["cte", "with", "row_number", "window", "group", "latest", "top"],
        code: r"CREATE TABLE readings (
    id INTEGER PRIMARY KEY,
    sensor_id INTEGER NOT NULL,
    ts INTEGER NOT NULL,
    temp_c REAL NOT NULL
);
INSERT INTO readings (sensor_id, ts, temp_c) VALUES (1, 10, 42.5), (1, 20, 44.0), (2, 15, 39.2);
WITH ranked AS (
    SELECT sensor_id, ts, temp_c,
           ROW_NUMBER() OVER (PARTITION BY sensor_id ORDER BY ts DESC) AS rn
    FROM readings
)
SELECT sensor_id, ts, temp_c FROM ranked WHERE rn = 1;",
    },
    SqlPattern {
        id: "window_running_total",
        title: "Running cumulative total with SUM() OVER window frame",
        layer: SqlLayer::Analytics,
        keywords: &["running", "total", "cumulative", "sum", "window", "over"],
        code: r"CREATE TABLE ledger (
    id INTEGER PRIMARY KEY,
    day INTEGER NOT NULL,
    amount_cents INTEGER NOT NULL
);
INSERT INTO ledger (day, amount_cents) VALUES (1, 500), (2, -120), (3, 300);
SELECT day, amount_cents,
       SUM(amount_cents) OVER (ORDER BY day ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS balance_cents
FROM ledger
ORDER BY day;",
    },
    SqlPattern {
        id: "window_lag_delta",
        title: "Period-over-period delta using LAG() window function",
        layer: SqlLayer::Analytics,
        keywords: &["lag", "lead", "delta", "diff", "previous", "window"],
        code: r"CREATE TABLE metrics (
    day INTEGER PRIMARY KEY,
    tok_per_sec REAL NOT NULL
);
INSERT INTO metrics (day, tok_per_sec) VALUES (1, 12.5), (2, 16.2), (3, 18.0);
SELECT day, tok_per_sec,
       tok_per_sec - LAG(tok_per_sec, 1, tok_per_sec) OVER (ORDER BY day) AS delta
FROM metrics
ORDER BY day;",
    },
    SqlPattern {
        id: "window_rank_leaderboard",
        title: "Leaderboard ranking using RANK() window function",
        layer: SqlLayer::Analytics,
        keywords: &["rank", "dense_rank", "leaderboard", "window", "score"],
        code: r"CREATE TABLE bench (
    model TEXT PRIMARY KEY,
    tok_s REAL NOT NULL
);
INSERT INTO bench (model, tok_s) VALUES ('mamba2', 102.2), ('olmoe', 16.3), ('llama1b', 16.2);
SELECT model, tok_s, RANK() OVER (ORDER BY tok_s DESC) AS rnk
FROM bench
ORDER BY rnk;",
    },
    SqlPattern {
        id: "upsert_on_conflict_do_update",
        title: "Idempotent UPSERT using INSERT ... ON CONFLICT DO UPDATE",
        layer: SqlLayer::Analytics,
        keywords: &["upsert", "conflict", "insert", "update", "idempotent"],
        code: r"CREATE TABLE kv_cache (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
INSERT INTO kv_cache (k, v, updated_at)
VALUES ('theme', 'dark', 100)
ON CONFLICT(k) DO UPDATE SET v = excluded.v, updated_at = excluded.updated_at;",
    },
    // --- 3. ACID Transactions & Concurrency (5) ---
    SqlPattern {
        id: "sqlite_begin_immediate_tx",
        title: "SQLite write transaction with BEGIN IMMEDIATE preventing SQLITE_BUSY upgrades",
        layer: SqlLayer::Transactions,
        keywords: &["begin", "immediate", "transaction", "acid", "sqlite", "lock"],
        code: r"CREATE TABLE wallets (id INTEGER PRIMARY KEY, balance_cents INTEGER NOT NULL CHECK (balance_cents >= 0));
INSERT INTO wallets (id, balance_cents) VALUES (1, 1000), (2, 200);
BEGIN IMMEDIATE;
UPDATE wallets SET balance_cents = balance_cents - 100 WHERE id = 1 AND balance_cents >= 100;
UPDATE wallets SET balance_cents = balance_cents + 100 WHERE id = 2;
COMMIT;",
    },
    SqlPattern {
        id: "postgres_select_for_update",
        title: "PostgreSQL row-level locking with SELECT ... FOR UPDATE SKIP LOCKED",
        layer: SqlLayer::Transactions,
        keywords: &["postgres", "postgresql", "for update", "skip locked", "queue", "lock"],
        code: r"BEGIN;
SELECT id, payload
FROM job_queue
WHERE status = 'pending'
ORDER BY id ASC
LIMIT 1
FOR UPDATE SKIP LOCKED;
UPDATE job_queue SET status = 'running' WHERE id = 1;
COMMIT;",
    },
    SqlPattern {
        id: "idempotent_insert_or_ignore",
        title: "Idempotent event ingestion with ON CONFLICT DO NOTHING",
        layer: SqlLayer::Transactions,
        keywords: &["idempotent", "ignore", "dedup", "conflict", "nothing"],
        code: r"CREATE TABLE audit_events (
    event_id TEXT PRIMARY KEY,
    action TEXT NOT NULL
);
INSERT INTO audit_events (event_id, action) VALUES ('evt_1', 'login')
ON CONFLICT(event_id) DO NOTHING;",
    },
    SqlPattern {
        id: "soft_delete_with_where",
        title: "Safe soft-delete UPDATE with explicit WHERE clause",
        layer: SqlLayer::Transactions,
        keywords: &["delete", "soft", "update", "where", "safe", "archive"],
        code: r"CREATE TABLE notes (
    id INTEGER PRIMARY KEY,
    body TEXT NOT NULL,
    deleted_at INTEGER
);
INSERT INTO notes (id, body, deleted_at) VALUES (1, 'hello', NULL);
UPDATE notes SET deleted_at = 1700000000 WHERE id = 1 AND deleted_at IS NULL;",
    },
    SqlPattern {
        id: "bounded_delete_with_where",
        title: "Safe cleanup DELETE scoped strictly by WHERE timestamp cutoff",
        layer: SqlLayer::Transactions,
        keywords: &["delete", "cleanup", "expire", "ttl", "where"],
        code: r"CREATE TABLE sessions (
    id INTEGER PRIMARY KEY,
    expires_at INTEGER NOT NULL
);
CREATE INDEX idx_sessions_exp ON sessions (expires_at);
DELETE FROM sessions WHERE expires_at < 1700000000;",
    },
    // --- 4. SQLite Production Pragmas & Schema (5) ---
    SqlPattern {
        id: "sqlite_wal_prod_pragmas",
        title: "Production SQLite WAL, synchronous NORMAL, busy_timeout, and foreign keys",
        layer: SqlLayer::PragmasSchema,
        keywords: &["pragma", "wal", "sqlite", "synchronous", "foreign_keys", "busy_timeout", "journal"],
        code: r"PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;",
    },
    SqlPattern {
        id: "sqlite_fts5_local_rag",
        title: "SQLite FTS5 virtual table for fast local BM25 RAG search",
        layer: SqlLayer::PragmasSchema,
        keywords: &["fts5", "search", "rag", "bm25", "fulltext", "virtual"],
        code: r"CREATE VIRTUAL TABLE docs_fts USING fts5(title, body, tokenize = 'porter');
INSERT INTO docs_fts (title, body) VALUES ('axion', 'pure rust cpu inference engine');
SELECT title, bm25(docs_fts) AS score
FROM docs_fts
WHERE docs_fts MATCH 'rust'
ORDER BY score;",
    },
    SqlPattern {
        id: "strict_typed_table_sqlite",
        title: "SQLite STRICT table enforcing column types and CHECK constraints",
        layer: SqlLayer::PragmasSchema,
        keywords: &["strict", "schema", "check", "constraint", "types", "table"],
        code: r"CREATE TABLE traces (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL CHECK (elapsed_ms >= 0),
    passed INTEGER NOT NULL CHECK (passed IN (0, 1))
) STRICT;",
    },
    SqlPattern {
        id: "pagination_keyset_cursor",
        title: "O(log n) keyset cursor pagination instead of slow OFFSET",
        layer: SqlLayer::PragmasSchema,
        keywords: &["pagination", "cursor", "keyset", "offset", "limit"],
        code: r"CREATE TABLE messages (
    id INTEGER PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    body TEXT NOT NULL
);
CREATE INDEX idx_messages_chat_id ON messages (chat_id, id DESC);
SELECT id, body
FROM messages
WHERE chat_id = 7 AND id < 500
ORDER BY id DESC
LIMIT 20;",
    },
    SqlPattern {
        id: "json_extract_sqlite",
        title: "Typed JSON field extraction using SQLite json_extract",
        layer: SqlLayer::PragmasSchema,
        keywords: &["json", "json_extract", "payload", "extract", "metadata"],
        code: r#"CREATE TABLE logs (
    id INTEGER PRIMARY KEY,
    meta TEXT NOT NULL CHECK (json_valid(meta))
);
INSERT INTO logs (id, meta) VALUES (1, '{"model":"olmoe","tok_s":16.3}');
SELECT id, json_extract(meta, '$.model') AS model
FROM logs
WHERE id = 1;"#,
    },
];

/// Detect whether `prompt` asks for SQL (PostgreSQL / SQLite) code.
#[must_use]
pub fn is_sql_prompt(prompt: &str) -> bool {
    const STRONG: &[&str] = &[
        "sql",
        "sqlite",
        "postgres",
        "postgresql",
        "cte",
        "window function",
        "row_number",
        "upsert",
        "on conflict",
        "pragma journal_mode",
        "fts5",
        "explain query plan",
        "select ",
        "create table",
        "create index",
    ];
    let lower = prompt.to_ascii_lowercase();
    STRONG.iter().any(|k| lower.contains(k))
}

/// Retrieve top-`k` SQL patterns by keyword overlap score.
#[must_use]
pub fn retrieve_sql_patterns(query: &str, top_k: usize) -> Vec<&'static SqlPattern> {
    if top_k == 0 {
        return Vec::new();
    }
    let lower = query.to_ascii_lowercase();
    let mut scored: Vec<(usize, &'static SqlPattern)> = SQL_PATTERNS
        .iter()
        .map(|pat| {
            let mut score = 0usize;
            for kw in pat.keywords {
                if lower.contains(kw) {
                    score += 2;
                }
            }
            if lower.contains(&pat.id.replace('_', " ")) {
                score += 4;
            }
            (score, pat)
        })
        .filter(|(s, _)| *s > 0)
        .collect();
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().take(top_k).map(|(_, p)| p).collect()
}

/// Format retrieved SQL patterns as a concise prompt context block.
#[must_use]
pub fn format_sql_context(pats: &[&SqlPattern]) -> String {
    if pats.is_empty() {
        return String::new();
    }
    let mut out = String::from("Verified SQL reference pattern:\n");
    for pat in pats {
        out.push_str("-- Pattern: ");
        out.push_str(pat.id);
        out.push_str(" (");
        out.push_str(pat.title);
        out.push_str(")\n```sql\n");
        out.push_str(pat.code);
        out.push_str("\n```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_sql_library_patterns_pass_static_audit() {
        assert_eq!(SQL_PATTERNS.len(), 20);
        for pat in SQL_PATTERNS {
            let issues = crate::sql_verify::static_sql_audit(pat.code);
            assert_eq!(
                issues,
                Vec::<String>::new(),
                "SQL pattern `{}` failed static audit: {issues:?}",
                pat.id
            );
        }
    }

    #[test]
    fn retrieves_and_detects_sql_prompts() {
        assert!(is_sql_prompt("Write a SQLite WAL pragma configuration"));
        assert!(is_sql_prompt("Write a PostgreSQL CTE with ROW_NUMBER()"));
        assert!(!is_sql_prompt("Write a Rust function using HashSet"));

        let w = retrieve_sql_patterns("SQLite WAL pragma journal_mode", 1);
        assert_ne!(w, [] as [&SqlPattern; 0]);
        assert_eq!(w[0].id, "sqlite_wal_prod_pragmas");

        let c = retrieve_sql_patterns("SQL CTE ROW_NUMBER window function top per group", 1);
        assert_ne!(c, [] as [&SqlPattern; 0]);
        assert_eq!(c[0].id, "cte_top_per_group_row_number");
    }
}
