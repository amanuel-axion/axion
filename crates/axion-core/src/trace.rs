//! Verified JSONL trajectory logger for future fine-tuning datasets.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

use std::fs::{create_dir_all, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// A single verified execution trace saved to JSONL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTrace<'a> {
    pub kind: &'a str,
    pub model: &'a str,
    pub prompt: &'a str,
    pub response: &'a str,
    pub verdict: &'a str,
    pub elapsed_ms: u64,
}

/// Default local path for verified training traces: `~/.local/share/axion/traces.jsonl`.
#[must_use]
pub fn default_trace_path() -> PathBuf {
    let base = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    base.join(".local")
        .join("share")
        .join("axion")
        .join("traces.jsonl")
}

/// Escape a string for safe inclusion inside JSON double quotes.
#[must_use]
pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out
}

/// Serialize a [`VerifiedTrace`] to a single JSONL line (without trailing newline).
#[must_use]
pub fn format_trace_jsonl(trace: &VerifiedTrace<'_>) -> String {
    format!(
        "{{\"kind\":\"{}\",\"model\":\"{}\",\"prompt\":\"{}\",\"response\":\"{}\",\"verdict\":\"{}\",\"elapsed_ms\":{}}}",
        json_escape(trace.kind),
        json_escape(trace.model),
        json_escape(trace.prompt),
        json_escape(trace.response),
        json_escape(trace.verdict),
        trace.elapsed_ms,
    )
}

/// Append a verified trace as one JSONL line, creating parent directories if missing.
///
/// # Errors
/// Returns [`io::Error`] if directory creation or file writing fails.
pub fn append_trace(path: &Path, trace: &VerifiedTrace<'_>) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            create_dir_all(parent)?;
        }
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{}", format_trace_jsonl(trace))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_and_formats_jsonl_cleanly() {
        let trace = VerifiedTrace {
            kind: "math_verify",
            model: "qwen3b",
            prompt: "Solve \"3x + 7 = 22\"",
            response: "line1\nline2\\end",
            verdict: "[math-verify: PASS]",
            elapsed_ms: 1234,
        };
        let line = format_trace_jsonl(&trace);
        assert!(line.contains("\"kind\":\"math_verify\""));
        assert!(line.contains("\\\"3x + 7 = 22\\\""));
        assert!(line.contains("line1\\nline2\\\\end"));
        assert!(line.contains("\"elapsed_ms\":1234"));
    }
}
