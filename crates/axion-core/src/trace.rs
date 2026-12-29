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

/// Summary counts produced by [`export_sft_dataset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SftExportStats {
    pub rust_patterns: usize,
    pub c_patterns: usize,
    pub cpp_patterns: usize,
    pub zig_patterns: usize,
    pub asm_patterns: usize,
    pub py_patterns: usize,
    pub go_patterns: usize,
    pub sql_patterns: usize,
    pub ts_patterns: usize,
    pub js_patterns: usize,
    pub swift_patterns: usize,
    pub kt_patterns: usize,
    pub java_patterns: usize,
    pub cs_patterns: usize,
    pub sh_patterns: usize,
    pub knowledge_cards: usize,
    pub verified_traces: usize,
}

impl SftExportStats {
    /// Total chat-SFT examples written.
    #[must_use]
    pub const fn total(self) -> usize {
        self.rust_patterns + self.c_patterns + self.cpp_patterns + self.zig_patterns + self.asm_patterns + self.py_patterns + self.go_patterns + self.sql_patterns + self.ts_patterns + self.js_patterns
            + self.swift_patterns
            + self.kt_patterns
            + self.java_patterns
            + self.cs_patterns
            + self.sh_patterns + self.knowledge_cards + self.verified_traces
    }
}

/// Format a single chat-SFT training example as OpenAI/Axolotl JSONL (no trailing newline).
#[must_use]
pub fn format_sft_pair_jsonl(system: &str, user: &str, assistant: &str, source: &str) -> String {
    format!(
        "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}}],\"source\":\"{}\"}}",
        json_escape(system),
        json_escape(user),
        json_escape(assistant),
        json_escape(source),
    )
}

/// Extract a JSON string field value produced by [`format_trace_jsonl`].
#[must_use]
pub fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = line.find(&needle)? + needle.len();
    let rest = line.get(start..)?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(code)?);
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

/// Export curated `rust_kb` patterns, `knowledge_kb` cards, and verified JSONL traces
/// into a single chat-format SFT JSONL file ready for QLoRA/SFT fine-tuning.
///
/// # Errors
/// Returns [`io::Error`] if reading traces or writing the output file fails.
pub fn export_sft_dataset(trace_path: &Path, out_path: &Path) -> io::Result<SftExportStats> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            create_dir_all(parent)?;
        }
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(out_path)?);
    let mut stats = SftExportStats {
        rust_patterns: 0,
        c_patterns: 0,
        cpp_patterns: 0,
        zig_patterns: 0,
        asm_patterns: 0,
        py_patterns: 0,
        go_patterns: 0,
        sql_patterns: 0,
        ts_patterns: 0,
        js_patterns: 0,
        swift_patterns: 0,
        kt_patterns: 0,
        java_patterns: 0,
        cs_patterns: 0,
        sh_patterns: 0,
        knowledge_cards: 0,
        verified_traces: 0,
    };

    let rust_sys = "You are Axion's senior Rust engineer. Write idiomatic, panic-free Rust code without unwrap() or expect(). Output only clean code in a single ```rust block.";
    for pat in crate::rust_kb::RUST_PATTERNS {
        let user = format!("Write idiomatic, panic-free Rust code for: {}.", pat.title);
        let assistant = format!("```rust\n{}\n```", pat.code);
        let source = format!("rust_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(rust_sys, &user, &assistant, &source))?;
        stats.rust_patterns += 1;
    }


    let c_sys = "You are Axion's senior C17 systems engineer. Write strict, leak-free C17 with no banned APIs (gets, strcpy, strcat, sprintf), NULL checks on allocations, and ptr = NULL after free. Output only clean code in a single ```c block.";
    for pat in crate::c_kb::C_PATTERNS {
        let user = format!("Write safe, leak-free C17 code for: {}.", pat.title);
        let assistant = format!("```c\n{}\n```", pat.code);
        let source = format!("c_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(c_sys, &user, &assistant, &source))?;
        stats.c_patterns += 1;
    }


    let cpp_sys = "You are Axion's senior Modern C++20 engineer. Write strict, exception-free, leak-free C++20 with no raw new/delete, no legacy C malloc/strcpy/gets, no old-style casts, and no using namespace std;. Output only clean code in a single ```cpp block.";
    for pat in crate::cpp_kb::CPP_PATTERNS {
        let user = format!("Write safe, idiomatic Modern C++20 code for: {}.", pat.title);
        let assistant = format!("```cpp\n{}\n```", pat.code);
        let source = format!("cpp_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(cpp_sys, &user, &assistant, &source))?;
        stats.cpp_patterns += 1;
    }


    let zig_sys = "You are Axion's senior Zig 0.17.1 engineer. Write safe, leak-free Zig with explicit std.mem.Allocator, defer/errdefer, no @panic, and no catch unreachable. Output only clean code in a single ```zig block.";
    for pat in crate::zig_kb::ZIG_PATTERNS {
        let user = format!("Write safe, idiomatic Zig 0.17.1 code for: {}.", pat.title);
        let assistant = format!("```zig\n{}\n```", pat.code);
        let source = format!("zig_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(zig_sys, &user, &assistant, &source))?;
        stats.zig_patterns += 1;
    }


    let asm_sys = "You are Axion's senior assembly engineer. Preserve callee-saved registers, maintain 16-byte stack alignment before calls, and emit vzeroupper after AVX2 ymm usage. Output only valid GNU assembly in a single ```asm block.";
    for pat in crate::asm_kb::ASM_PATTERNS {
        let user = format!("Write safe assembly for: {}.", pat.title);
        let assistant = format!("```asm\n{}\n```", pat.code);
        let source = format!("asm_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(asm_sys, &user, &assistant, &source))?;
        stats.asm_patterns += 1;
    }


    let py_sys = "You are Axion's senior Python 3 engineer. Write clean, typed, safe Python with no eval/exec/pickle/shell=True, no mutable defaults, no bare except:, and `is None` checks. Output only clean code in a single ```python block.";
    for pat in crate::py_kb::PY_PATTERNS {
        let user = format!("Write safe, idiomatic Python 3 code for: {}.", pat.title);
        let assistant = format!("```python\n{}\n```", pat.code);
        let source = format!("py_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(py_sys, &user, &assistant, &source))?;
        stats.py_patterns += 1;
    }

    let go_sys = "You are Axion's senior Go 1.26 engineer. Handle all errors explicitly (%w), avoid panic and ignored errors, pass *sync.Mutex by pointer, bound goroutines with context/WaitGroup, and avoid SQL fmt.Sprintf or shell exec. Output only clean code in a single ```go block.";
    for pat in crate::go_kb::GO_PATTERNS {
        let user = format!("Write safe, idiomatic Go 1.26 code for: {}.", pat.title);
        let assistant = format!("```go\n{}\n```", pat.code);
        let source = format!("go_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(go_sys, &user, &assistant, &source))?;
        stats.go_patterns += 1;
    }

    let sql_sys = "You are Axion's senior SQL architect (PostgreSQL & SQLite). Avoid SELECT *, DROP TABLE, TRUNCATE, DELETE/UPDATE without WHERE, string interpolation, and CROSS JOIN. Prefer composite/covering indexes, CTEs, window functions, and parameterized queries. Output only clean SQL in a single ```sql block.";
    for pat in crate::sql_kb::SQL_PATTERNS {
        let user = format!("Write safe, optimized SQL for: {}.", pat.title);
        let assistant = format!("```sql\n{}\n```", pat.code);
        let source = format!("sql_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(sql_sys, &user, &assistant, &source))?;
        stats.sql_patterns += 1;
    }

    let ts_sys = "You are Axion's senior TypeScript architect. Write strict TypeScript with zero `any`, `@ts-ignore`, non-null `!.`, `eval`, or `innerHTML`. Use `unknown` + type guards, discriminated unions, and branded types. Output only clean code in a single ```ts block.";
    for pat in crate::ts_kb::TS_PATTERNS {
        let user = format!("Write strict, idiomatic TypeScript code for: {}.", pat.title);
        let assistant = format!("```ts\n{}\n```", pat.code);
        let source = format!("ts_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(ts_sys, &user, &assistant, &source))?;
        stats.ts_patterns += 1;
    }

    let js_sys = "You are Axion's senior JavaScript (ES2024+) engineer. Use const/let (never var), strict ===/!==, avoid eval/innerHTML/__proto__, prevent memory leaks with WeakMap/AbortController, and prefer TypedArrays/Web Streams. Output only clean code in a single ```js block.";
    for pat in crate::js_kb::JS_PATTERNS {
        let user = format!("Write clean, safe ES2024+ JavaScript code for: {}.", pat.title);
        let assistant = format!("```js\n{}\n```", pat.code);
        let source = format!("js_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(js_sys, &user, &assistant, &source))?;
        stats.js_patterns += 1;
    }

    let swift_sys = "You are Axion's senior Swift 6 & Apple Systems engineer. Never use force-unwrap (!), try!, as!, or unjustified fatalError/@unchecked Sendable. Use guard let/if let, [weak self] in escaping closures, value types/actors, and zero-copy UnsafeBufferPointer FFI. Output only clean code in a single ```swift block.";
    for pat in crate::swift_kb::SWIFT_PATTERNS {
        let user = format!("Write clean, safe Swift 6 code for: {}.", pat.title);
        let assistant = format!("```swift\n{}\n```", pat.code);
        let source = format!("swift_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(swift_sys, &user, &assistant, &source))?;
        stats.swift_patterns += 1;
    }

    let kt_sys = "You are Axion's senior Kotlin 2.0+ & Android Systems engineer. Never use double-bang (!!), GlobalScope, or Runtime.getRuntime().exec(. Always rethrow CancellationException, use sealed interfaces/exhaustive when, @JvmInline value classes, and zero-copy direct ByteBuffer JNI bridges. Output only clean code in a single ```kotlin block.";
    for pat in crate::kt_kb::KT_PATTERNS {
        let user = format!("Write clean, safe Kotlin 2.0+ code for: {}.", pat.title);
        let assistant = format!("```kotlin\n{}\n```", pat.code);
        let source = format!("kt_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(kt_sys, &user, &assistant, &source))?;
        stats.kt_patterns += 1;
    }

    let java_sys = "You are Axion's senior Java 21+ & JVM Systems engineer. Never use raw new Thread(, empty catch {}, return null;, SQL string concatenation, or Runtime.getRuntime().exec(. Use records, sealed interfaces, pattern-matching switch, try-with-resources, Executors.newVirtualThreadPerTaskExecutor(), FFM MemorySegment/ByteBuffer, and ConcurrentHashMap/LongAdder. Output only clean code in a single ```java block.";
    for pat in crate::java_kb::JAVA_PATTERNS {
        let user = format!("Write clean, safe Java 21+ code for: {}.", pat.title);
        let assistant = format!("```java\n{}\n```", pat.code);
        let source = format!("java_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(java_sys, &user, &assistant, &source))?;
        stats.java_patterns += 1;
    }

    let cs_sys = "You are Axion's senior C# (.NET 8/9) engineer. Never use .Result/.Wait(), async void outside event handlers, null-forgiving !., BinaryFormatter, SQL interpolation, or undocumented unsafe blocks. Use Span<T>/ReadOnlySpan<T>, readonly record struct, using var/IAsyncDisposable, System.Threading.Channels, and [LibraryImport] Rust interop. Output only clean code in a single ```csharp block.";
    for pat in crate::cs_kb::CS_PATTERNS {
        let user = format!("Write clean, safe C# (.NET 8/9) code for: {}.", pat.title);
        let assistant = format!("```csharp\n{}\n```", pat.code);
        let source = format!("cs_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(cs_sys, &user, &assistant, &source))?;
        stats.cs_patterns += 1;
    }

    let sh_sys = "You are Axion's senior Bash & PowerShell OS automation engineer. Always include `set -euo pipefail` (Bash) or `$ErrorActionPreference = 'Stop'` (PowerShell). Quote all variables, never use `rm -rf /`, `curl | sh`, or `Invoke-Expression`. Prefer trap EXIT cleanup, flock, atomic mktemp+mv, and find -print0. Output only clean code in a single fenced block.";
    for pat in crate::sh_kb::SH_PATTERNS {
        let (lang, fence) = match pat.kind {
            crate::sh_verify::ShellKind::Bash => ("Bash", "bash"),
            crate::sh_verify::ShellKind::PowerShell => ("PowerShell", "powershell"),
        };
        let user = format!("Write clean, safe {lang} script for: {}.", pat.title);
        let assistant = format!("```{fence}\n{}\n```", pat.code);
        let source = format!("sh_kb:{}", pat.id);
        writeln!(out, "{}", format_sft_pair_jsonl(sh_sys, &user, &assistant, &source))?;
        stats.sh_patterns += 1;
    }

    let kb_sys = "You are Axion's first-principles science, math, and systems engineer. Give the exact formula and deterministic Axion tool command.";
    for card in crate::knowledge_kb::KNOWLEDGE_CARDS {
        let user = format!(
            "Explain {} with the exact formula and Axion tool command.",
            card.title
        );
        let assistant = format!("{}\n\nTool: {}", card.formula, card.tool_hint);
        let source = format!("knowledge_kb:{}", card.id);
        writeln!(out, "{}", format_sft_pair_jsonl(kb_sys, &user, &assistant, &source))?;
        stats.knowledge_cards += 1;
    }

    if trace_path.exists() {
        let raw = std::fs::read_to_string(trace_path)?;
        let trace_sys = "You are Axion, a precise local AI engineer. Solve accurately and verify your work.";
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let (Some(kind), Some(prompt), Some(response)) = (
                extract_json_str(trimmed, "kind"),
                extract_json_str(trimmed, "prompt"),
                extract_json_str(trimmed, "response"),
            ) {
                let source = format!("trace:{kind}");
                writeln!(
                    out,
                    "{}",
                    format_sft_pair_jsonl(trace_sys, &prompt, &response, &source)
                )?;
                stats.verified_traces += 1;
            }
        }
    }

    out.flush()?;
    Ok(stats)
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

    #[test]
    fn extracts_escaped_json_strings_and_exports_sft() {
        let trace = VerifiedTrace {
            kind: "rust_verify_repaired",
            model: "olmoe",
            prompt: "Dedup \"items\"",
            response: "```rust\nfn f() {}\n```",
            verdict: "[rust-verify: PASS]",
            elapsed_ms: 420,
        };
        let line = format_trace_jsonl(&trace);
        assert_eq!(extract_json_str(&line, "kind").as_deref(), Some("rust_verify_repaired"));
        assert_eq!(extract_json_str(&line, "prompt").as_deref(), Some("Dedup \"items\""));
        assert_eq!(extract_json_str(&line, "response").as_deref(), Some("```rust\nfn f() {}\n```"));

        let tmp = std::env::temp_dir().join("axion_sft_export_unit_test");
        let _ = create_dir_all(&tmp);
        let tpath = tmp.join("traces.jsonl");
        let opath = tmp.join("sft.jsonl");
        let _ = std::fs::remove_file(&tpath);
        let _ = std::fs::remove_file(&opath);

        let _ = append_trace(&tpath, &trace);
        let stats = export_sft_dataset(&tpath, &opath).ok();
        assert!(stats.is_some());
        if let Some(s) = stats {
            assert_eq!(s.rust_patterns, crate::rust_kb::RUST_PATTERNS.len());
            assert_eq!(s.knowledge_cards, crate::knowledge_kb::KNOWLEDGE_CARDS.len());
            assert_eq!(s.verified_traces, 1);
            assert_eq!(s.c_patterns, crate::c_kb::C_PATTERNS.len());
            assert_eq!(s.cpp_patterns, crate::cpp_kb::CPP_PATTERNS.len());
            assert_eq!(s.zig_patterns, crate::zig_kb::ZIG_PATTERNS.len());
            assert_eq!(s.asm_patterns, crate::asm_kb::ASM_PATTERNS.len());
            assert_eq!(s.py_patterns, crate::py_kb::PY_PATTERNS.len());
            assert_eq!(s.go_patterns, crate::go_kb::GO_PATTERNS.len());
            assert_eq!(s.sql_patterns, crate::sql_kb::SQL_PATTERNS.len());
            assert_eq!(s.ts_patterns, crate::ts_kb::TS_PATTERNS.len());
            assert_eq!(s.js_patterns, crate::js_kb::JS_PATTERNS.len());
            assert_eq!(s.swift_patterns, crate::swift_kb::SWIFT_PATTERNS.len());
            assert_eq!(s.kt_patterns, crate::kt_kb::KT_PATTERNS.len());
            assert_eq!(s.java_patterns, crate::java_kb::JAVA_PATTERNS.len());
            assert_eq!(s.cs_patterns, crate::cs_kb::CS_PATTERNS.len());
            assert_eq!(s.sh_patterns, crate::sh_kb::SH_PATTERNS.len());
            assert_eq!(s.total(), s.rust_patterns + s.c_patterns + s.cpp_patterns + s.zig_patterns + s.asm_patterns + s.py_patterns + s.go_patterns + s.sql_patterns + s.ts_patterns + s.js_patterns + s.swift_patterns + s.kt_patterns + s.java_patterns + s.cs_patterns + s.sh_patterns + s.knowledge_cards + 1);
        }
        let _ = std::fs::remove_file(&tpath);
        let _ = std::fs::remove_file(&opath);
        let _ = std::fs::remove_dir(&tmp);
    }
}
