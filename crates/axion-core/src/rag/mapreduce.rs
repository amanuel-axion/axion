//! Hierarchical Map-Reduce summarization pipeline over large chunk collections.
//!
//! Zero external crates, zero `unsafe`, zero `unwrap`/`expect`.

use std::fmt::Write as _;

use crate::rag::ingest::Chunk;

/// Configuration bounds for `run_mapreduce`.
#[derive(Debug, Clone)]
pub struct MapReduceConfig {
    /// Maximum character budget per map batch.
    pub batch_char_budget: usize,
    /// Target final summary size in characters.
    pub target_char_budget: usize,
    /// Hard cap on hierarchical reduce rounds.
    pub max_rounds: usize,
}

impl Default for MapReduceConfig {
    fn default() -> Self {
        Self {
            batch_char_budget: 2400,
            target_char_budget: 1800,
            max_rounds: 6,
        }
    }
}

/// Metrics for a single Map or Reduce pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapReducePass {
    pub round: usize,
    pub batches: usize,
    pub input_chars: usize,
    pub output_chars: usize,
}

/// Output of a completed hierarchical Map-Reduce run.
#[derive(Debug, Clone)]
pub struct MapReduceReport {
    pub passes: Vec<MapReducePass>,
    pub input_chunks: usize,
    pub input_chars: usize,
    pub summary: String,
}

fn split_into_batches(items: &[String], budget: usize) -> Vec<String> {
    let mut batches = Vec::new();
    let mut current = String::new();
    let cap = budget.max(64);
    for item in items {
        if !current.is_empty() && current.len() + item.len() + 2 > cap {
            batches.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push_str("\n\n");
        }
        if item.len() > cap {
            let truncated: String = item.chars().take(cap).collect();
            current.push_str(&truncated);
        } else {
            current.push_str(item);
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// Deterministic extractive reducer that keeps citations, headings, and key signatures.
///
/// Serves as a fast zero-cost default or fallback when no neural model closure is supplied.
pub fn extractive_summarize_batch(batch: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for raw in batch.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let is_key = line.starts_with('[')
            || line.starts_with('#')
            || line.starts_with("pub fn ")
            || line.starts_with("pub struct ")
            || line.starts_with("pub enum ")
            || line.starts_with("pub trait ")
            || line.starts_with("fn ")
            || line.starts_with("def ")
            || line.starts_with("class ")
            || line.starts_with("func ")
            || line.starts_with("export ");
        if is_key {
            let needed = line.len() + 1;
            if out.len() + needed > max_chars {
                break;
            }
            let _ = writeln!(out, "{line}");
        }
    }
    if out.is_empty() {
        batch.chars().take(max_chars).collect()
    } else {
        out
    }
}

/// Runs hierarchical Map-Reduce over `chunks` using a pluggable batch reducer closure.
///
/// Plug a Mamba-2 `O(1)` state runner, `LlamaModel`, or `extractive_summarize_batch` as `reducer`.
pub fn run_mapreduce<F>(chunks: &[Chunk], config: &MapReduceConfig, mut reducer: F) -> MapReduceReport
where
    F: FnMut(&str, usize) -> String,
{
    let mut items: Vec<String> = Vec::with_capacity(chunks.len());
    let mut input_chars = 0usize;
    for c in chunks {
        input_chars += c.content.len();
        items.push(format!("[{}:{}-{}]\n{}", c.path, c.start_line, c.end_line, c.content));
    }

    let mut passes = Vec::new();
    let max_rounds = config.max_rounds.clamp(1, 12);
    let per_batch_out = (config.target_char_budget / 2).max(128);

    for round in 1..=max_rounds {
        let prev_total: usize = items.iter().map(String::len).sum();
        let batches = split_into_batches(&items, config.batch_char_budget);
        let mut next_items = Vec::with_capacity(batches.len());
        let mut next_total = 0usize;
        for batch in &batches {
            let out_budget = if batches.len() == 1 {
                config.target_char_budget
            } else {
                per_batch_out
            };
            let reduced = reducer(batch, out_budget);
            next_total += reduced.len();
            next_items.push(reduced);
        }
        passes.push(MapReducePass {
            round,
            batches: batches.len(),
            input_chars: prev_total,
            output_chars: next_total,
        });
        items = next_items;

        if (items.len() == 1 && next_total <= config.target_char_budget) || next_total >= prev_total
        {
            break;
        }
    }

    let mut summary = items.join("\n");
    if summary.len() > config.target_char_budget {
        summary = summary.chars().take(config.target_char_budget).collect();
    }

    MapReduceReport {
        passes,
        input_chunks: chunks.len(),
        input_chars,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::ingest::ChunkKind;

    #[test]
    fn compresses_many_chunks_hierarchically_with_citations() {
        let mut chunks = Vec::new();
        for i in 0..20 {
            let body = format!(
                "pub fn helper_{i}(x: i32) -> i32 {{\n    // {}\n    x + {i}\n}}",
                "filler ".repeat(40)
            );
            chunks.push(Chunk {
                path: format!("src/mod_{i}.rs"),
                start_line: 1,
                end_line: 4,
                kind: ChunkKind::Code,
                symbol: Some(format!("pub fn helper_{i}")),
                content: body,
                file_hash: i,
            });
        }
        let cfg = MapReduceConfig {
            batch_char_budget: 900,
            target_char_budget: 600,
            max_rounds: 6,
        };
        let report = run_mapreduce(&chunks, &cfg, extractive_summarize_batch);
        assert_ne!(report.passes, [] as [MapReducePass; 0]);
        assert!(report.summary.len() <= cfg.target_char_budget);
        assert!(report.summary.len() < report.input_chars);
        assert!(report.summary.contains("[src/mod_0.rs:1-4]"));
    }
}
