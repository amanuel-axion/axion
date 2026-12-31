//! Multi-hop Search-Inspect-Refine RAG agent loop.
//!
//! Zero external crates, zero `unsafe`, zero `unwrap`/`expect`.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::time::Instant;

use crate::rag::graph::SymbolGraph;
use crate::rag::index::{tokenize, ProximityRanker, RagIndex};
use crate::rag::ingest::Chunk;

/// Tool action recorded during an agentic RAG hop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentToolKind {
    RagSearch,
    RagSymbolGraph,
    RagReadLines,
}

/// Single auditable step inside the multi-hop retrieval loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentStep {
    pub hop: usize,
    pub tool: AgentToolKind,
    pub query: String,
    pub hits_added: usize,
    pub summary: String,
}

/// Configuration bounds for `run_agent_rag`.
#[derive(Debug, Clone)]
pub struct AgentRagConfig {
    pub max_hops: usize,
    pub top_k_per_hop: usize,
    pub graph_hops: usize,
    pub max_ctx_chars: usize,
}

impl Default for AgentRagConfig {
    fn default() -> Self {
        Self {
            max_hops: 4,
            top_k_per_hop: 3,
            graph_hops: 2,
            max_ctx_chars: 4000,
        }
    }
}

/// Output of a completed multi-hop RAG run.
#[derive(Debug, Clone)]
pub struct AgentRagReport {
    pub hops_executed: usize,
    pub trace: Vec<AgentStep>,
    pub evidence: Vec<Chunk>,
    pub context: String,
    pub elapsed_us: u128,
}

fn chunk_key(c: &Chunk) -> (String, usize, usize) {
    (c.path.clone(), c.start_line, c.end_line)
}

fn push_unique_chunk(
    chunk: &Chunk,
    seen: &mut HashSet<(String, usize, usize)>,
    evidence: &mut Vec<Chunk>,
    ctx: &mut String,
    max_ctx_chars: usize,
) -> bool {
    let key = chunk_key(chunk);
    if seen.contains(&key) {
        return false;
    }
    let header_len = chunk.path.len() + 32;
    if ctx.len() + header_len >= max_ctx_chars {
        return false;
    }
    let remaining = max_ctx_chars.saturating_sub(ctx.len() + header_len);
    let body: String = chunk.content.chars().take(remaining).collect();
    if body.is_empty() {
        return false;
    }
    let _ = writeln!(
        ctx,
        "[SOURCE {}:{}..{}]\n{}\n",
        chunk.path, chunk.start_line, chunk.end_line, body
    );
    seen.insert(key);
    evidence.push(chunk.clone());
    true
}

fn find_chunks_for_path_line(chunks: &[Chunk], path: &str, line: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for (idx, c) in chunks.iter().enumerate() {
        if c.path == path && line >= c.start_line && line <= c.end_line {
            out.push(idx);
        }
    }
    out
}

fn candidate_symbols(query: &str, graph: &SymbolGraph) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for tok in query.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if tok.len() >= 2 && graph.defs.contains_key(tok) && seen.insert(tok.to_string()) {
            out.push(tok.to_string());
        }
    }
    if out.is_empty() {
        for tok in tokenize(query) {
            if tok.len() >= 3 && graph.defs.contains_key(&tok) && seen.insert(tok.clone()) {
                out.push(tok);
            }
        }
    }
    out
}

/// Runs up to `max_hops` of Search-Inspect-Refine over `RagIndex` and `SymbolGraph`.
pub fn run_agent_rag(
    index: &RagIndex,
    graph: &SymbolGraph,
    query: &str,
    config: &AgentRagConfig,
) -> AgentRagReport {
    let started = Instant::now();
    let max_hops = config.max_hops.clamp(1, 8);
    let mut trace = Vec::new();
    let mut evidence = Vec::new();
    let mut context = String::new();
    let mut seen_chunks: HashSet<(String, usize, usize)> = HashSet::new();
    let mut seen_symbols: HashSet<String> = HashSet::new();
    let mut frontier_symbols: Vec<String> = candidate_symbols(query, graph);
    let mut hops_executed = 0usize;

    // Hop 1: Dual-Brain BM25 + Trigram + ProximityRanker search.
    let ranker = ProximityRanker;
    hops_executed += 1;
    let initial_hits = index.search_with_global(query, config.top_k_per_hop, Some(&ranker));
    let hop1_budget = ((config.max_ctx_chars * 55) / 100).max(256);
    let mut added_h1 = 0usize;
    for hit in &initial_hits {
        if push_unique_chunk(
            &hit.chunk,
            &mut seen_chunks,
            &mut evidence,
            &mut context,
            hop1_budget,
        ) {
            added_h1 += 1;
        }
        if let Some(ref sym) = hit.chunk.symbol {
            for s in candidate_symbols(sym, graph) {
                if !frontier_symbols.contains(&s) {
                    frontier_symbols.push(s);
                }
            }
        }
    }
    trace.push(AgentStep {
        hop: 1,
        tool: AgentToolKind::RagSearch,
        query: query.to_string(),
        hits_added: added_h1,
        summary: format!(
            "Dual-Brain search returned {} hit(s), added {} chunk(s)",
            initial_hits.len(),
            added_h1
        ),
    });

    // Subsequent hops: alternate symbol-graph expansion and line inspection.
    while hops_executed < max_hops && context.len() + 64 < config.max_ctx_chars {
        let next_sym = frontier_symbols.iter().find(|s| !seen_symbols.contains(*s)).cloned();
        let Some(sym) = next_sym else {
            break;
        };
        seen_symbols.insert(sym.clone());
        hops_executed += 1;

        let hood = graph.neighborhood(&sym, config.graph_hops);
        let mut added_graph = 0usize;
        for def in &hood.definitions {
            for idx in find_chunks_for_path_line(&index.chunks, &def.path, def.start_line) {
                if push_unique_chunk(
                    &index.chunks[idx],
                    &mut seen_chunks,
                    &mut evidence,
                    &mut context,
                    config.max_ctx_chars,
                ) {
                    added_graph += 1;
                }
            }
        }
        trace.push(AgentStep {
            hop: hops_executed,
            tool: AgentToolKind::RagSymbolGraph,
            query: sym.clone(),
            hits_added: added_graph,
            summary: format!(
                "symbol `{}`: {} def(s), {} caller edge(s), {} callee edge(s), added {} chunk(s)",
                sym,
                hood.definitions.len(),
                hood.callers.len(),
                hood.callees.len(),
                added_graph
            ),
        });

        if hops_executed >= max_hops || context.len() + 64 >= config.max_ctx_chars {
            break;
        }

        // Inspect caller & callee source chunks via RagReadLines.
        let mut added_read = 0usize;
        let mut inspected_edges = 0usize;
        for edge in hood.callers.iter().chain(hood.callees.iter()) {
            inspected_edges += 1;
            for idx in find_chunks_for_path_line(&index.chunks, &edge.path, edge.line) {
                if push_unique_chunk(
                    &index.chunks[idx],
                    &mut seen_chunks,
                    &mut evidence,
                    &mut context,
                    config.max_ctx_chars,
                ) {
                    added_read += 1;
                }
            }
            if !seen_symbols.contains(&edge.caller) && !frontier_symbols.contains(&edge.caller) {
                frontier_symbols.push(edge.caller.clone());
            }
            if !seen_symbols.contains(&edge.callee) && !frontier_symbols.contains(&edge.callee) {
                frontier_symbols.push(edge.callee.clone());
            }
        }
        if inspected_edges > 0 {
            hops_executed += 1;
            trace.push(AgentStep {
                hop: hops_executed,
                tool: AgentToolKind::RagReadLines,
                query: format!("edges({sym})"),
                hits_added: added_read,
                summary: format!(
                    "inspected {inspected_edges} edge location(s), added {added_read} chunk(s)"
                ),
            });
        }

        if added_graph == 0 && added_read == 0 {
            break;
        }
    }

    AgentRagReport {
        hops_executed,
        trace,
        evidence,
        context,
        elapsed_us: started.elapsed().as_micros(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::ingest::ChunkKind;

    #[test]
    fn multi_hop_expands_from_entry_to_leaf() {
        let chunks = vec![
            Chunk {
                path: "a.rs".to_string(),
                start_line: 1,
                end_line: 3,
                kind: ChunkKind::Code,
                symbol: Some("fn entry".to_string()),
                content: "fn entry() {\n    middle();\n}".to_string(),
                file_hash: 1,
            },
            Chunk {
                path: "b.rs".to_string(),
                start_line: 1,
                end_line: 3,
                kind: ChunkKind::Code,
                symbol: Some("fn middle".to_string()),
                content: "fn middle() {\n    leaf();\n}".to_string(),
                file_hash: 2,
            },
            Chunk {
                path: "c.rs".to_string(),
                start_line: 1,
                end_line: 3,
                kind: ChunkKind::Code,
                symbol: Some("fn leaf".to_string()),
                content: "fn leaf() {\n    let _x = 42;\n}".to_string(),
                file_hash: 3,
            },
        ];
        let mut index = RagIndex::new("test");
        index.chunks = chunks;
        index.rebuild_inverted();
        let graph = SymbolGraph::build(&index.chunks);

        let cfg = AgentRagConfig {
            max_hops: 4,
            top_k_per_hop: 1,
            graph_hops: 2,
            max_ctx_chars: 2000,
        };
        let report = run_agent_rag(&index, &graph, "entry", &cfg);
        assert!(report.hops_executed >= 2);
        assert!(report.evidence.iter().any(|c| c.path == "a.rs"));
        assert!(report.evidence.iter().any(|c| c.path == "b.rs"));
        assert!(report.context.contains("[SOURCE a.rs:1..3]"));
    }
}
