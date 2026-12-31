//! Cross-file symbol definition and call-graph engine across all 15 supported languages.
//!
//! Zero external crates, zero `unsafe`, zero `unwrap`/`expect`.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::rag::ingest::{Chunk, ChunkKind};

/// A symbol definition indexed from a source file chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolDef {
    pub name: String,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub signature: String,
}

/// Directed edge representing `caller` referencing/calling `callee`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallEdge {
    pub caller: String,
    pub callee: String,
    pub path: String,
    pub line: usize,
}

/// 1–2 hop neighborhood returned for an architecture or symbol query.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SymbolNeighborhood {
    pub root: String,
    pub definitions: Vec<SymbolDef>,
    pub callers: Vec<CallEdge>,
    pub callees: Vec<CallEdge>,
}

/// In-memory cross-file symbol and call graph built directly from indexed `Chunk`s.
#[derive(Debug, Clone, Default)]
pub struct SymbolGraph {
    pub defs: HashMap<String, Vec<SymbolDef>>,
    pub callees_of: HashMap<String, Vec<CallEdge>>,
    pub callers_of: HashMap<String, Vec<CallEdge>>,
}

const fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_ident_after(line: &str, keyword: &str) -> Option<String> {
    let idx = line.find(keyword)?;
    let after = line[idx + keyword.len()..].trim_start();
    let ident: String = after
        .bytes()
        .take_while(|&b| is_ident_char(b))
        .map(char::from)
        .collect();
    if ident.len() >= 2 && !matches!(ident.as_str(), "new" | "self" | "super" | "crate") {
        Some(ident)
    } else {
        None
    }
}

fn extract_def_name(line: &str) -> Option<String> {
    let t = line.trim();
    for kw in [
        "pub async fn ",
        "pub const fn ",
        "pub unsafe fn ",
        "pub fn ",
        "async fn ",
        "const fn ",
        "fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "enum ",
        "pub trait ",
        "trait ",
        "pub interface ",
        "interface ",
        "export function ",
        "function ",
        "export class ",
        "class ",
        "def ",
        "func ",
    ] {
        if t.starts_with(kw) {
            return extract_ident_after(t, kw);
        }
    }
    if t.starts_with("impl ") || t.starts_with("impl<") {
        if let Some(for_idx) = t.find(" for ") {
            return extract_ident_after(&t[for_idx..], " for ");
        }
        return extract_ident_after(t, "impl ");
    }
    None
}

impl SymbolGraph {
    /// Builds a symbol & call graph over all code chunks.
    pub fn build(chunks: &[Chunk]) -> Self {
        let mut graph = Self::default();
        let mut known_names: HashSet<String> = HashSet::new();

        // Pass 1: collect definitions across all code chunks.
        for chunk in chunks {
            if chunk.kind != ChunkKind::Code {
                continue;
            }
            for line in chunk.content.lines() {
                if let Some(name) = extract_def_name(line) {
                    known_names.insert(name.clone());
                    graph.defs.entry(name.clone()).or_default().push(SymbolDef {
                        name,
                        path: chunk.path.clone(),
                        start_line: chunk.start_line,
                        end_line: chunk.end_line,
                        signature: line.trim().to_string(),
                    });
                }
            }
        }

        // Pass 2: link cross-file calls/references between known definitions.
        for chunk in chunks {
            if chunk.kind != ChunkKind::Code {
                continue;
            }
            let caller = chunk
                .symbol
                .as_deref()
                .and_then(extract_def_name)
                .unwrap_or_else(|| chunk.path.clone());
            for (offset, line) in chunk.content.lines().enumerate() {
                let bytes = line.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    if !is_ident_char(bytes[i]) {
                        i += 1;
                        continue;
                    }
                    let start = i;
                    while i < bytes.len() && is_ident_char(bytes[i]) {
                        i += 1;
                    }
                    let word = &line[start..i];
                    if word == caller || !known_names.contains(word) {
                        continue;
                    }
                    let after_ws = line[i..].trim_start();
                    if after_ws.starts_with('(') || after_ws.starts_with("::") || after_ws.starts_with('<') {
                        let edge = CallEdge {
                            caller: caller.clone(),
                            callee: word.to_string(),
                            path: chunk.path.clone(),
                            line: chunk.start_line + offset,
                        };
                        graph.callees_of.entry(caller.clone()).or_default().push(edge.clone());
                        graph.callers_of.entry(word.to_string()).or_default().push(edge);
                    }
                }
            }
        }

        graph
    }

    /// Traverses up to `max_hops` (clamped to 1..=3) around `symbol` to pull definitions, callers, and callees.
    pub fn neighborhood(&self, symbol: &str, max_hops: usize) -> SymbolNeighborhood {
        let hops = max_hops.clamp(1, 3);
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        let mut definitions = Vec::new();
        let mut callers = Vec::new();
        let mut callees = Vec::new();

        visited.insert(symbol.to_string());
        queue.push_back((symbol.to_string(), 0));

        while let Some((cur, depth)) = queue.pop_front() {
            if let Some(ds) = self.defs.get(&cur) {
                definitions.extend(ds.iter().cloned());
            }
            if depth >= hops {
                continue;
            }
            if let Some(outs) = self.callees_of.get(&cur) {
                for edge in outs {
                    callees.push(edge.clone());
                    if visited.insert(edge.callee.clone()) {
                        queue.push_back((edge.callee.clone(), depth + 1));
                    }
                }
            }
            if let Some(ins) = self.callers_of.get(&cur) {
                for edge in ins {
                    callers.push(edge.clone());
                    if visited.insert(edge.caller.clone()) {
                        queue.push_back((edge.caller.clone(), depth + 1));
                    }
                }
            }
        }

        SymbolNeighborhood {
            root: symbol.to_string(),
            definitions,
            callers,
            callees,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_cross_file_call_graph_and_traverses_hops() {
        let chunks = vec![
            Chunk {
                path: "math.rs".to_string(),
                start_line: 1,
                end_line: 3,
                kind: ChunkKind::Code,
                symbol: Some("pub fn leaf".to_string()),
                content: "pub fn leaf(x: i32) -> i32 {\n    x + 1\n}".to_string(),
                file_hash: 1,
            },
            Chunk {
                path: "mid.rs".to_string(),
                start_line: 10,
                end_line: 12,
                kind: ChunkKind::Code,
                symbol: Some("pub fn middle".to_string()),
                content: "pub fn middle(x: i32) -> i32 {\n    leaf(x) * 2\n}".to_string(),
                file_hash: 2,
            },
            Chunk {
                path: "main.rs".to_string(),
                start_line: 20,
                end_line: 22,
                kind: ChunkKind::Code,
                symbol: Some("fn entry".to_string()),
                content: "fn entry() {\n    let _ = middle(5);\n}".to_string(),
                file_hash: 3,
            },
        ];

        let graph = SymbolGraph::build(&chunks);
        let n = graph.neighborhood("middle", 2);
        assert!(n.definitions.iter().any(|d| d.name == "middle" && d.path == "mid.rs"));
        assert!(n.callers.iter().any(|e| e.caller == "entry" && e.callee == "middle"));
        assert!(n.callees.iter().any(|e| e.caller == "middle" && e.callee == "leaf"));
    }
}
