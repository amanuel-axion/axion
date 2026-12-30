//! Brain A (BM25 + Trigram inverted index), Reciprocal Rank Fusion (RRF),
//! pluggable Brain B (`GlobalRanker` for Mamba-2), and binary persistence (`.axrag`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::binary::fnv1a_64;
use crate::rag::ingest::{ingest_path, Chunk, ChunkKind};

/// Magic bytes identifying an Axion binary RAG index file.
const INDEX_MAGIC: &[u8; 8] = b"AXRAG01\0";
/// Binary schema version.
const INDEX_VERSION: u32 = 1;
/// Okapi BM25 term-saturation parameter.
const BM25_K1: f64 = 1.5;
/// Okapi BM25 length-normalization parameter.
const BM25_B: f64 = 0.75;
/// Reciprocal Rank Fusion smoothing constant.
const RRF_K: f64 = 60.0;

/// A single ranked retrieval hit with exact source coordinates.
#[derive(Debug, Clone)]
pub struct SearchHit {
    /// Matched chunk (carrying `path`, `start_line`, `end_line`, `symbol`, `content`).
    pub chunk: Chunk,
    /// Fused Reciprocal Rank Fusion score.
    pub score: f64,
    /// Raw BM25 score from Brain A.
    pub bm25_score: f64,
    /// Raw trigram overlap score from Brain A.
    pub trigram_score: f64,
    /// 1-indexed rank after fusion.
    pub rank: usize,
}

/// Optional Brain B ranker (e.g. Mamba-2 global context scorer) fused via RRF.
pub trait GlobalRanker {
    /// Returns `(chunk_index, score)` pairs ordered from best to worst.
    fn rank(&self, query: &str, chunks: &[Chunk], limit: usize) -> Vec<(usize, f64)>;
}

/// Summary of an incremental `RagIndex::update_from_path` run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexUpdateStats {
    pub indexed_files: usize,
    pub skipped_unchanged: usize,
    pub skipped_errors: usize,
    pub pdf_compressed_skipped: usize,
    pub removed_files: usize,
    pub total_chunks: usize,
    pub total_files: usize,
}

/// In-memory Dual-Brain RAG index with persistent binary disk storage.
#[derive(Debug, Clone, Default)]
pub struct RagIndex {
    /// Display root path of the indexed project/folder.
    pub root: String,
    /// Tracked `relative_path -> fnv1a_64` hashes for incremental updates.
    pub file_hashes: HashMap<String, u64>,
    /// All indexed chunks.
    pub chunks: Vec<Chunk>,
    /// Inverted BM25 index: `token -> Vec<(chunk_idx, term_freq)>`.
    postings: HashMap<String, Vec<(usize, u32)>>,
    /// Inverted character trigram index: `trigram -> Vec<chunk_idx>`.
    trigrams: HashMap<[u8; 3], Vec<usize>>,
    /// Token count per chunk.
    doc_lens: Vec<usize>,
    /// Average token count across all chunks.
    avg_doc_len: f64,
}

/// Computes the default persistent index file path for `root`.
pub fn default_index_path(root: &Path) -> PathBuf {
    let abs = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let key = fnv1a_64(abs.to_string_lossy().as_bytes());
    let base = std::env::var_os("XDG_DATA_HOME").map_or_else(
        || {
            std::env::var_os("HOME").map_or_else(
                || PathBuf::from(".axion"),
                |h| PathBuf::from(h).join(".local").join("share").join("axion"),
            )
        },
        |d| PathBuf::from(d).join("axion"),
    );
    base.join("rag").join(format!("{key:016x}")).join("index.axrag")
}

/// Tokenizes text into lowercased identifier/word/number tokens (preserving `_`).
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn extract_trigrams(text: &str) -> HashSet<[u8; 3]> {
    let bytes: Vec<u8> = text
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .map(|b| b.to_ascii_lowercase())
        .collect();
    let mut set = HashSet::new();
    if bytes.len() < 3 {
        return set;
    }
    for win in bytes.windows(3) {
        set.insert([win[0], win[1], win[2]]);
    }
    set
}

impl RagIndex {
    /// Creates an empty index labeled with `root`.
    pub fn new(root: impl Into<String>) -> Self {
        Self {
            root: root.into(),
            ..Self::default()
        }
    }

    /// Incrementally updates this index from a file or directory using FNV-1a hashes.
    pub fn update_from_path(&mut self, root: &Path) -> IndexUpdateStats {
        let report = ingest_path(root, &self.file_hashes);
        let mut changed_paths: HashSet<String> = HashSet::new();
        for c in &report.chunks {
            changed_paths.insert(c.path.clone());
        }
        // Detect removed files if indexing a directory
        let mut removed_files = 0usize;
        if root.is_dir() {
            let live_set: HashSet<String> = crate::rag::ingest::collect_supported_files(root)
                .into_iter()
                .map(|p| {
                    p.strip_prefix(root)
                        .map_or_else(
                            |_| p.to_string_lossy().replace('\\', "/"),
                            |r| r.to_string_lossy().replace('\\', "/"),
                        )
                })
                .collect();
            let old_keys: Vec<String> = self.file_hashes.keys().cloned().collect();
            for key in old_keys {
                if !live_set.contains(&key) {
                    self.file_hashes.remove(&key);
                    changed_paths.insert(key);
                    removed_files += 1;
                }
            }
        }

        if !changed_paths.is_empty() {
            self.chunks.retain(|c| !changed_paths.contains(&c.path));
        }
        // Keep hashes of indexed files and skipped compressed PDFs so we don't re-scan unchanged files.
        for (k, v) in report.file_hashes {
            self.file_hashes.insert(k, v);
        }
        self.chunks.extend(report.chunks);
        self.rebuild_inverted();

        IndexUpdateStats {
            indexed_files: report.indexed_files,
            skipped_unchanged: report.skipped_unchanged,
            skipped_errors: report.skipped_errors,
            pdf_compressed_skipped: report.pdf_compressed_skipped,
            removed_files,
            total_chunks: self.chunks.len(),
            total_files: self.file_hashes.len(),
        }
    }

    /// Rebuilds the in-memory BM25 and character trigram inverted indexes from `self.chunks`.
    pub fn rebuild_inverted(&mut self) {
        self.postings.clear();
        self.trigrams.clear();
        self.doc_lens.clear();
        let mut total_len = 0usize;

        for (idx, chunk) in self.chunks.iter().enumerate() {
            let mut tf_map: HashMap<String, u32> = HashMap::new();
            let mut doc_len = 0usize;

            for tok in tokenize(&chunk.content) {
                *tf_map.entry(tok).or_insert(0) += 1;
                doc_len += 1;
            }
            // Boost path + symbol tokens for exact needle hits
            for tok in tokenize(&chunk.path) {
                *tf_map.entry(tok).or_insert(0) += 2;
                doc_len += 1;
            }
            if let Some(ref sym) = chunk.symbol {
                for tok in tokenize(sym) {
                    *tf_map.entry(tok).or_insert(0) += 3;
                    doc_len += 1;
                }
            }

            for (tok, tf) in tf_map {
                self.postings.entry(tok).or_default().push((idx, tf));
            }
            let trigram_src = format!(
                "{} {} {}",
                chunk.path,
                chunk.symbol.as_deref().unwrap_or(""),
                chunk.content
            );
            for tri in extract_trigrams(&trigram_src) {
                self.trigrams.entry(tri).or_default().push(idx);
            }
            self.doc_lens.push(doc_len);
            total_len += doc_len;
        }

        self.avg_doc_len = if self.chunks.is_empty() {
            0.0
        } else {
            total_len as f64 / self.chunks.len() as f64
        };
    }

    /// Searches using Brain A (BM25 + Trigram) fused via Reciprocal Rank Fusion (`RRF`).
    pub fn search(&self, query: &str, limit: usize) -> Vec<SearchHit> {
        self.search_with_global(query, limit, None)
    }

    /// Dual-Brain search: fuses Brain A (BM25 + Trigram) with an optional Brain B (`GlobalRanker`).
    pub fn search_with_global(
        &self,
        query: &str,
        limit: usize,
        global_ranker: Option<&dyn GlobalRanker>,
    ) -> Vec<SearchHit> {
        if self.chunks.is_empty() || limit == 0 {
            return Vec::new();
        }
        let n_docs = self.chunks.len() as f64;
        let q_tokens = tokenize(query);
        let q_tris = extract_trigrams(query);

        // 1. BM25 scores
        let mut bm25_scores: HashMap<usize, f64> = HashMap::new();
        let avg_dl = self.avg_doc_len.max(1.0);
        for tok in &q_tokens {
            let Some(post) = self.postings.get(tok) else {
                continue;
            };
            let df = post.len() as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5)).ln_1p();
            for &(doc_idx, tf) in post {
                let tf_f = f64::from(tf);
                let dl = self.doc_lens.get(doc_idx).copied().unwrap_or(0) as f64;
                let denom = BM25_K1.mul_add(BM25_B.mul_add(dl / avg_dl, 1.0 - BM25_B), tf_f);
                let term_score = idf * ((tf_f * (BM25_K1 + 1.0)) / denom.max(1e-9));
                *bm25_scores.entry(doc_idx).or_insert(0.0) += term_score;
            }
        }
        let mut bm25_ranked: Vec<(usize, f64)> = bm25_scores.iter().map(|(&i, &s)| (i, s)).collect();
        bm25_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 2. Trigram overlap scores
        let mut tri_hits: HashMap<usize, u32> = HashMap::new();
        for tri in &q_tris {
            if let Some(docs) = self.trigrams.get(tri) {
                for &doc_idx in docs {
                    *tri_hits.entry(doc_idx).or_insert(0) += 1;
                }
            }
        }
        let tri_denom = q_tris.len().max(1) as f64;
        let mut tri_scores: HashMap<usize, f64> = HashMap::new();
        for (doc_idx, count) in tri_hits {
            let ratio = f64::from(count) / tri_denom;
            if ratio >= 0.15 {
                tri_scores.insert(doc_idx, ratio);
            }
        }
        let mut tri_ranked: Vec<(usize, f64)> = tri_scores.iter().map(|(&i, &s)| (i, s)).collect();
        tri_ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| {
                    let ba = bm25_scores.get(&a.0).copied().unwrap_or(0.0);
                    let bb = bm25_scores.get(&b.0).copied().unwrap_or(0.0);
                    bb.total_cmp(&ba)
                })
                .then_with(|| a.0.cmp(&b.0))
        });

        // 3. Reciprocal Rank Fusion
        let mut fused: HashMap<usize, f64> = HashMap::new();
        let pool = limit.saturating_mul(6).max(32);
        for (rank0, &(doc_idx, _)) in bm25_ranked.iter().take(pool).enumerate() {
            *fused.entry(doc_idx).or_insert(0.0) += 1.0 / (RRF_K + (rank0 + 1) as f64);
        }
        for (rank0, &(doc_idx, _)) in tri_ranked.iter().take(pool).enumerate() {
            *fused.entry(doc_idx).or_insert(0.0) += 0.65 / (RRF_K + (rank0 + 1) as f64);
        }
        if let Some(brain_b) = global_ranker {
            // Re-rank Brain A's candidate pool (O(pool) instead of O(N)) when available,
            // falling back to all chunks only if Brain A produced no candidates.
            let cand_ids: Vec<usize> = if fused.is_empty() {
                (0..self.chunks.len()).collect()
            } else {
                let mut ids: Vec<usize> = fused.keys().copied().collect();
                ids.sort_unstable();
                ids
            };
            let cand_chunks: Vec<Chunk> = cand_ids
                .iter()
                .filter_map(|&id| self.chunks.get(id).cloned())
                .collect();
            for (rank0, (local_idx, _)) in brain_b.rank(query, &cand_chunks, pool).into_iter().enumerate() {
                if let Some(&doc_idx) = cand_ids.get(local_idx) {
                    *fused.entry(doc_idx).or_insert(0.0) += 0.85 / (RRF_K + (rank0 + 1) as f64);
                }
            }
        }

        let q_lower = query.trim().to_ascii_lowercase();
        if q_lower.len() >= 3 {
            let q_idents: Vec<&str> = q_lower
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .filter(|tok| {
                    tok.len() >= 4
                        && !matches!(
                            *tok,
                            "what" | "does" | "where" | "when" | "which" | "with" | "from"
                                | "into" | "that" | "this" | "have" | "return" | "returns"
                                | "func" | "function" | "struct" | "impl" | "class" | "file"
                        )
                })
                .collect();
            for (doc_idx, score) in &mut fused {
                if let Some(sym) = self.chunks.get(*doc_idx).and_then(|c| c.symbol.as_deref()) {
                    let sym_lower = sym.to_ascii_lowercase();
                    let exact_sub = sym_lower.contains(&q_lower);
                    let ident_hit = !exact_sub
                        && !q_idents.is_empty()
                        && sym_lower
                            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .any(|word| q_idents.contains(&word));
                    if exact_sub || ident_hit {
                        *score += 0.02;
                    }
                }
            }
        }
        let mut final_ranked: Vec<(usize, f64)> = fused.into_iter().collect();
        final_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        final_ranked
            .into_iter()
            .take(limit)
            .enumerate()
            .filter_map(|(rank0, (doc_idx, score))| {
                let chunk = self.chunks.get(doc_idx)?.clone();
                Some(SearchHit {
                    chunk,
                    score,
                    bm25_score: bm25_scores.get(&doc_idx).copied().unwrap_or(0.0),
                    trigram_score: tri_scores.get(&doc_idx).copied().unwrap_or(0.0),
                    rank: rank0 + 1,
                })
            })
            .collect()
    }

    /// Serializes this index into a compact little-endian `.axrag` binary file.
    pub fn save_binary(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut buf: Vec<u8> = Vec::with_capacity(1024 + self.chunks.len() * 128);
        buf.extend_from_slice(INDEX_MAGIC);
        buf.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        write_str(&mut buf, &self.root);

        buf.extend_from_slice(&(self.file_hashes.len() as u32).to_le_bytes());
        for (k, &v) in &self.file_hashes {
            write_str(&mut buf, k);
            buf.extend_from_slice(&v.to_le_bytes());
        }

        buf.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());
        for c in &self.chunks {
            write_str(&mut buf, &c.path);
            buf.extend_from_slice(&(c.start_line as u32).to_le_bytes());
            buf.extend_from_slice(&(c.end_line as u32).to_le_bytes());
            buf.push(encode_kind(c.kind));
            match &c.symbol {
                Some(sym) => {
                    buf.push(1);
                    write_str(&mut buf, sym);
                }
                None => buf.push(0),
            }
            write_str(&mut buf, &c.content);
            buf.extend_from_slice(&c.file_hash.to_le_bytes());
        }

        fs::write(path, buf)
    }

    /// Loads an `.axrag` binary file and rebuilds the BM25 + trigram inverted index.
    pub fn load_binary(path: &Path) -> std::io::Result<Self> {
        let data = fs::read(path)?;
        let mut cur = 0usize;
        if data.get(0..8) != Some(INDEX_MAGIC.as_slice()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid AXRAG magic header",
            ));
        }
        cur += 8;
        let version = read_u32(&data, &mut cur)?;
        if version != INDEX_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported AXRAG version {version}"),
            ));
        }
        let root = read_str(&data, &mut cur)?;
        let hash_count = read_u32(&data, &mut cur)? as usize;
        let mut file_hashes = HashMap::with_capacity(hash_count);
        for _ in 0..hash_count {
            let k = read_str(&data, &mut cur)?;
            let v = read_u64(&data, &mut cur)?;
            file_hashes.insert(k, v);
        }

        let chunk_count = read_u32(&data, &mut cur)? as usize;
        let mut chunks = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            let cpath = read_str(&data, &mut cur)?;
            let start_line = read_u32(&data, &mut cur)? as usize;
            let end_line = read_u32(&data, &mut cur)? as usize;
            let kind = decode_kind(read_u8(&data, &mut cur)?)?;
            let has_sym = read_u8(&data, &mut cur)?;
            let symbol = if has_sym == 1 {
                Some(read_str(&data, &mut cur)?)
            } else {
                None
            };
            let content = read_str(&data, &mut cur)?;
            let file_hash = read_u64(&data, &mut cur)?;
            chunks.push(Chunk {
                path: cpath,
                start_line,
                end_line,
                kind,
                symbol,
                content,
                file_hash,
            });
        }

        let mut idx = Self {
            root,
            file_hashes,
            chunks,
            ..Self::default()
        };
        idx.rebuild_inverted();
        Ok(idx)
    }
}

const fn encode_kind(kind: ChunkKind) -> u8 {
    match kind {
        ChunkKind::Code => 0,
        ChunkKind::Markdown => 1,
        ChunkKind::Text => 2,
        ChunkKind::JsonCsv => 3,
        ChunkKind::Pdf => 4,
    }
}

fn decode_kind(b: u8) -> std::io::Result<ChunkKind> {
    match b {
        0 => Ok(ChunkKind::Code),
        1 => Ok(ChunkKind::Markdown),
        2 => Ok(ChunkKind::Text),
        3 => Ok(ChunkKind::JsonCsv),
        4 => Ok(ChunkKind::Pdf),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unknown chunk kind byte {other}"),
        )),
    }
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn read_u8(data: &[u8], cur: &mut usize) -> std::io::Result<u8> {
    let b = *data.get(*cur).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated u8")
    })?;
    *cur += 1;
    Ok(b)
}

fn read_u32(data: &[u8], cur: &mut usize) -> std::io::Result<u32> {
    let slice = data.get(*cur..*cur + 4).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated u32")
    })?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    *cur += 4;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(data: &[u8], cur: &mut usize) -> std::io::Result<u64> {
    let slice = data.get(*cur..*cur + 8).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated u64")
    })?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    *cur += 8;
    Ok(u64::from_le_bytes(arr))
}

fn read_str(data: &[u8], cur: &mut usize) -> std::io::Result<String> {
    let len = read_u32(data, cur)? as usize;
    let slice = data.get(*cur..*cur + len).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated string")
    })?;
    *cur += len;
    String::from_utf8(slice.to_vec()).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad utf8: {e}"))
    })
}


/// Deterministic zero-dependency `GlobalRanker` scoring query-token coverage,
/// tightest token-window proximity, and declaration signal.
///
/// Serves as a fast local Brain B ranker while keeping the `GlobalRanker` trait
/// open for a future neural/Mamba-2 context scorer.
#[derive(Debug, Default, Clone, Copy)]
pub struct ProximityRanker;

impl GlobalRanker for ProximityRanker {
    fn rank(&self, query: &str, chunks: &[Chunk], limit: usize) -> Vec<(usize, f64)> {
        if chunks.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut q_terms = tokenize(query);
        q_terms.sort();
        q_terms.dedup();
        if q_terms.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(usize, f64)> = Vec::new();
        let q_len = q_terms.len() as f64;

        for (idx, chunk) in chunks.iter().enumerate() {
            let doc_tokens = tokenize(&chunk.content);
            if doc_tokens.is_empty() {
                continue;
            }
            let mut matched_positions: Vec<(usize, usize)> = Vec::new();
            let mut found = vec![false; q_terms.len()];

            for (pos, dtok) in doc_tokens.iter().enumerate() {
                if let Some(ti) = q_terms.iter().position(|qt| qt == dtok) {
                    found[ti] = true;
                    matched_positions.push((pos, ti));
                }
            }

            let cov_count = found.iter().filter(|&&f| f).count();
            if cov_count == 0 {
                continue;
            }
            let coverage = cov_count as f64 / q_len;

            // Tightest window covering at least `cov_count` distinct matched query terms.
            let proximity = if cov_count == 1 {
                0.5
            } else {
                let mut counts = vec![0usize; q_terms.len()];
                let mut have = 0usize;
                let mut left = 0usize;
                let mut best_span = usize::MAX;
                for right in 0..matched_positions.len() {
                    let (_, r_ti) = matched_positions[right];
                    if counts[r_ti] == 0 {
                        have += 1;
                    }
                    counts[r_ti] += 1;
                    while have == cov_count && left <= right {
                        let span = matched_positions[right].0 - matched_positions[left].0 + 1;
                        if span < best_span {
                            best_span = span;
                        }
                        let (_, l_ti) = matched_positions[left];
                        counts[l_ti] -= 1;
                        if counts[l_ti] == 0 {
                            have -= 1;
                        }
                        left += 1;
                    }
                }
                if best_span == usize::MAX {
                    0.0
                } else {
                    1.0 / (best_span as f64 - cov_count as f64).max(0.0).mul_add(0.15, 1.0)
                }
            };

            let def_bonus = chunk.symbol.as_deref().map_or(0.0, |sym| {
                let s = sym.trim_start();
                if s.starts_with("pub fn ")
                    || s.starts_with("fn ")
                    || s.starts_with("pub struct ")
                    || s.starts_with("struct ")
                    || s.starts_with("impl ")
                    || s.starts_with("class ")
                    || s.starts_with("def ")
                {
                    0.15
                } else {
                    0.0
                }
            });

            let score = coverage.mul_add(0.65, proximity.mul_add(0.35, def_bonus));
            scored.push((idx, score));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(limit);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_and_trigram_rrf_find_exact_symbol_and_roundtrip_binary() {
        let mut idx = RagIndex::new("demo");
        idx.chunks = vec![
            Chunk {
                path: "crates/axion-core/src/arch.rs".to_string(),
                start_line: 100,
                end_line: 120,
                kind: ChunkKind::Code,
                symbol: Some("pub fn roofline_analyze".to_string()),
                content: "pub fn roofline_analyze(flops: f64, bytes: f64) -> f64 { flops / bytes }"
                    .to_string(),
                file_hash: 1,
            },
            Chunk {
                path: "docs/notes.md".to_string(),
                start_line: 1,
                end_line: 10,
                kind: ChunkKind::Markdown,
                symbol: Some("# Coffee".to_string()),
                content: "Ethiopian Yirgacheffe pour-over recipe.".to_string(),
                file_hash: 2,
            },
        ];
        idx.file_hashes
            .insert("crates/axion-core/src/arch.rs".to_string(), 1);
        idx.file_hashes.insert("docs/notes.md".to_string(), 2);
        idx.rebuild_inverted();

        let hits = idx.search("roofline_analyze", 2);
        assert_eq!(hits[0].chunk.path, "crates/axion-core/src/arch.rs");
        assert_eq!(hits[0].chunk.start_line, 100);

        let tmp = std::env::temp_dir().join(format!("axion_rag_idx_test_{}.axrag", std::process::id()));
        assert!(idx.save_binary(&tmp).is_ok());
        let loaded = RagIndex::load_binary(&tmp);
        assert!(loaded.is_ok());
        if let Ok(reloaded) = loaded {
            assert_eq!(reloaded.chunks.len(), 2);
            let rhits = reloaded.search("Yirgacheffe", 1);
            assert_eq!(rhits[0].chunk.path, "docs/notes.md");
        }
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn proximity_ranker_prefers_tight_cooccurrence_and_declaration() {
        let mut idx = RagIndex::new("demo");
        idx.chunks = vec![
            Chunk {
                path: "scattered.rs".to_string(),
                start_line: 1,
                end_line: 20,
                kind: ChunkKind::Code,
                symbol: None,
                content: "roofline_analyze alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron return".to_string(),
                file_hash: 1,
            },
            Chunk {
                path: "arch.rs".to_string(),
                start_line: 208,
                end_line: 241,
                kind: ChunkKind::Code,
                symbol: Some("pub fn roofline_analyze".to_string()),
                content: "pub fn roofline_analyze(flops: f64) -> Option<RooflineReport> { return None; }".to_string(),
                file_hash: 2,
            },
        ];
        idx.rebuild_inverted();

        let ranked = ProximityRanker.rank("roofline_analyze return", &idx.chunks, 2);
        assert_eq!(ranked.first().map(|r| r.0), Some(1));
        assert!(ranked[0].1 > ranked[1].1);

        let hits = idx.search_with_global("roofline_analyze return", 2, Some(&ProximityRanker));
        assert_eq!(hits.first().map(|h| h.chunk.path.as_str()), Some("arch.rs"));
    }
}