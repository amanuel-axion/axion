//! Dual-Brain local RAG & codebase/document intelligence.
//!
//! Zero external crates beyond `serde`:
//! - `ingest`: AST-like boundary chunking, Markdown/text/JSON/CSV/PDF extraction, FNV-1a hashing.
//! - `index`: Brain A (BM25 + Trigram), RRF fusion, Brain B `GlobalRanker` hook, `.axrag` persistence.
//! - `verify`: Strict `[path:start-end]` citation formatter and anti-hallucination guard.
//! - `pdf_vision` & `ocr`: Embedded PDF image `XObject` extraction & bitmap preprocessing.
//! - `graph`: Cross-file symbol definition and call-graph traversal across 15 languages.
//! - `agent_rag`: Multi-hop Search-Inspect-Refine retrieval loop.
//! - `mapreduce`: Hierarchical Map-Reduce summarization pipeline.

pub mod agent_rag;
pub mod graph;
pub mod index;
pub mod inflate;
pub mod ingest;
pub mod mapreduce;
pub mod ocr;
pub mod pdf_vision;
pub mod verify;

pub use agent_rag::{run_agent_rag, AgentRagConfig, AgentRagReport, AgentStep, AgentToolKind};
pub use index::{default_index_path, tokenize, GlobalRanker, IndexUpdateStats, ProximityRanker, RagIndex, SearchHit};
pub use ingest::{
    chunk_document, collect_supported_files, extract_docx_text, extract_pdf_text, ingest_path, is_supported_extension,
    Chunk, ChunkKind, IngestReport,
};
pub use mapreduce::{extractive_summarize_batch, run_mapreduce, MapReduceConfig, MapReducePass, MapReduceReport};
pub use verify::{
    extract_citations, format_rag_context, format_rag_context_budgeted, sanitize_untrusted_text, verify_rag_citations, CitationRef, RagAudit,
    INSUFFICIENT_CONTEXT_REFUSAL, RAG_STRICT_SYSTEM_RULE,
};

pub mod temporal;
