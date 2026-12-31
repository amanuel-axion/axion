//! Dual-Brain local RAG & codebase/document intelligence.
//!
//! Zero external crates beyond `serde`:
//! - `ingest`: AST-like boundary chunking, Markdown/text/JSON/CSV/PDF extraction, FNV-1a hashing.
//! - `index`: Brain A (BM25 + Trigram), RRF fusion, Brain B `GlobalRanker` hook, `.axrag` persistence.
//! - `verify`: Strict `[path:start-end]` citation formatter and anti-hallucination guard.

pub mod graph;
pub mod index;
pub mod ocr;
pub mod pdf_vision;
pub mod inflate;
pub mod ingest;
pub mod verify;

pub use index::{default_index_path, tokenize, GlobalRanker, ProximityRanker, IndexUpdateStats, RagIndex, SearchHit};
pub use ingest::{
    chunk_document, collect_supported_files, extract_docx_text, extract_pdf_text, ingest_path, is_supported_extension,
    Chunk, ChunkKind, IngestReport,
};
pub use verify::{
    extract_citations, format_rag_context, format_rag_context_budgeted, verify_rag_citations, CitationRef, RagAudit,
    INSUFFICIENT_CONTEXT_REFUSAL, RAG_STRICT_SYSTEM_RULE,
};
