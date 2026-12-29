//! Dual-Brain local RAG & codebase/document intelligence.
//!
//! Zero external crates beyond `serde`:
//! - `ingest`: AST-like boundary chunking, Markdown/text/JSON/CSV/PDF extraction, FNV-1a hashing.

pub mod ingest;

pub use ingest::{
    chunk_document, collect_supported_files, extract_pdf_text, ingest_path, is_supported_extension,
    Chunk, ChunkKind, IngestReport,
};
