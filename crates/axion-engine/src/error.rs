use std::io;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("not a GGUF file (missing GGUF magic header)")]
    InvalidMagic,

    #[error("unsupported GGUF version {0} (expected 2 or 3)")]
    UnsupportedVersion(u32),

    #[error("unsupported GGUF metadata value type: {0}")]
    UnsupportedValueType(u32),

    #[error("unexpected EOF while reading GGUF data")]
    UnexpectedEof,

    #[error("integer overflow or truncation in GGUF field: {0}")]
    Overflow(&'static str),

    #[error("missing required metadata key: {0}")]
    MissingMetadata(&'static str),

    #[error("tensor not found: {0}")]
    TensorNotFound(String),

    #[error("unsupported tensor quantization type {found:?} for {name} (expected {expected:?})")]
    UnsupportedTensorType {
        name: String,
        found: u32,
        expected: u32,
    },

    #[error("tensor {name} shape mismatch: {detail}")]
    ShapeMismatch { name: String, detail: String },

    #[error("token id {token_id} out of range for vocab size {vocab_size}")]
    InvalidTokenId { token_id: usize, vocab_size: usize },

    #[error("sequence length overflow: position {pos} >= max_seq_len {max_seq_len}")]
    SequenceOverflow { pos: usize, max_seq_len: usize },

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

pub type EngineResult<T> = Result<T, EngineError>;
