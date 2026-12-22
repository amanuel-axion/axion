pub mod cursor;
pub mod types;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use memmap2::Mmap;
use serde::Serialize;

use crate::error::{EngineError, EngineResult};
use crate::gguf::cursor::{Cursor, MetaValue};
use crate::gguf::types::{GgmlType, GgufValueType};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub const fn type_name(&self) -> &'static str {
        self.ggml_type.name()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufSummary {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub architecture: String,
    pub name: Option<String>,
    pub context_length: Option<u64>,
    pub block_count: Option<u64>,
    pub embedding_length: Option<u64>,
    pub feed_forward_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub rms_eps: Option<f32>,
    pub rope_freq_base: Option<f32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub chat_template: Option<String>,
    pub alignment: usize,
    pub data_offset: usize,
    pub file_size_mb: f64,
    pub tensors: Vec<TensorInfo>,
}

pub struct ParsedGguf {
    pub summary: GgufSummary,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
}

const fn align_up(offset: usize, alignment: usize) -> usize {
    if alignment == 0 {
        return offset;
    }
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

fn read_string_array(cur: &mut Cursor<'_>) -> EngineResult<Vec<String>> {
    let elem_type = GgufValueType::from_u32(cur.read_u32()?)?;
    let count = cur.read_usize("string array count")?;
    if elem_type != GgufValueType::String {
        for _ in 0..count {
            cur.skip_value(elem_type)?;
        }
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(count.min(262_144));
    for _ in 0..count {
        out.push(cur.read_string()?);
    }
    Ok(out)
}

fn parse_internal(
    bytes: &[u8],
    file_size_bytes: u64,
    load_vocab: bool,
) -> EngineResult<ParsedGguf> {
    let mut cur = Cursor::new(bytes);
    let magic = cur.read_array::<4>()?;
    if &magic != GGUF_MAGIC {
        return Err(EngineError::InvalidMagic);
    }

    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(EngineError::UnsupportedVersion(version));
    }

    let tensor_count = cur.read_u64()?;
    let metadata_kv_count = cur.read_u64()?;
    let mut meta: BTreeMap<String, MetaValue> = BTreeMap::new();
    let mut tokens = Vec::new();
    let mut merges = Vec::new();

    for _ in 0..metadata_kv_count {
        let key = cur.read_string()?;
        let vtype = GgufValueType::from_u32(cur.read_u32()?)?;

        if load_vocab && key == "tokenizer.ggml.tokens" && vtype == GgufValueType::Array {
            tokens = read_string_array(&mut cur)?;
            continue;
        }
        if load_vocab && key == "tokenizer.ggml.merges" && vtype == GgufValueType::Array {
            merges = read_string_array(&mut cur)?;
            continue;
        }

        if key.starts_with("general.")
            || key.ends_with(".context_length")
            || key.ends_with(".block_count")
            || key.ends_with(".embedding_length")
            || key.ends_with(".feed_forward_length")
            || key.ends_with(".attention.head_count")
            || key.ends_with(".attention.head_count_kv")
            || key.ends_with(".attention.layer_norm_rms_epsilon")
            || key.ends_with(".rope.freq_base")
            || key == "tokenizer.chat_template"
            || key == "tokenizer.ggml.bos_token_id"
            || key == "tokenizer.ggml.eos_token_id"
        {
            let val = cur.read_value(vtype)?;
            meta.insert(key, val);
        } else {
            cur.skip_value(vtype)?;
        }
    }

    let tensor_cap = usize::try_from(tensor_count).unwrap_or(0).min(4096);
    let mut tensors = Vec::with_capacity(tensor_cap);
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        let n_dims =
            usize::try_from(cur.read_u32()?).map_err(|_| EngineError::Overflow("tensor n_dims"))?;
        let mut dims = Vec::with_capacity(n_dims.min(8));
        for _ in 0..n_dims {
            dims.push(cur.read_u64()?);
        }
        let ggml_type = GgmlType::from_u32(cur.read_u32()?);
        let offset = cur.read_u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let alignment = match meta.get("general.alignment") {
        Some(MetaValue::U64(n)) if *n > 0 => usize::try_from(*n).unwrap_or(DEFAULT_ALIGNMENT),
        _ => DEFAULT_ALIGNMENT,
    };
    let data_offset = align_up(cur.pos, alignment);

    let architecture = match meta.get("general.architecture") {
        Some(MetaValue::Str(s)) => s.clone(),
        _ => "unknown".to_string(),
    };
    let name = match meta.get("general.name") {
        Some(MetaValue::Str(s)) => Some(s.clone()),
        _ => None,
    };
    let chat_template = match meta.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => Some(s.clone()),
        _ => None,
    };
    let get_u64 = |suffix: &str| {
        let key = format!("{architecture}.{suffix}");
        match meta.get(&key) {
            Some(MetaValue::U64(n)) => Some(*n),
            _ => None,
        }
    };
    let get_f32 = |suffix: &str| {
        let key = format!("{architecture}.{suffix}");
        match meta.get(&key) {
            Some(MetaValue::F32(f)) => Some(*f),
            _ => None,
        }
    };
    let bos_token_id = match meta.get("tokenizer.ggml.bos_token_id") {
        Some(MetaValue::U64(n)) => u32::try_from(*n).ok(),
        _ => None,
    };
    let eos_token_id = match meta.get("tokenizer.ggml.eos_token_id") {
        Some(MetaValue::U64(n)) => u32::try_from(*n).ok(),
        _ => None,
    };

    Ok(ParsedGguf {
        summary: GgufSummary {
            version,
            tensor_count,
            metadata_kv_count,
            context_length: get_u64("context_length"),
            block_count: get_u64("block_count"),
            embedding_length: get_u64("embedding_length"),
            feed_forward_length: get_u64("feed_forward_length"),
            head_count: get_u64("attention.head_count"),
            head_count_kv: get_u64("attention.head_count_kv"),
            rms_eps: get_f32("attention.layer_norm_rms_epsilon"),
            rope_freq_base: get_f32("rope.freq_base"),
            bos_token_id,
            eos_token_id,
            chat_template,
            alignment,
            data_offset,
            architecture,
            name,
            file_size_mb: file_size_bytes as f64 / (1024.0 * 1024.0),
            tensors,
        },
        tokens,
        merges,
    })
}

pub fn parse_gguf_bytes(bytes: &[u8], file_size_bytes: u64) -> EngineResult<GgufSummary> {
    Ok(parse_internal(bytes, file_size_bytes, false)?.summary)
}

pub fn parse_gguf_with_vocab(bytes: &[u8], file_size_bytes: u64) -> EngineResult<ParsedGguf> {
    parse_internal(bytes, file_size_bytes, true)
}

pub fn inspect_gguf_file(path: &Path) -> EngineResult<GgufSummary> {
    let file = File::open(path)?;
    let file_size = file.metadata()?.len();
    // SAFETY: Read-only memory map of an immutable model file during metadata inspection.
    let mmap = unsafe { Mmap::map(&file)? };
    parse_gguf_bytes(&mmap, file_size)
}

pub fn blake3_file(path: &Path) -> EngineResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("b3:{}", hasher.finalize().to_hex()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_valid_gguf_v3_header_and_tensor_info() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());

        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "llama");

        push_str(&mut buf, "llama.context_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&8192u32.to_le_bytes());

        push_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&28u32.to_le_bytes());

        push_str(&mut buf, "output_norm.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&576u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let summary = parse_gguf_bytes(&buf, buf.len() as u64).ok();
        assert!(summary.is_some());
        if let Some(s) = summary {
            assert_eq!(s.version, 3);
            assert_eq!(s.architecture, "llama");
            assert_eq!(s.tensors[0].ggml_type, GgmlType::F32);
            assert_eq!(s.data_offset % 32, 0);
        }
    }

    #[test]
    fn rejects_corrupted_and_truncated_gguf_without_panic() {
        assert!(matches!(
            parse_gguf_bytes(b"", 0),
            Err(EngineError::UnexpectedEof)
        ));
        assert!(matches!(
            parse_gguf_bytes(b"NOPE1234", 8),
            Err(EngineError::InvalidMagic)
        ));
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(b"GGUF");
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            parse_gguf_bytes(&bad_ver, 8),
            Err(EngineError::UnsupportedVersion(99))
        ));
        // Huge claimed string length -> must return EOF error, never panic/OOM
        let mut huge_str = Vec::new();
        huge_str.extend_from_slice(b"GGUF");
        huge_str.extend_from_slice(&3u32.to_le_bytes());
        huge_str.extend_from_slice(&0u64.to_le_bytes());
        huge_str.extend_from_slice(&1u64.to_le_bytes());
        huge_str.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse_gguf_bytes(&huge_str, huge_str.len() as u64).is_err());
    }
}
