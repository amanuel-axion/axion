use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Serialize;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn type_name(&self) -> &'static str {
        match self.ggml_type {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            9 => "Q8_1",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            15 => "Q8_K",
            30 => "BF16",
            _ => "OTHER",
        }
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

#[derive(Debug, Clone)]
enum MetaValue {
    U64(u64),
    F32(f32),
    Str(String),
    Other,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).context("GGUF offset overflow")?;
        if end > self.data.len() {
            bail!("unexpected EOF while reading GGUF metadata");
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_value(&mut self, vtype: u32) -> Result<()> {
        match vtype {
            0 | 1 | 7 => {
                let _ = self.read_u8()?;
            }
            2 | 3 => {
                let _ = self.read_u16()?;
            }
            4..=6 => {
                let _ = self.read_u32()?;
            }
            8 => {
                let len = self.read_u64()? as usize;
                let _ = self.read_bytes(len)?;
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            10..=12 => {
                let _ = self.read_u64()?;
            }
            other => bail!("unsupported GGUF metadata value type: {other}"),
        }
        Ok(())
    }

    fn read_value(&mut self, vtype: u32) -> Result<MetaValue> {
        match vtype {
            0 => Ok(MetaValue::U64(self.read_u8()? as u64)),
            1 => Ok(MetaValue::U64(self.read_u8()? as i8 as u64)),
            2 => Ok(MetaValue::U64(self.read_u16()? as u64)),
            3 => Ok(MetaValue::U64(self.read_u16()? as i16 as u64)),
            4 => Ok(MetaValue::U64(self.read_u32()? as u64)),
            5 => Ok(MetaValue::U64(self.read_u32()? as i32 as u64)),
            6 => Ok(MetaValue::F32(self.read_f32()?)),
            7 => {
                self.skip_value(7)?;
                Ok(MetaValue::Other)
            }
            8 => Ok(MetaValue::Str(self.read_string()?)),
            9 => {
                self.skip_value(9)?;
                Ok(MetaValue::Other)
            }
            10 | 11 => Ok(MetaValue::U64(self.read_u64()?)),
            12 => {
                self.skip_value(12)?;
                Ok(MetaValue::Other)
            }
            other => bail!("unsupported GGUF metadata value type: {other}"),
        }
    }
}

fn align_up(offset: usize, alignment: usize) -> usize {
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

fn parse_internal(
    bytes: &[u8],
    file_size_bytes: u64,
    load_tokens: bool,
) -> Result<(GgufSummary, Vec<String>)> {
    let mut cur = Cursor::new(bytes);
    let magic = cur.read_bytes(4)?;
    if magic != GGUF_MAGIC {
        bail!("not a GGUF file (missing GGUF magic header)");
    }

    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {version} (expected 2 or 3)");
    }

    let tensor_count = cur.read_u64()?;
    let metadata_kv_count = cur.read_u64()?;
    let mut meta: BTreeMap<String, MetaValue> = BTreeMap::new();
    let mut tokens: Vec<String> = Vec::new();

    for _ in 0..metadata_kv_count {
        let key = cur.read_string()?;
        let vtype = cur.read_u32()?;

        if load_tokens && key == "tokenizer.ggml.tokens" && vtype == 9 {
            let elem_type = cur.read_u32()?;
            let count = cur.read_u64()? as usize;
            if elem_type == 8 {
                tokens.reserve(count);
                for _ in 0..count {
                    tokens.push(cur.read_string()?);
                }
            } else {
                for _ in 0..count {
                    cur.skip_value(elem_type)?;
                }
            }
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

    let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        let n_dims = cur.read_u32()?;
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(cur.read_u64()?);
        }
        let ggml_type = cur.read_u32()?;
        let offset = cur.read_u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let alignment = match meta.get("general.alignment") {
        Some(MetaValue::U64(n)) if *n > 0 => *n as usize,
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
        Some(MetaValue::U64(n)) => Some(*n as u32),
        _ => None,
    };
    let eos_token_id = match meta.get("tokenizer.ggml.eos_token_id") {
        Some(MetaValue::U64(n)) => Some(*n as u32),
        _ => None,
    };

    let summary = GgufSummary {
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
    };
    Ok((summary, tokens))
}

pub fn parse_gguf_bytes(bytes: &[u8], file_size_bytes: u64) -> Result<GgufSummary> {
    let (summary, _) = parse_internal(bytes, file_size_bytes, false)?;
    Ok(summary)
}

pub fn parse_gguf_with_tokens(
    bytes: &[u8],
    file_size_bytes: u64,
) -> Result<(GgufSummary, Vec<String>)> {
    parse_internal(bytes, file_size_bytes, true)
}

pub fn inspect_gguf_file(path: &Path) -> Result<GgufSummary> {
    let file = File::open(path)
        .with_context(|| format!("failed to open model file {}", path.display()))?;
    let file_size = file.metadata()?.len();
    // SAFETY: read-only memory map of an immutable model file during inspection.
    let mmap = unsafe { Mmap::map(&file)? };
    parse_gguf_bytes(&mmap, file_size)
}

pub fn blake3_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open {} for hashing", path.display()))?;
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

        let summary = parse_gguf_bytes(&buf, buf.len() as u64).unwrap();
        assert_eq!(summary.version, 3);
        assert_eq!(summary.tensor_count, 1);
        assert_eq!(summary.architecture, "llama");
        assert_eq!(summary.context_length, Some(8192));
        assert_eq!(summary.block_count, Some(28));
        assert_eq!(summary.tensors[0].name, "output_norm.weight");
        assert_eq!(summary.tensors[0].type_name(), "F32");
        assert_eq!(summary.tensors[0].dims, vec![576]);
        assert_eq!(summary.data_offset % 32, 0);
    }
}
