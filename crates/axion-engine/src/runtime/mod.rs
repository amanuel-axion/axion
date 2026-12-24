pub mod pool;
pub mod sampling;

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use memmap2::Mmap;

use crate::error::{EngineError, EngineResult};
use crate::gguf::types::GgmlType;
use crate::gguf::{parse_gguf_with_vocab, GgufSummary, TensorInfo};
use crate::kernels::q4_k::{dequantize_q4_k_block, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS};
use crate::kernels::q6_k::{dequantize_q6_k_block, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS};
use crate::kernels::q8_0::{dequantize_q8_0_block, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use crate::kernels::q8_act::{dot_q4_k_q8_row, dot_q6_k_q8_row, quantize_activations, Q8ActBlock};
use crate::math::{apply_rope_neox, apply_rope_with_freqs, rmsnorm, silu, softmax_in_place};
use crate::runtime::pool::ThreadPool;
use crate::tokenizer::Tokenizer;

pub use crate::runtime::sampling::{argmax, sample_token, SamplerConfig};

#[derive(Debug, Clone)]
struct TensorView {
    range: Range<usize>,
    kind: GgmlType,
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q: TensorView,
    attn_q_bias: Option<Vec<f32>>,
    attn_k: TensorView,
    attn_k_bias: Option<Vec<f32>>,
    attn_v: TensorView,
    attn_v_bias: Option<Vec<f32>>,
    attn_output: TensorView,
    ffn_gate: TensorView,
    ffn_up: TensorView,
    ffn_down: TensorView,
}

pub struct LlamaModel {
    mmap: Arc<Mmap>,
    pool: Mutex<ThreadPool>,
    n_threads: usize,
    pub summary: GgufSummary,
    pub tokenizer: Tokenizer,
    token_embd: TensorView,
    output_head: TensorView,
    output_norm: Vec<f32>,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<LayerWeights>,
    pub n_layers: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub max_seq_len: usize,
    use_neox_rope: bool,
}

fn tensor_byte_size(name: &str, kind: GgmlType, elems: usize) -> EngineResult<usize> {
    match kind {
        GgmlType::F32 => elems
            .checked_mul(4)
            .ok_or(EngineError::Overflow("F32 byte size")),
        GgmlType::Q8_0 => {
            if !elems.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                return Err(EngineError::ShapeMismatch {
                    name: name.to_string(),
                    detail: format!("element count {elems} not divisible by {Q8_0_BLOCK_ELEMS}"),
                });
            }
            (elems / Q8_0_BLOCK_ELEMS)
                .checked_mul(Q8_0_BLOCK_BYTES)
                .ok_or(EngineError::Overflow("Q8_0 byte size"))
        }
        GgmlType::Q4K => {
            if !elems.is_multiple_of(Q4_K_BLOCK_ELEMS) {
                return Err(EngineError::ShapeMismatch {
                    name: name.to_string(),
                    detail: format!("element count {elems} not divisible by {Q4_K_BLOCK_ELEMS}"),
                });
            }
            (elems / Q4_K_BLOCK_ELEMS)
                .checked_mul(Q4_K_BLOCK_BYTES)
                .ok_or(EngineError::Overflow("Q4_K byte size"))
        }
        GgmlType::Q6K => {
            if !elems.is_multiple_of(Q6_K_BLOCK_ELEMS) {
                return Err(EngineError::ShapeMismatch {
                    name: name.to_string(),
                    detail: format!("element count {elems} not divisible by {Q6_K_BLOCK_ELEMS}"),
                });
            }
            (elems / Q6_K_BLOCK_ELEMS)
                .checked_mul(Q6_K_BLOCK_BYTES)
                .ok_or(EngineError::Overflow("Q6_K byte size"))
        }
        other => Err(EngineError::UnsupportedTensorType {
            name: name.to_string(),
            found: other.as_u32(),
            expected: GgmlType::Q4K.as_u32(),
        }),
    }
}

fn resolve_quant_tensor(
    map: &HashMap<String, TensorInfo>,
    data_offset: usize,
    file_len: usize,
    name: &str,
) -> EngineResult<TensorView> {
    let info = map
        .get(name)
        .ok_or_else(|| EngineError::TensorNotFound(name.to_string()))?;
    if !matches!(
        info.ggml_type,
        GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K
    ) {
        return Err(EngineError::UnsupportedTensorType {
            name: name.to_string(),
            found: info.ggml_type.as_u32(),
            expected: GgmlType::Q4K.as_u32(),
        });
    }
    let off = usize::try_from(info.offset).map_err(|_| EngineError::Overflow("tensor offset"))?;
    let start = data_offset
        .checked_add(off)
        .ok_or(EngineError::Overflow("tensor start"))?;

    let mut elems = 1usize;
    for &d in &info.dims {
        let dim = usize::try_from(d).map_err(|_| EngineError::Overflow("tensor dim"))?;
        elems = elems
            .checked_mul(dim)
            .ok_or(EngineError::Overflow("tensor elems"))?;
    }

    let nbytes = tensor_byte_size(name, info.ggml_type, elems)?;
    let end = start
        .checked_add(nbytes)
        .ok_or(EngineError::Overflow("tensor end"))?;
    if end > file_len {
        return Err(EngineError::UnexpectedEof);
    }
    Ok(TensorView {
        range: start..end,
        kind: info.ggml_type,
    })
}

fn resolve_f32_range(
    map: &HashMap<String, TensorInfo>,
    data_offset: usize,
    file_len: usize,
    name: &str,
) -> EngineResult<Range<usize>> {
    let info = map
        .get(name)
        .ok_or_else(|| EngineError::TensorNotFound(name.to_string()))?;
    if info.ggml_type != GgmlType::F32 {
        return Err(EngineError::UnsupportedTensorType {
            name: name.to_string(),
            found: info.ggml_type.as_u32(),
            expected: GgmlType::F32.as_u32(),
        });
    }
    let off = usize::try_from(info.offset).map_err(|_| EngineError::Overflow("tensor offset"))?;
    let start = data_offset
        .checked_add(off)
        .ok_or(EngineError::Overflow("tensor start"))?;

    let mut elems = 1usize;
    for &d in &info.dims {
        let dim = usize::try_from(d).map_err(|_| EngineError::Overflow("tensor dim"))?;
        elems = elems
            .checked_mul(dim)
            .ok_or(EngineError::Overflow("tensor elems"))?;
    }

    let nbytes = tensor_byte_size(name, GgmlType::F32, elems)?;
    let end = start
        .checked_add(nbytes)
        .ok_or(EngineError::Overflow("tensor end"))?;
    if end > file_len {
        return Err(EngineError::UnexpectedEof);
    }
    Ok(start..end)
}

fn load_optional_f32(
    map: &HashMap<String, TensorInfo>,
    mmap: &Mmap,
    data_offset: usize,
    file_len: usize,
    name: &str,
) -> EngineResult<Option<Vec<f32>>> {
    if !map.contains_key(name) {
        return Ok(None);
    }
    let range = resolve_f32_range(map, data_offset, file_len, name)?;
    Ok(Some(read_f32_range(mmap, range)))
}

fn read_f32_range(mmap: &Mmap, range: Range<usize>) -> Vec<f32> {
    let bytes = &mmap[range];
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    out
}

fn matmul_quant_q8_act(
    data: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    n_threads: usize,
    dot_row: fn(&[u8], &[Q8ActBlock], &[f32]) -> f32,
) {
    let mut y = Vec::new();
    quantize_activations(x, &mut y);
    let rows = out.len();
    if rows < 256 || n_threads <= 1 {
        for (i, dst) in out.iter_mut().enumerate() {
            let row = &data[i * row_bytes..(i + 1) * row_bytes];
            *dst = dot_row(row, &y, x);
        }
        return;
    }

    let y_ref = &y;
    let workers = n_threads.min(rows);
    let chunk = rows.div_ceil(workers);
    std::thread::scope(|s| {
        for (t, out_slice) in out.chunks_mut(chunk).enumerate() {
            let start_row = t * chunk;
            s.spawn(move || {
                for (local, dst) in out_slice.iter_mut().enumerate() {
                    let r = start_row + local;
                    let row = &data[r * row_bytes..(r + 1) * row_bytes];
                    *dst = dot_row(row, y_ref, x);
                }
            });
        }
    });
}

impl LlamaModel {
    pub fn load(path: &Path, max_seq_len: usize) -> EngineResult<Self> {
        let file = File::open(path)?;
        let file_size = file.metadata()?.len();
        // SAFETY: Read-only memory map of an immutable model file kept alive via Arc<Mmap>.
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        let parsed = parse_gguf_with_vocab(&mmap, file_size)?;
        let summary = parsed.summary;

        let n_layers = usize::try_from(
            summary
                .block_count
                .ok_or(EngineError::MissingMetadata("block_count"))?,
        )
        .map_err(|_| EngineError::Overflow("block_count"))?;
        let dim = usize::try_from(
            summary
                .embedding_length
                .ok_or(EngineError::MissingMetadata("embedding_length"))?,
        )
        .map_err(|_| EngineError::Overflow("embedding_length"))?;
        let hidden_dim = usize::try_from(
            summary
                .feed_forward_length
                .ok_or(EngineError::MissingMetadata("feed_forward_length"))?,
        )
        .map_err(|_| EngineError::Overflow("feed_forward_length"))?;
        let n_heads = usize::try_from(
            summary
                .head_count
                .ok_or(EngineError::MissingMetadata("head_count"))?,
        )
        .map_err(|_| EngineError::Overflow("head_count"))?;
        let n_kv_heads = usize::try_from(summary.head_count_kv.unwrap_or(n_heads as u64))
            .map_err(|_| EngineError::Overflow("head_count_kv"))?;
        let head_dim = dim / n_heads;
        let rms_eps = summary.rms_eps.unwrap_or(1e-5);
        let rope_freq_base = summary.rope_freq_base.unwrap_or(10_000.0);

        let mut tensor_map = HashMap::with_capacity(summary.tensors.len());
        for t in &summary.tensors {
            tensor_map.insert(t.name.clone(), t.clone());
        }

        let embd_info = tensor_map
            .get("token_embd.weight")
            .ok_or_else(|| EngineError::TensorNotFound("token_embd.weight".into()))?;
        let vocab_size = usize::try_from(embd_info.dims.get(1).copied().ok_or_else(|| {
            EngineError::ShapeMismatch {
                name: "token_embd.weight".into(),
                detail: "missing vocab dimension".into(),
            }
        })?)
        .map_err(|_| EngineError::Overflow("vocab_size"))?;

        let d_off = summary.data_offset;
        let f_len = mmap.len();
        let token_embd = resolve_quant_tensor(&tensor_map, d_off, f_len, "token_embd.weight")?;
        let output_head = if tensor_map.contains_key("output.weight") {
            resolve_quant_tensor(&tensor_map, d_off, f_len, "output.weight")?
        } else {
            token_embd.clone()
        };
        let norm_range = resolve_f32_range(&tensor_map, d_off, f_len, "output_norm.weight")?;
        let output_norm = read_f32_range(&mmap, norm_range);
        let rope_freqs = if tensor_map.contains_key("rope_freqs.weight") {
            let rf = resolve_f32_range(&tensor_map, d_off, f_len, "rope_freqs.weight")?;
            Some(read_f32_range(&mmap, rf))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let an = resolve_f32_range(
                &tensor_map,
                d_off,
                f_len,
                &format!("blk.{l}.attn_norm.weight"),
            )?;
            let fnm = resolve_f32_range(
                &tensor_map,
                d_off,
                f_len,
                &format!("blk.{l}.ffn_norm.weight"),
            )?;
            layers.push(LayerWeights {
                attn_norm: read_f32_range(&mmap, an),
                ffn_norm: read_f32_range(&mmap, fnm),
                attn_q: resolve_quant_tensor(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_q.weight"),
                )?,
                attn_q_bias: load_optional_f32(
                    &tensor_map,
                    &mmap,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_q.bias"),
                )?,
                attn_k: resolve_quant_tensor(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_k.weight"),
                )?,
                attn_k_bias: load_optional_f32(
                    &tensor_map,
                    &mmap,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_k.bias"),
                )?,
                attn_v: resolve_quant_tensor(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_v.weight"),
                )?,
                attn_v_bias: load_optional_f32(
                    &tensor_map,
                    &mmap,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_v.bias"),
                )?,
                attn_output: resolve_quant_tensor(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_output.weight"),
                )?,
                ffn_gate: resolve_quant_tensor(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_gate.weight"),
                )?,
                ffn_up: resolve_quant_tensor(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_up.weight"),
                )?,
                ffn_down: resolve_quant_tensor(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_down.weight"),
                )?,
            });
        }

        let n_threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let pool = Mutex::new(ThreadPool::new(Arc::clone(&mmap), n_threads));
        let tokenizer = Tokenizer::new(
            parsed.tokens,
            parsed.merges,
            summary.bos_token_id,
            summary.eos_token_id,
        );

        let use_neox_rope = summary.architecture.to_ascii_lowercase().contains("qwen2");
        Ok(Self {
            mmap,
            pool,
            n_threads,
            summary,
            tokenizer,
            token_embd,
            output_head,
            output_norm,
            rope_freqs,
            layers,
            n_layers,
            dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            rms_eps,
            rope_freq_base,
            max_seq_len,
            use_neox_rope,
        })
    }

    pub fn new_session(&self) -> InferenceSession<'_> {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let cache_size = self.n_layers * self.max_seq_len * kv_dim;
        InferenceSession {
            model: self,
            pos: 0,
            kv_dim,
            k_cache: vec![0.0; cache_size],
            v_cache: vec![0.0; cache_size],
            x: vec![0.0; self.dim],
            xb: vec![0.0; self.dim],
            xb2: vec![0.0; self.dim],
            q: vec![0.0; self.dim],
            k_cur: vec![0.0; kv_dim],
            v_cur: vec![0.0; kv_dim],
            hb: vec![0.0; self.hidden_dim],
            hb2: vec![0.0; self.hidden_dim],
            att: vec![0.0; self.max_seq_len],
            logits: vec![0.0; self.vocab_size],
        }
    }

    fn embed_token(&self, token_id: usize, out: &mut [f32]) {
        let bytes = &self.mmap[self.token_embd.range.clone()];
        match self.token_embd.kind {
            GgmlType::Q8_0 => {
                let row_bytes = (self.dim / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                for b in 0..(self.dim / Q8_0_BLOCK_ELEMS) {
                    let block = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    dequantize_q8_0_block(
                        block,
                        &mut out[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS],
                    );
                }
            }
            GgmlType::Q4K => {
                let row_bytes = (self.dim / Q4_K_BLOCK_ELEMS) * Q4_K_BLOCK_BYTES;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                for b in 0..(self.dim / Q4_K_BLOCK_ELEMS) {
                    let block = &row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
                    dequantize_q4_k_block(
                        block,
                        &mut out[b * Q4_K_BLOCK_ELEMS..(b + 1) * Q4_K_BLOCK_ELEMS],
                    );
                }
            }
            GgmlType::Q6K => {
                let row_bytes = (self.dim / Q6_K_BLOCK_ELEMS) * Q6_K_BLOCK_BYTES;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                for b in 0..(self.dim / Q6_K_BLOCK_ELEMS) {
                    let block = &row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
                    dequantize_q6_k_block(
                        block,
                        &mut out[b * Q6_K_BLOCK_ELEMS..(b + 1) * Q6_K_BLOCK_ELEMS],
                    );
                }
            }
            _ => out.fill(0.0),
        }
    }

    fn matmul(&self, view: &TensorView, x: &[f32], out: &mut [f32]) {
        match view.kind {
            GgmlType::Q8_0 => {
                if let Ok(pool) = self.pool.lock() {
                    pool.matmul_q8(&view.range, x, out);
                }
            }
            GgmlType::Q4K => {
                let row_bytes = (x.len() / Q4_K_BLOCK_ELEMS) * Q4_K_BLOCK_BYTES;
                let data = &self.mmap[view.range.clone()];
                matmul_quant_q8_act(data, x, out, row_bytes, self.n_threads, dot_q4_k_q8_row);
            }
            GgmlType::Q6K => {
                let row_bytes = (x.len() / Q6_K_BLOCK_ELEMS) * Q6_K_BLOCK_BYTES;
                let data = &self.mmap[view.range.clone()];
                matmul_quant_q8_act(data, x, out, row_bytes, self.n_threads, dot_q6_k_q8_row);
            }
            _ => out.fill(0.0),
        }
    }
}

pub struct InferenceSession<'a> {
    model: &'a LlamaModel,
    pos: usize,
    kv_dim: usize,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k_cur: Vec<f32>,
    v_cur: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    att: Vec<f32>,
    logits: Vec<f32>,
}

impl InferenceSession<'_> {
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    pub const fn reset(&mut self) {
        self.pos = 0;
    }

    pub const fn truncate(&mut self, pos: usize) {
        if pos < self.pos {
            self.pos = pos;
        }
    }

    pub fn forward(&mut self, token_id: usize) -> EngineResult<&[f32]> {
        let m = self.model;
        if token_id >= m.vocab_size {
            return Err(EngineError::InvalidTokenId {
                token_id,
                vocab_size: m.vocab_size,
            });
        }
        if self.pos >= m.max_seq_len {
            return Err(EngineError::SequenceOverflow {
                pos: self.pos,
                max_seq_len: m.max_seq_len,
            });
        }

        let pos = self.pos;
        let kv_dim = self.kv_dim;
        let gqa_ratio = m.n_heads / m.n_kv_heads;
        let attn_scale = 1.0f32 / (m.head_dim as f32).sqrt();
        let rf = m.rope_freqs.as_deref();

        m.embed_token(token_id, &mut self.x);

        for (l, lw) in m.layers.iter().enumerate() {
            rmsnorm(&mut self.xb, &self.x, &lw.attn_norm, m.rms_eps);
            m.matmul(&lw.attn_q, &self.xb, &mut self.q);
            if let Some(bias) = &lw.attn_q_bias {
                for (dst, &b) in self.q.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }
            m.matmul(&lw.attn_k, &self.xb, &mut self.k_cur);
            if let Some(bias) = &lw.attn_k_bias {
                for (dst, &b) in self.k_cur.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }
            m.matmul(&lw.attn_v, &self.xb, &mut self.v_cur);
            if let Some(bias) = &lw.attn_v_bias {
                for (dst, &b) in self.v_cur.iter_mut().zip(bias.iter()) {
                    *dst += b;
                }
            }

            let rope_fn = if m.use_neox_rope {
                apply_rope_neox
            } else {
                apply_rope_with_freqs
            };
            for h in 0..m.n_heads {
                let start = h * m.head_dim;
                rope_fn(
                    &mut self.q[start..start + m.head_dim],
                    pos,
                    m.rope_freq_base,
                    rf,
                );
            }
            for h in 0..m.n_kv_heads {
                let start = h * m.head_dim;
                rope_fn(
                    &mut self.k_cur[start..start + m.head_dim],
                    pos,
                    m.rope_freq_base,
                    rf,
                );
            }

            let cur_off = (l * m.max_seq_len + pos) * kv_dim;
            self.k_cache[cur_off..cur_off + kv_dim].copy_from_slice(&self.k_cur);
            self.v_cache[cur_off..cur_off + kv_dim].copy_from_slice(&self.v_cur);

            self.xb.fill(0.0);
            let base_off = l * m.max_seq_len * kv_dim;
            for h in 0..m.n_heads {
                let q_head = &self.q[h * m.head_dim..(h + 1) * m.head_dim];
                let kvh = h / gqa_ratio;
                let scores = &mut self.att[..=pos];
                for (t, score) in scores.iter_mut().enumerate() {
                    let k_start = base_off + t * kv_dim + kvh * m.head_dim;
                    let k_head = &self.k_cache[k_start..k_start + m.head_dim];
                    let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(a, b)| a * b).sum();
                    *score = dot * attn_scale;
                }
                softmax_in_place(scores);

                let out_head = &mut self.xb[h * m.head_dim..(h + 1) * m.head_dim];
                for (t, &w) in scores.iter().enumerate() {
                    let v_start = base_off + t * kv_dim + kvh * m.head_dim;
                    let v_head = &self.v_cache[v_start..v_start + m.head_dim];
                    for (dst, &val) in out_head.iter_mut().zip(v_head.iter()) {
                        *dst = w.mul_add(val, *dst);
                    }
                }
            }

            m.matmul(&lw.attn_output, &self.xb, &mut self.xb2);
            for (dst, &delta) in self.x.iter_mut().zip(self.xb2.iter()) {
                *dst += delta;
            }

            rmsnorm(&mut self.xb, &self.x, &lw.ffn_norm, m.rms_eps);
            m.matmul(&lw.ffn_gate, &self.xb, &mut self.hb);
            m.matmul(&lw.ffn_up, &self.xb, &mut self.hb2);
            for (g, &u) in self.hb.iter_mut().zip(self.hb2.iter()) {
                *g = silu(*g) * u;
            }

            m.matmul(&lw.ffn_down, &self.hb, &mut self.xb);
            for (dst, &delta) in self.x.iter_mut().zip(self.xb.iter()) {
                *dst += delta;
            }
        }

        rmsnorm(&mut self.xb, &self.x, &m.output_norm, m.rms_eps);
        m.matmul(&m.output_head, &self.xb, &mut self.logits);
        self.pos += 1;
        Ok(&self.logits)
    }
}
