pub mod pool;

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use memmap2::Mmap;

use crate::error::{EngineError, EngineResult};
use crate::gguf::types::GgmlType;
use crate::gguf::{parse_gguf_with_vocab, GgufSummary, TensorInfo};
use crate::kernels::q8_0::{dequantize_q8_0_block, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use crate::math::{apply_rope_with_freqs, rmsnorm, silu, softmax_in_place};
use crate::runtime::pool::ThreadPool;
use crate::tokenizer::Tokenizer;

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q: Range<usize>,
    attn_k: Range<usize>,
    attn_v: Range<usize>,
    attn_output: Range<usize>,
    ffn_gate: Range<usize>,
    ffn_up: Range<usize>,
    ffn_down: Range<usize>,
}

pub struct LlamaModel {
    mmap: Arc<Mmap>,
    pool: Mutex<ThreadPool>,
    pub summary: GgufSummary,
    pub tokenizer: Tokenizer,
    token_embd: Range<usize>,
    output_head: Range<usize>,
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
}

fn resolve_range(
    map: &HashMap<String, TensorInfo>,
    data_offset: usize,
    file_len: usize,
    name: &str,
    expected_type: GgmlType,
) -> EngineResult<Range<usize>> {
    let info = map
        .get(name)
        .ok_or_else(|| EngineError::TensorNotFound(name.to_string()))?;
    if info.ggml_type != expected_type {
        return Err(EngineError::UnsupportedTensorType {
            name: name.to_string(),
            found: info.ggml_type.as_u32(),
            expected: expected_type.as_u32(),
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

    let nbytes = match expected_type {
        GgmlType::F32 => elems
            .checked_mul(4)
            .ok_or(EngineError::Overflow("F32 byte size"))?,
        GgmlType::Q8_0 => {
            if !elems.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                return Err(EngineError::ShapeMismatch {
                    name: name.to_string(),
                    detail: format!("element count {elems} not divisible by 32"),
                });
            }
            (elems / Q8_0_BLOCK_ELEMS)
                .checked_mul(Q8_0_BLOCK_BYTES)
                .ok_or(EngineError::Overflow("Q8_0 byte size"))?
        }
        other => {
            return Err(EngineError::UnsupportedTensorType {
                name: name.to_string(),
                found: other.as_u32(),
                expected: GgmlType::Q8_0.as_u32(),
            });
        }
    };

    let end = start
        .checked_add(nbytes)
        .ok_or(EngineError::Overflow("tensor end"))?;
    if end > file_len {
        return Err(EngineError::UnexpectedEof);
    }
    Ok(start..end)
}

fn read_f32_range(mmap: &Mmap, range: Range<usize>) -> Vec<f32> {
    let bytes = &mmap[range];
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    out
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
        let token_embd = resolve_range(
            &tensor_map,
            d_off,
            f_len,
            "token_embd.weight",
            GgmlType::Q8_0,
        )?;
        let output_head = if tensor_map.contains_key("output.weight") {
            resolve_range(&tensor_map, d_off, f_len, "output.weight", GgmlType::Q8_0)?
        } else {
            token_embd.clone()
        };
        let norm_range = resolve_range(
            &tensor_map,
            d_off,
            f_len,
            "output_norm.weight",
            GgmlType::F32,
        )?;
        let output_norm = read_f32_range(&mmap, norm_range);
        let rope_freqs = if tensor_map.contains_key("rope_freqs.weight") {
            let rf = resolve_range(
                &tensor_map,
                d_off,
                f_len,
                "rope_freqs.weight",
                GgmlType::F32,
            )?;
            Some(read_f32_range(&mmap, rf))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let an = resolve_range(
                &tensor_map,
                d_off,
                f_len,
                &format!("blk.{l}.attn_norm.weight"),
                GgmlType::F32,
            )?;
            let fnm = resolve_range(
                &tensor_map,
                d_off,
                f_len,
                &format!("blk.{l}.ffn_norm.weight"),
                GgmlType::F32,
            )?;
            layers.push(LayerWeights {
                attn_norm: read_f32_range(&mmap, an),
                ffn_norm: read_f32_range(&mmap, fnm),
                attn_q: resolve_range(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_q.weight"),
                    GgmlType::Q8_0,
                )?,
                attn_k: resolve_range(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_k.weight"),
                    GgmlType::Q8_0,
                )?,
                attn_v: resolve_range(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_v.weight"),
                    GgmlType::Q8_0,
                )?,
                attn_output: resolve_range(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_output.weight"),
                    GgmlType::Q8_0,
                )?,
                ffn_gate: resolve_range(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_gate.weight"),
                    GgmlType::Q8_0,
                )?,
                ffn_up: resolve_range(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_up.weight"),
                    GgmlType::Q8_0,
                )?,
                ffn_down: resolve_range(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_down.weight"),
                    GgmlType::Q8_0,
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

        Ok(Self {
            mmap,
            pool,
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
        let bytes = &self.mmap[self.token_embd.clone()];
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

    fn matmul_q8(&self, range: &Range<usize>, x: &[f32], out: &mut [f32]) {
        if let Ok(pool) = self.pool.lock() {
            pool.matmul_q8(range, x, out);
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
    pub const fn position(&self) -> usize {
        self.pos
    }

    pub const fn reset(&mut self) {
        self.pos = 0;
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
            m.matmul_q8(&lw.attn_q, &self.xb, &mut self.q);
            m.matmul_q8(&lw.attn_k, &self.xb, &mut self.k_cur);
            m.matmul_q8(&lw.attn_v, &self.xb, &mut self.v_cur);

            for h in 0..m.n_heads {
                let start = h * m.head_dim;
                apply_rope_with_freqs(
                    &mut self.q[start..start + m.head_dim],
                    pos,
                    m.rope_freq_base,
                    rf,
                );
            }
            for h in 0..m.n_kv_heads {
                let start = h * m.head_dim;
                apply_rope_with_freqs(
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

            m.matmul_q8(&lw.attn_output, &self.xb, &mut self.xb2);
            for (dst, &delta) in self.x.iter_mut().zip(self.xb2.iter()) {
                *dst += delta;
            }

            rmsnorm(&mut self.xb, &self.x, &lw.ffn_norm, m.rms_eps);
            m.matmul_q8(&lw.ffn_gate, &self.xb, &mut self.hb);
            m.matmul_q8(&lw.ffn_up, &self.xb, &mut self.hb2);
            for (g, &u) in self.hb.iter_mut().zip(self.hb2.iter()) {
                *g = silu(*g) * u;
            }

            m.matmul_q8(&lw.ffn_down, &self.hb, &mut self.xb);
            for (dst, &delta) in self.x.iter_mut().zip(self.xb.iter()) {
                *dst += delta;
            }
        }

        rmsnorm(&mut self.xb, &self.x, &m.output_norm, m.rms_eps);
        m.matmul_q8(&m.output_head, &self.xb, &mut self.logits);
        self.pos += 1;
        Ok(&self.logits)
    }
}

pub fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}
