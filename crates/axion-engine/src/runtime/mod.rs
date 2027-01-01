pub mod par;
pub mod pool;
pub mod sampling;

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::error::{EngineError, EngineResult};
use crate::gguf::types::GgmlType;
use crate::gguf::{parse_gguf_with_vocab, GgufSummary, TensorInfo};
use crate::kernels::bitnet::{
    dequantize_tq2_0_block, matmul_tq2_0_q8_rows, TQ2_0_BLOCK_BYTES, TQ2_0_BLOCK_ELEMS,
};
use crate::kernels::q4_k::{dequantize_q4_k_block, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS};
use crate::kernels::q6_k::{dequantize_q6_k_block, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS};
use crate::kernels::q8_0::{dequantize_q8_0_block, f16_to_f32, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use crate::kernels::q8_act::{matmul_q4_k_q8_batch_rows, matmul_q4_k_q8_rows, matmul_q6_k_q8_batch_rows, matmul_q6_k_q8_rows, BatchMatmulLayout, quantize_activations, Q8ActBlock};
use crate::math::{apply_rope_neox, apply_rope_with_freqs, rmsnorm, silu, softmax_in_place};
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
    ffn_gate: Option<TensorView>,
    ffn_up: Option<TensorView>,
    ffn_down: Option<TensorView>,
    moe: Option<MoeWeights>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    attn_sub_norm: Option<Vec<f32>>,
    ffn_sub_norm: Option<Vec<f32>>,
}

struct MoeWeights {
    n_experts: usize,
    top_k: usize,
    router: Vec<f32>,
    gate_exps: TensorView,
    up_exps: TensorView,
    down_exps: TensorView,
}

pub struct LlamaModel {
    mmap: Arc<Mmap>,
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
    is_bitnet: bool,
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
        GgmlType::Tq2_0 => {
            if !elems.is_multiple_of(TQ2_0_BLOCK_ELEMS) {
                return Err(EngineError::ShapeMismatch {
                    name: name.to_string(),
                    detail: format!("element count {elems} not divisible by {TQ2_0_BLOCK_ELEMS}"),
                });
            }
            (elems / TQ2_0_BLOCK_ELEMS)
                .checked_mul(TQ2_0_BLOCK_BYTES)
                .ok_or(EngineError::Overflow("TQ2_0 byte size"))
        }
        GgmlType::F16 => elems
            .checked_mul(2)
            .ok_or(EngineError::Overflow("F16 byte size")),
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
        GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K | GgmlType::Tq2_0 | GgmlType::F16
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

type MatmulQ8BatchRowsFn = fn(&[u8], &[Vec<Q8ActBlock>], &[&[f32]], &mut [f32], BatchMatmulLayout);
type MatmulQ8ActRowsFn = fn(&[u8], &[Q8ActBlock], &[f32], &mut [f32], usize, usize);

fn matmul_quant_q8_act(
    data: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    n_threads: usize,
    matmul_rows: MatmulQ8ActRowsFn,
) {
    let mut y = Vec::new();
    quantize_activations(x, &mut y);
    let rows = out.len();
    if rows < 64 || n_threads <= 1 {
        matmul_rows(data, &y, x, out, 0, row_bytes);
        return;
    }

    let y_ref = &y;
    let chunk = rows.div_ceil(n_threads);
    let out_addr = out.as_mut_ptr() as usize;
    let pool = par::global_par_pool();
    let workers = n_threads.min(rows.div_ceil(chunk));
    pool.parallel_for(workers, &|tid| {
        let r_start = tid * chunk;
        let r_end = (r_start + chunk).min(rows);
        if r_start >= r_end {
            return;
        }
        // SAFETY: each worker writes strictly disjoint indices [r_start..r_end) of `out`,
        // and `parallel_for` blocks until every worker completes.
        let slice = unsafe {
            std::slice::from_raw_parts_mut((out_addr as *mut f32).add(r_start), r_end - r_start)
        };
        matmul_rows(data, y_ref, x, slice, r_start, row_bytes);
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
                ffn_gate: if tensor_map.contains_key(&format!("blk.{l}.ffn_gate.weight")) {
                    Some(resolve_quant_tensor(
                        &tensor_map,
                        d_off,
                        f_len,
                        &format!("blk.{l}.ffn_gate.weight"),
                    )?)
                } else {
                    None
                },
                ffn_up: if tensor_map.contains_key(&format!("blk.{l}.ffn_up.weight")) {
                    Some(resolve_quant_tensor(
                        &tensor_map,
                        d_off,
                        f_len,
                        &format!("blk.{l}.ffn_up.weight"),
                    )?)
                } else {
                    None
                },
                ffn_down: if tensor_map.contains_key(&format!("blk.{l}.ffn_down.weight")) {
                    Some(resolve_quant_tensor(
                        &tensor_map,
                        d_off,
                        f_len,
                        &format!("blk.{l}.ffn_down.weight"),
                    )?)
                } else {
                    None
                },
                moe: if tensor_map.contains_key(&format!("blk.{l}.ffn_gate_exps.weight")) {
                    let inp_name = format!("blk.{l}.ffn_gate_inp.weight");
                    let inp_info = tensor_map
                        .get(&inp_name)
                        .ok_or_else(|| EngineError::TensorNotFound(inp_name.clone()))?;
                    let n_experts = usize::try_from(*inp_info.dims.get(1).ok_or_else(|| {
                        EngineError::ShapeMismatch {
                            name: inp_name.clone(),
                            detail: "missing expert dimension".into(),
                        }
                    })?)
                    .map_err(|_| EngineError::Overflow("n_experts"))?;
                    let top_k = 8usize.min(n_experts);
                    let router_range = resolve_f32_range(&tensor_map, d_off, f_len, &inp_name)?;
                    Some(MoeWeights {
                        n_experts,
                        top_k,
                        router: read_f32_range(&mmap, router_range),
                        gate_exps: resolve_quant_tensor(
                            &tensor_map,
                            d_off,
                            f_len,
                            &format!("blk.{l}.ffn_gate_exps.weight"),
                        )?,
                        up_exps: resolve_quant_tensor(
                            &tensor_map,
                            d_off,
                            f_len,
                            &format!("blk.{l}.ffn_up_exps.weight"),
                        )?,
                        down_exps: resolve_quant_tensor(
                            &tensor_map,
                            d_off,
                            f_len,
                            &format!("blk.{l}.ffn_down_exps.weight"),
                        )?,
                    })
                } else {
                    None
                },
                attn_q_norm: load_optional_f32(
                    &tensor_map,
                    &mmap,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_q_norm.weight"),
                )?,
                attn_k_norm: load_optional_f32(
                    &tensor_map,
                    &mmap,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_k_norm.weight"),
                )?,
                attn_sub_norm: tensor_map
                    .contains_key(&format!("blk.{l}.attn_sub_norm.weight"))
                    .then(|| {
                        resolve_f32_range(
                            &tensor_map,
                            d_off,
                            f_len,
                            &format!("blk.{l}.attn_sub_norm.weight"),
                        )
                        .ok()
                        .map(|r| read_f32_range(&mmap, r))
                    })
                    .flatten(),
                ffn_sub_norm: tensor_map
                    .contains_key(&format!("blk.{l}.ffn_sub_norm.weight"))
                    .then(|| {
                        resolve_f32_range(
                            &tensor_map,
                            d_off,
                            f_len,
                            &format!("blk.{l}.ffn_sub_norm.weight"),
                        )
                        .ok()
                        .map(|r| read_f32_range(&mmap, r))
                    })
                    .flatten(),
            });
        }

        let n_threads = par::default_threads();
        let tokenizer = Tokenizer::new(
            parsed.tokens,
            parsed.merges,
            summary.bos_token_id,
            summary.eos_token_id,
        );

        let arch_lc = summary.architecture.to_ascii_lowercase();
        let is_bitnet = arch_lc.contains("bitnet");
        let use_neox_rope = arch_lc.contains("qwen2") || is_bitnet || arch_lc.contains("olmoe");
        Ok(Self {
            mmap,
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
            is_bitnet,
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
            GgmlType::Tq2_0 => {
                let row_bytes = (self.dim / TQ2_0_BLOCK_ELEMS) * TQ2_0_BLOCK_BYTES;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                for b in 0..(self.dim / TQ2_0_BLOCK_ELEMS) {
                    let block = &row[b * TQ2_0_BLOCK_BYTES..(b + 1) * TQ2_0_BLOCK_BYTES];
                    let mut tmp = [0.0f32; TQ2_0_BLOCK_ELEMS];
                    dequantize_tq2_0_block(block, &mut tmp);
                    out[b * TQ2_0_BLOCK_ELEMS..(b + 1) * TQ2_0_BLOCK_ELEMS].copy_from_slice(&tmp);
                }
            }
            GgmlType::F16 => {
                let row_bytes = self.dim * 2;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                for (dst, pair) in out.iter_mut().zip(row.as_chunks::<2>().0.iter()) {
                    *dst = f16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
                }
            }
            _ => out.fill(0.0),
        }
    }

    fn matmul_batch(
        &self,
        view: &TensorView,
        xs: &[f32],
        batch: usize,
        in_dim: usize,
        out: &mut [f32],
        out_dim: usize,
    ) {
        if batch <= 1 || !matches!(view.kind, GgmlType::Q4K | GgmlType::Q6K) {
            for b in 0..batch {
                let x_slice = &xs[b * in_dim..(b + 1) * in_dim];
                let o_slice = &mut out[b * out_dim..(b + 1) * out_dim];
                self.matmul(view, x_slice, o_slice);
            }
            return;
        }
        let (block_elems, block_bytes, batch_fn) =
            match view.kind {
                GgmlType::Q4K => (Q4_K_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, matmul_q4_k_q8_batch_rows as MatmulQ8BatchRowsFn),
                _ => (Q6_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, matmul_q6_k_q8_batch_rows as MatmulQ8BatchRowsFn),
            };
        let row_bytes = (in_dim / block_elems) * block_bytes;
        let data = &self.mmap[view.range.clone()];
        let mut y_batch: Vec<Vec<Q8ActBlock>> = Vec::with_capacity(batch);
        let mut x_refs: Vec<&[f32]> = Vec::with_capacity(batch);
        for b in 0..batch {
            let x_slice = &xs[b * in_dim..(b + 1) * in_dim];
            let mut y = Vec::new();
            quantize_activations(x_slice, &mut y);
            y_batch.push(y);
            x_refs.push(x_slice);
        }
        if out_dim < 64 || self.n_threads <= 1 {
            batch_fn(
                data,
                &y_batch,
                &x_refs,
                out,
                BatchMatmulLayout {
                    start_row: 0,
                    row_count: out_dim,
                    total_rows: out_dim,
                    row_bytes,
                },
            );
            return;
        }
        let chunk = out_dim.div_ceil(self.n_threads);
        let workers = self.n_threads.min(out_dim.div_ceil(chunk));
        let out_addr = out.as_mut_ptr() as usize;
        let pool = par::global_par_pool();
        pool.parallel_for(workers, &|tid| {
            let r_start = tid * chunk;
            let r_end = (r_start + chunk).min(out_dim);
            if r_start >= r_end {
                return;
            }
            // SAFETY: each worker writes strictly disjoint row indices [r_start..r_end) within every
            // batch slot `b * out_dim + r`, and `parallel_for` blocks until every worker finishes.
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(out_addr as *mut f32, batch * out_dim)
            };
            batch_fn(
                data,
                &y_batch,
                &x_refs,
                out_slice,
                BatchMatmulLayout {
                    start_row: r_start,
                    row_count: r_end - r_start,
                    total_rows: out_dim,
                    row_bytes,
                },
            );
        });
    }

    fn matmul(&self, view: &TensorView, x: &[f32], out: &mut [f32]) {
        match view.kind {
            GgmlType::Q8_0 => {
                let row_bytes = (x.len() / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
                let data = &self.mmap[view.range.clone()];
                matmul_quant_q8_act(data, x, out, row_bytes, self.n_threads, crate::kernels::q8_0::matmul_q8_0_q8_rows);
            }
            GgmlType::Q4K => {
                let row_bytes = (x.len() / Q4_K_BLOCK_ELEMS) * Q4_K_BLOCK_BYTES;
                let data = &self.mmap[view.range.clone()];
                matmul_quant_q8_act(data, x, out, row_bytes, self.n_threads, matmul_q4_k_q8_rows);
            }
            GgmlType::Q6K => {
                let row_bytes = (x.len() / Q6_K_BLOCK_ELEMS) * Q6_K_BLOCK_BYTES;
                let data = &self.mmap[view.range.clone()];
                matmul_quant_q8_act(data, x, out, row_bytes, self.n_threads, matmul_q6_k_q8_rows);
            }
            GgmlType::Tq2_0 => {
                let row_bytes = (x.len() / TQ2_0_BLOCK_ELEMS) * TQ2_0_BLOCK_BYTES;
                let data = &self.mmap[view.range.clone()];
                matmul_quant_q8_act(data, x, out, row_bytes, self.n_threads, matmul_tq2_0_q8_rows);
            }
            GgmlType::F16 => {
                let row_bytes = x.len() * 2;
                let data = &self.mmap[view.range.clone()];
                let rows = out.len();
                if self.n_threads <= 1 || rows < 64 {
                    matmul_f16_rows(data, x, out, 0, row_bytes);
                } else {
                    let chunk = rows.div_ceil(self.n_threads);
                    let out_addr = out.as_mut_ptr() as usize;
                    let pool = par::global_par_pool();
                    let workers = self.n_threads.min(rows.div_ceil(chunk));
                    pool.parallel_for(workers, &|tid| {
                        let r_start = tid * chunk;
                        let r_end = (r_start + chunk).min(rows);
                        if r_start >= r_end {
                            return;
                        }
                        // SAFETY: disjoint [r_start..r_end) slices; `parallel_for` joins all workers.
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(r_start),
                                r_end - r_start,
                            )
                        };
                        matmul_f16_rows(data, x, slice, r_start, row_bytes);
                    });
                }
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

    /// Copies the active KV cache buffers into reusable destination `Vec`s.
    pub fn save_kv_prefix(&self, dst_k: &mut Vec<f32>, dst_v: &mut Vec<f32>) {
        dst_k.clone_from(&self.k_cache);
        dst_v.clone_from(&self.v_cache);
    }

    /// Swaps KV cache buffers in `O(1)` for safe cross-turn prefix reuse (zero `unsafe`).
    pub const fn swap_kv_cache(
        &mut self,
        pos: usize,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
    ) -> bool {
        if pos <= self.model.max_seq_len
            && k_cache.len() == self.k_cache.len()
            && v_cache.len() == self.v_cache.len()
        {
            std::mem::swap(&mut self.k_cache, k_cache);
            std::mem::swap(&mut self.v_cache, v_cache);
            self.pos = pos;
            true
        } else {
            false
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

            if let Some(ref q_norm) = lw.attn_q_norm {
                let norm_in = self.q.clone();
                rmsnorm(&mut self.q, &norm_in, q_norm, m.rms_eps);
            }
            if let Some(ref k_norm) = lw.attn_k_norm {
                let norm_in = self.k_cur.clone();
                rmsnorm(&mut self.k_cur, &norm_in, k_norm, m.rms_eps);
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

            if let Some(ref sub_norm) = lw.attn_sub_norm {
                rmsnorm(&mut self.xb2, &self.xb, sub_norm, m.rms_eps);
                self.xb.copy_from_slice(&self.xb2);
            }
            m.matmul(&lw.attn_output, &self.xb, &mut self.xb2);
            for (dst, &delta) in self.x.iter_mut().zip(self.xb2.iter()) {
                *dst += delta;
            }

            rmsnorm(&mut self.xb, &self.x, &lw.ffn_norm, m.rms_eps);
            if let Some(ref moe) = lw.moe {
                let mut router_logits = vec![0.0f32; moe.n_experts];
                for (e, dst) in router_logits.iter_mut().enumerate() {
                    let row = &moe.router[e * m.dim..(e + 1) * m.dim];
                    *dst = row.iter().zip(self.xb.iter()).map(|(a, b)| a * b).sum();
                }
                softmax_in_place(&mut router_logits);
                let mut order: Vec<usize> = (0..moe.n_experts).collect();
                order.sort_by(|&a, &b| router_logits[b].total_cmp(&router_logits[a]));
                order.truncate(moe.top_k);

                self.xb2.fill(0.0);
                let k = order.len();
                let gate_bytes = moe.gate_exps.range.len() / moe.n_experts;
                let up_bytes = moe.up_exps.range.len() / moe.n_experts;
                let down_bytes = moe.down_exps.range.len() / moe.n_experts;
                let gate_row_bytes = (m.dim / Q4_K_BLOCK_ELEMS) * Q4_K_BLOCK_BYTES;
                let down_row_bytes = (m.hidden_dim / Q6_K_BLOCK_ELEMS) * Q6_K_BLOCK_BYTES;

                if moe.gate_exps.kind == GgmlType::Q4K
                    && moe.up_exps.kind == GgmlType::Q4K
                    && moe.down_exps.kind == GgmlType::Q6K
                {
                    let mut y_xb = Vec::new();
                    quantize_activations(&self.xb, &mut y_xb);
                    let mut hidden_all = vec![0.0f32; k * m.hidden_dim];
                    let mut partial_out = vec![0.0f32; k * m.dim];
                    let g_data = &m.mmap[moe.gate_exps.range.clone()];
                    let u_data = &m.mmap[moe.up_exps.range.clone()];
                    let d_data = &m.mmap[moe.down_exps.range.clone()];
                    let hidden_addr = hidden_all.as_mut_ptr() as usize;
                    let partial_addr = partial_out.as_mut_ptr() as usize;
                    let pool = par::global_par_pool();
                    let workers = m.n_threads.min(k);
                    let order_ref = &order;
                    let y_xb_ref = &y_xb;
                    let xb_ref = &self.xb;
                    let dim = m.dim;
                    let hdim = m.hidden_dim;

                    pool.parallel_for(workers, &|tid| {
                        let mut h_up = vec![0.0f32; hdim];
                        let mut y_h = Vec::new();
                        let mut slot = tid;
                        while slot < k {
                            let exp_idx = order_ref[slot];
                            let g_slice = &g_data[exp_idx * gate_bytes..(exp_idx + 1) * gate_bytes];
                            let u_slice = &u_data[exp_idx * up_bytes..(exp_idx + 1) * up_bytes];
                            let d_slice = &d_data[exp_idx * down_bytes..(exp_idx + 1) * down_bytes];
                            // SAFETY: each `slot` is processed by exactly one worker, so output slices are disjoint.
                            let h_gate = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (hidden_addr as *mut f32).add(slot * hdim),
                                    hdim,
                                )
                            };
                            matmul_q4_k_q8_rows(g_slice, y_xb_ref, xb_ref, h_gate, 0, gate_row_bytes);
                            matmul_q4_k_q8_rows(u_slice, y_xb_ref, xb_ref, &mut h_up, 0, gate_row_bytes);
                            for (g, &u) in h_gate.iter_mut().zip(h_up.iter()) {
                                *g = silu(*g) * u;
                            }
                            y_h.clear();
                            quantize_activations(h_gate, &mut y_h);
                            // SAFETY: each `slot` writes strictly disjoint indices [slot*dim..(slot+1)*dim).
                            let p_out = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (partial_addr as *mut f32).add(slot * dim),
                                    dim,
                                )
                            };
                            matmul_q6_k_q8_rows(d_slice, &y_h, h_gate, p_out, 0, down_row_bytes);
                            slot += workers;
                        }
                    });

                    for (slot, &exp_idx) in order.iter().enumerate() {
                        let w = router_logits[exp_idx];
                        let p_out = &partial_out[slot * m.dim..(slot + 1) * m.dim];
                        for (dst, &val) in self.xb2.iter_mut().zip(p_out.iter()) {
                            *dst = w.mul_add(val, *dst);
                        }
                    }
                } else {
                    let mut expert_out = vec![0.0f32; m.dim];
                    for &exp_idx in &order {
                        let w = router_logits[exp_idx];
                        let g_start = moe.gate_exps.range.start + exp_idx * gate_bytes;
                        let u_start = moe.up_exps.range.start + exp_idx * up_bytes;
                        let d_start = moe.down_exps.range.start + exp_idx * down_bytes;
                        let g_view = TensorView {
                            range: g_start..g_start + gate_bytes,
                            kind: moe.gate_exps.kind,
                        };
                        let u_view = TensorView {
                            range: u_start..u_start + up_bytes,
                            kind: moe.up_exps.kind,
                        };
                        let d_view = TensorView {
                            range: d_start..d_start + down_bytes,
                            kind: moe.down_exps.kind,
                        };
                        m.matmul(&g_view, &self.xb, &mut self.hb);
                        m.matmul(&u_view, &self.xb, &mut self.hb2);
                        for (g, &u) in self.hb.iter_mut().zip(self.hb2.iter()) {
                            *g = silu(*g) * u;
                        }
                        m.matmul(&d_view, &self.hb, &mut expert_out);
                        for (dst, &val) in self.xb2.iter_mut().zip(expert_out.iter()) {
                            *dst = w.mul_add(val, *dst);
                        }
                    }
                }
                for (dst, &delta) in self.x.iter_mut().zip(self.xb2.iter()) {
                    *dst += delta;
                }
            } else if let (Some(ref ffn_gate), Some(ref ffn_up), Some(ref ffn_down)) =
                (&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down)
            {
                m.matmul(ffn_gate, &self.xb, &mut self.hb);
                m.matmul(ffn_up, &self.xb, &mut self.hb2);
                if m.is_bitnet {
                    for (g, &u) in self.hb.iter_mut().zip(self.hb2.iter()) {
                        let r = g.max(0.0);
                        *g = (r * r) * u;
                    }
                } else {
                    for (g, &u) in self.hb.iter_mut().zip(self.hb2.iter()) {
                        *g = silu(*g) * u;
                    }
                }
                if let Some(ref sub_norm) = lw.ffn_sub_norm {
                    let norm_in = self.hb.clone();
                    rmsnorm(&mut self.hb, &norm_in, sub_norm, m.rms_eps);
                }

                m.matmul(ffn_down, &self.hb, &mut self.xb);
                for (dst, &delta) in self.x.iter_mut().zip(self.xb.iter()) {
                    *dst += delta;
                }
            }
        }

        rmsnorm(&mut self.xb, &self.x, &m.output_norm, m.rms_eps);
        m.matmul(&m.output_head, &self.xb, &mut self.logits);
        self.pos += 1;
        Ok(&self.logits)
    }

    /// Batched prompt prefill keeping quantized weight rows hot in L1 cache across `token_ids`.
    ///
    /// Skips the final `output_head` matmul when `compute_logits` is `false`.
    pub fn forward_batch(
        &mut self,
        token_ids: &[usize],
        compute_logits: bool,
    ) -> EngineResult<&[f32]> {
        let m = self.model;
        let batch = token_ids.len();
        if batch == 0 {
            return Ok(&self.logits);
        }
        let has_moe = m.layers.iter().any(|l| l.moe.is_some());
        if batch == 1 || has_moe {
            for &id in token_ids {
                let _ = self.forward(id)?;
            }
            return Ok(&self.logits);
        }
        for &id in token_ids {
            if id >= m.vocab_size {
                return Err(EngineError::InvalidTokenId {
                    token_id: id,
                    vocab_size: m.vocab_size,
                });
            }
        }
        if self.pos + batch > m.max_seq_len {
            return Err(EngineError::SequenceOverflow {
                pos: self.pos + batch,
                max_seq_len: m.max_seq_len,
            });
        }

        let start_pos = self.pos;
        let dim = m.dim;
        let kv_dim = self.kv_dim;
        let hidden = m.hidden_dim;
        let q_dim = m.n_heads * m.head_dim;
        let gqa_ratio = m.n_heads / m.n_kv_heads;
        let attn_scale = 1.0f32 / (m.head_dim as f32).sqrt();
        let rf = m.rope_freqs.as_deref();
        let rope_fn = if m.use_neox_rope {
            apply_rope_neox
        } else {
            apply_rope_with_freqs
        };

        let mut x_buf = vec![0.0f32; batch * dim];
        let mut xb_buf = vec![0.0f32; batch * dim];
        let mut xb2_buf = vec![0.0f32; batch * dim];
        let mut q_buf = vec![0.0f32; batch * q_dim];
        let mut k_buf = vec![0.0f32; batch * kv_dim];
        let mut v_buf = vec![0.0f32; batch * kv_dim];
        let mut hb_buf = vec![0.0f32; batch * hidden];
        let mut hb2_buf = vec![0.0f32; batch * hidden];

        for (b, &id) in token_ids.iter().enumerate() {
            m.embed_token(id, &mut x_buf[b * dim..(b + 1) * dim]);
        }

        for (l, lw) in m.layers.iter().enumerate() {
            for b in 0..batch {
                rmsnorm(
                    &mut xb_buf[b * dim..(b + 1) * dim],
                    &x_buf[b * dim..(b + 1) * dim],
                    &lw.attn_norm,
                    m.rms_eps,
                );
            }
            m.matmul_batch(&lw.attn_q, &xb_buf, batch, dim, &mut q_buf, q_dim);
            m.matmul_batch(&lw.attn_k, &xb_buf, batch, dim, &mut k_buf, kv_dim);
            m.matmul_batch(&lw.attn_v, &xb_buf, batch, dim, &mut v_buf, kv_dim);

            let base_off = l * m.max_seq_len * kv_dim;
            for b in 0..batch {
                let pos = start_pos + b;
                let q_tok = &mut q_buf[b * q_dim..(b + 1) * q_dim];
                let k_tok = &mut k_buf[b * kv_dim..(b + 1) * kv_dim];
                let v_tok = &mut v_buf[b * kv_dim..(b + 1) * kv_dim];
                if let Some(bias) = &lw.attn_q_bias {
                    for (d, &bv) in q_tok.iter_mut().zip(bias.iter()) {
                        *d += bv;
                    }
                }
                if let Some(bias) = &lw.attn_k_bias {
                    for (d, &bv) in k_tok.iter_mut().zip(bias.iter()) {
                        *d += bv;
                    }
                }
                if let Some(bias) = &lw.attn_v_bias {
                    for (d, &bv) in v_tok.iter_mut().zip(bias.iter()) {
                        *d += bv;
                    }
                }
                if let Some(ref q_norm) = lw.attn_q_norm {
                    let norm_in = q_tok.to_vec();
                    rmsnorm(q_tok, &norm_in, q_norm, m.rms_eps);
                }
                if let Some(ref k_norm) = lw.attn_k_norm {
                    let norm_in = k_tok.to_vec();
                    rmsnorm(k_tok, &norm_in, k_norm, m.rms_eps);
                }
                for h in 0..m.n_heads {
                    let st = h * m.head_dim;
                    rope_fn(&mut q_tok[st..st + m.head_dim], pos, m.rope_freq_base, rf);
                }
                for h in 0..m.n_kv_heads {
                    let st = h * m.head_dim;
                    rope_fn(&mut k_tok[st..st + m.head_dim], pos, m.rope_freq_base, rf);
                }
                let cur_off = base_off + pos * kv_dim;
                self.k_cache[cur_off..cur_off + kv_dim].copy_from_slice(k_tok);
                self.v_cache[cur_off..cur_off + kv_dim].copy_from_slice(v_tok);
            }

            xb_buf.fill(0.0);
            for b in 0..batch {
                let pos = start_pos + b;
                let q_tok = &q_buf[b * q_dim..(b + 1) * q_dim];
                let out_tok = &mut xb_buf[b * dim..(b + 1) * dim];
                for h in 0..m.n_heads {
                    let q_head = &q_tok[h * m.head_dim..(h + 1) * m.head_dim];
                    let kvh = h / gqa_ratio;
                    let scores = &mut self.att[..=pos];
                    for (t, score) in scores.iter_mut().enumerate() {
                        let k_start = base_off + t * kv_dim + kvh * m.head_dim;
                        let k_head = &self.k_cache[k_start..k_start + m.head_dim];
                        let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(a, b)| a * b).sum();
                        *score = dot * attn_scale;
                    }
                    softmax_in_place(scores);
                    let out_head = &mut out_tok[h * m.head_dim..(h + 1) * m.head_dim];
                    for (t, &w) in scores.iter().enumerate() {
                        let v_start = base_off + t * kv_dim + kvh * m.head_dim;
                        let v_head = &self.v_cache[v_start..v_start + m.head_dim];
                        for (dst, &val) in out_head.iter_mut().zip(v_head.iter()) {
                            *dst = w.mul_add(val, *dst);
                        }
                    }
                }
                if let Some(ref sub_norm) = lw.attn_sub_norm {
                    let norm_in = out_tok.to_vec();
                    rmsnorm(out_tok, &norm_in, sub_norm, m.rms_eps);
                }
            }

            m.matmul_batch(&lw.attn_output, &xb_buf, batch, dim, &mut xb2_buf, dim);
            for (dst, &delta) in x_buf.iter_mut().zip(xb2_buf.iter()) {
                *dst += delta;
            }

            for b in 0..batch {
                rmsnorm(
                    &mut xb_buf[b * dim..(b + 1) * dim],
                    &x_buf[b * dim..(b + 1) * dim],
                    &lw.ffn_norm,
                    m.rms_eps,
                );
            }
            if let (Some(ffn_gate), Some(ffn_up), Some(ffn_down)) =
                (&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down)
            {
                m.matmul_batch(ffn_gate, &xb_buf, batch, dim, &mut hb_buf, hidden);
                m.matmul_batch(ffn_up, &xb_buf, batch, dim, &mut hb2_buf, hidden);
                if m.is_bitnet {
                    for (g, &u) in hb_buf.iter_mut().zip(hb2_buf.iter()) {
                        let rr = g.max(0.0);
                        *g = (rr * rr) * u;
                    }
                } else {
                    for (g, &u) in hb_buf.iter_mut().zip(hb2_buf.iter()) {
                        *g = silu(*g) * u;
                    }
                }
                if let Some(ref sub_norm) = lw.ffn_sub_norm {
                    for b in 0..batch {
                        let hs = &mut hb_buf[b * hidden..(b + 1) * hidden];
                        let norm_in = hs.to_vec();
                        rmsnorm(hs, &norm_in, sub_norm, m.rms_eps);
                    }
                }
                m.matmul_batch(ffn_down, &hb_buf, batch, hidden, &mut xb_buf, dim);
                for (dst, &delta) in x_buf.iter_mut().zip(xb_buf.iter()) {
                    *dst += delta;
                }
            }
        }

        if compute_logits {
            let last_x = &x_buf[(batch - 1) * dim..batch * dim];
            rmsnorm(&mut self.xb, last_x, &m.output_norm, m.rms_eps);
            m.matmul(&m.output_head, &self.xb, &mut self.logits);
        }
        self.pos = start_pos + batch;
        Ok(&self.logits)
    }
}

fn dot_f16_row_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (pair, &xv) in row_bytes.as_chunks::<2>().0.iter().zip(x.iter()) {
        let w = f16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
        sum = w.mul_add(xv, sum);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c", enable = "fma")]
unsafe fn dot_f16_row_avx2_f16c(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtph_ps, _mm256_extractf128_ps,
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm_add_ps, _mm_cvtss_f32,
        _mm_loadu_si128, _mm_movehl_ps, _mm_shuffle_ps,
    };
    let n = x.len().min(row_bytes.len() / 2);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let x_ptr = x.as_ptr();
    let w_ptr = row_bytes.as_ptr();
    while i + 16 <= n {
        // SAFETY: i + 16 <= n <= x.len() and (i + 16) * 2 <= row_bytes.len().
        let (h0, h1, x0, x1) = unsafe {
            (
                _mm_loadu_si128(w_ptr.add(i * 2).cast()),
                _mm_loadu_si128(w_ptr.add((i + 8) * 2).cast()),
                _mm256_loadu_ps(x_ptr.add(i)),
                _mm256_loadu_ps(x_ptr.add(i + 8)),
            )
        };
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), x0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(h1), x1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        let (h0, x0) = unsafe {
            (
                _mm_loadu_si128(w_ptr.add(i * 2).cast()),
                _mm256_loadu_ps(x_ptr.add(i)),
            )
        };
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), x0, acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ps(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    let mut sum = _mm_cvtss_f32(s1);
    while i < n {
        let bits = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
        sum = f16_to_f32(bits).mul_add(x[i], sum);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c", enable = "fma")]
unsafe fn matmul_f16_rows_avx2_f16c(
    data: &[u8],
    x: &[f32],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        // SAFETY: Caller verified AVX2+F16C+FMA support.
        *dst = unsafe { dot_f16_row_avx2_f16c(row, x) };
    }
}

fn matmul_f16_rows(data: &[u8], x: &[f32], out: &mut [f32], start_row: usize, row_bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("f16c")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: runtime feature check verified AVX2, F16C, and FMA support.
        unsafe {
            matmul_f16_rows_avx2_f16c(data, x, out, start_row, row_bytes);
        }
        return;
    }
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        *dst = dot_f16_row_scalar(row, x);
    }
}

#[allow(dead_code)]
fn matmul_parallel_rows(
    data: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    n_threads: usize,
    dot_fn: fn(&[u8], &[f32]) -> f32,
) {
    let rows = out.len();
    if n_threads <= 1 || rows < 64 {
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            *dst = dot_fn(row, x);
        }
        return;
    }
    let chunk = rows.div_ceil(n_threads);
    let out_addr = out.as_mut_ptr() as usize;
    let pool = par::global_par_pool();
    let workers = n_threads.min(rows.div_ceil(chunk));
    pool.parallel_for(workers, &|tid| {
        let r_start = tid * chunk;
        let r_end = (r_start + chunk).min(rows);
        if r_start >= r_end {
            return;
        }
        // SAFETY: each worker writes strictly disjoint indices [r_start..r_end) of `out`,
        // and `parallel_for` blocks until every worker completes.
        let slice = unsafe {
            std::slice::from_raw_parts_mut((out_addr as *mut f32).add(r_start), r_end - r_start)
        };
        for (offset, dst) in slice.iter_mut().enumerate() {
            let r = r_start + offset;
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            *dst = dot_fn(row, x);
        }
    });
}
