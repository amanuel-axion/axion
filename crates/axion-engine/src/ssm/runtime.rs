//! End-to-end GGUF runtime for Mamba-2 state-space models (`O(1)` memory per token).

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

use memmap2::Mmap;

use crate::error::{EngineError, EngineResult};
use crate::gguf::types::GgmlType;
use crate::gguf::{parse_gguf_with_vocab, GgufSummary, TensorInfo};
use crate::kernels::q8_0::{dequantize_q8_0_block, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use crate::math::{rmsnorm, silu};
use crate::ssm::mamba2::{Mamba2Config, Mamba2State};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
struct Q8Tensor {
    range: Range<usize>,
    out_dim: usize,
    row_bytes: usize,
}

#[derive(Debug)]
struct Mamba2LayerWeights {
    attn_norm: Vec<f32>,
    ssm_in: Q8Tensor,
    ssm_conv1d_w: Vec<f32>,
    ssm_conv1d_b: Vec<f32>,
    ssm_dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_d: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: Q8Tensor,
}

/// Loaded Mamba-2 model backed by a zero-copy memory-mapped GGUF file.
pub struct Mamba2Model {
    pub summary: GgufSummary,
    pub tokenizer: Tokenizer,
    pub d_model: usize,
    pub d_inner: usize,
    pub conv_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub state_size: usize,
    pub n_groups: usize,
    pub d_conv: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    mmap: Mmap,
    token_embd: Q8Tensor,
    output_weight: Q8Tensor,
    output_norm: Vec<f32>,
    layers: Vec<Mamba2LayerWeights>,
    n_threads: usize,
}

/// Constant-size (`O(1)` memory) inference state across all Mamba-2 layers.
#[derive(Debug)]
pub struct Mamba2Session {
    states: Vec<Mamba2State>,
    conv_bufs: Vec<Vec<f32>>,
    x: Vec<f32>,
    xb: Vec<f32>,
    proj: Vec<f32>,
    xbc: Vec<f32>,
    y: Vec<f32>,
    y_norm: Vec<f32>,
    out_buf: Vec<f32>,
    logits: Vec<f32>,
}

impl Mamba2Session {
    /// Reset all recurrent SSM states and convolution ring buffers to zero.
    pub fn reset(&mut self) {
        for s in &mut self.states {
            s.reset();
        }
        for cb in &mut self.conv_bufs {
            cb.fill(0.0);
        }
    }

    /// Total bytes held by the recurrent SSM + `Conv1D` state across all layers.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        let ssm_b: usize = self.states.iter().map(Mamba2State::state_bytes).sum();
        let conv_b: usize = self.conv_bufs.iter().map(|b| b.len() * std::mem::size_of::<f32>()).sum();
        ssm_b + conv_b
    }


    /// Save the full `O(1)` recurrent SSM and `Conv1D` state to disk (`AXM2` format).
    pub fn save_snapshot(&self, path: &Path) -> EngineResult<()> {
        use std::io::Write;
        let Some(first) = self.states.first() else {
            return Err(EngineError::ShapeMismatch {
                name: "mamba2_snapshot".into(),
                detail: "no layers in session".into(),
            });
        };
        let n_layers = self.states.len() as u32;
        let conv_len = self.conv_bufs.first().map_or(0, Vec::len) as u32;
        let mut out = Vec::with_capacity(self.state_bytes() + 32);
        out.extend_from_slice(b"AXM2");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&n_layers.to_le_bytes());
        out.extend_from_slice(&(first.cfg.n_heads as u32).to_le_bytes());
        out.extend_from_slice(&(first.cfg.head_dim as u32).to_le_bytes());
        out.extend_from_slice(&(first.cfg.state_size as u32).to_le_bytes());
        out.extend_from_slice(&(first.cfg.d_conv as u32).to_le_bytes());
        out.extend_from_slice(&conv_len.to_le_bytes());
        for st in &self.states {
            for &v in &st.h {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for cb in &self.conv_bufs {
            for &v in cb {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut file = File::create(path)?;
        file.write_all(&out)?;
        Ok(())
    }

    /// Restore a previously saved `AXM2` state snapshot into this session.
    pub fn load_snapshot(&mut self, path: &Path) -> EngineResult<()> {
        use std::io::Read;
        let Some(first) = self.states.first() else {
            return Err(EngineError::ShapeMismatch {
                name: "mamba2_snapshot".into(),
                detail: "no layers in session".into(),
            });
        };
        let mut raw = Vec::new();
        File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 32 || &raw[..4] != b"AXM2" {
            return Err(EngineError::ShapeMismatch {
                name: "mamba2_snapshot".into(),
                detail: "invalid snapshot header".into(),
            });
        }
        let rd = |off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        let n_layers = self.states.len() as u32;
        let conv_len = self.conv_bufs.first().map_or(0, Vec::len) as u32;
        if rd(4) != 1
            || rd(8) != n_layers
            || rd(12) != first.cfg.n_heads as u32
            || rd(16) != first.cfg.head_dim as u32
            || rd(20) != first.cfg.state_size as u32
            || rd(24) != first.cfg.d_conv as u32
            || rd(28) != conv_len
        {
            return Err(EngineError::ShapeMismatch {
                name: "mamba2_snapshot".into(),
                detail: "snapshot config mismatch".into(),
            });
        }
        let mut cursor = 32usize;
        for st in &mut self.states {
            for slot in &mut st.h {
                let end = cursor.checked_add(4).ok_or(EngineError::Overflow("snapshot"))?;
                if end > raw.len() {
                    return Err(EngineError::ShapeMismatch {
                        name: "mamba2_snapshot".into(),
                        detail: "truncated SSM state".into(),
                    });
                }
                *slot = f32::from_le_bytes([
                    raw[cursor],
                    raw[cursor + 1],
                    raw[cursor + 2],
                    raw[cursor + 3],
                ]);
                cursor = end;
            }
        }
        for cb in &mut self.conv_bufs {
            for slot in cb.iter_mut() {
                let end = cursor.checked_add(4).ok_or(EngineError::Overflow("snapshot"))?;
                if end > raw.len() {
                    return Err(EngineError::ShapeMismatch {
                        name: "mamba2_snapshot".into(),
                        detail: "truncated conv buffer".into(),
                    });
                }
                *slot = f32::from_le_bytes([
                    raw[cursor],
                    raw[cursor + 1],
                    raw[cursor + 2],
                    raw[cursor + 3],
                ]);
                cursor = end;
            }
        }
        Ok(())
    }

    /// Borrow the latest vocabulary logits slice.
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn ssm_update_row_avx2(
    hs: &mut [f32],
    bg: &[f32],
    cg: &[f32],
    da: f32,
    dt_x: f32,
) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        _mm_add_ps, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps,
    };
    let n = hs.len().min(bg.len()).min(cg.len());
    let v_da = _mm256_set1_ps(da);
    let v_dtx = _mm256_set1_ps(dt_x);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let hp = hs.as_mut_ptr();
    let bp = bg.as_ptr();
    let cp = cg.as_ptr();
    while i + 16 <= n {
        // SAFETY: i + 16 <= n <= min(hs.len(), bg.len(), cg.len()).
        unsafe {
            let h0 = _mm256_loadu_ps(hp.add(i));
            let b0 = _mm256_loadu_ps(bp.add(i));
            let c0 = _mm256_loadu_ps(cp.add(i));
            let s0 = _mm256_fmadd_ps(h0, v_da, _mm256_mul_ps(v_dtx, b0));
            _mm256_storeu_ps(hp.add(i), s0);
            acc0 = _mm256_fmadd_ps(s0, c0, acc0);

            let h1 = _mm256_loadu_ps(hp.add(i + 8));
            let b1 = _mm256_loadu_ps(bp.add(i + 8));
            let c1 = _mm256_loadu_ps(cp.add(i + 8));
            let s1 = _mm256_fmadd_ps(h1, v_da, _mm256_mul_ps(v_dtx, b1));
            _mm256_storeu_ps(hp.add(i + 8), s1);
            acc1 = _mm256_fmadd_ps(s1, c1, acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: i + 8 <= n <= min(hs.len(), bg.len(), cg.len()).
        unsafe {
            let h0 = _mm256_loadu_ps(hp.add(i));
            let b0 = _mm256_loadu_ps(bp.add(i));
            let c0 = _mm256_loadu_ps(cp.add(i));
            let s0 = _mm256_fmadd_ps(h0, v_da, _mm256_mul_ps(v_dtx, b0));
            _mm256_storeu_ps(hp.add(i), s0);
            acc0 = _mm256_fmadd_ps(s0, c0, acc0);
        }
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(acc);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ps(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    let mut yv = _mm_cvtss_f32(s1);
    while i < n {
        let s = hs[i].mul_add(da, dt_x * bg[i]);
        hs[i] = s;
        yv = s.mul_add(cg[i], yv);
        i += 1;
    }
    yv
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

fn byte_range(
    info: &TensorInfo,
    data_offset: u64,
    file_len: u64,
    expected_bytes: usize,
) -> EngineResult<Range<usize>> {
    let start_u64 = data_offset
        .checked_add(info.offset)
        .ok_or(EngineError::Overflow("tensor offset"))?;
    let end_u64 = start_u64
        .checked_add(expected_bytes as u64)
        .ok_or(EngineError::Overflow("tensor end offset"))?;
    if end_u64 > file_len {
        return Err(EngineError::ShapeMismatch { name: info.name.clone(), detail: "tensor bytes exceed file length".into() });
    }
    let start = usize::try_from(start_u64).map_err(|_| EngineError::Overflow("tensor start"))?;
    let end = usize::try_from(end_u64).map_err(|_| EngineError::Overflow("tensor end"))?;
    Ok(start..end)
}

fn resolve_q8(
    map: &HashMap<&str, &TensorInfo>,
    data_offset: u64,
    file_len: u64,
    name: &str,
) -> EngineResult<Q8Tensor> {
    let info = map
        .get(name)
        .ok_or_else(|| EngineError::TensorNotFound(name.to_string()))?;
    if info.ggml_type != GgmlType::Q8_0 {
        return Err(EngineError::UnsupportedTensorType {
            name: name.to_string(),
            found: info.ggml_type.as_u32(),
            expected: GgmlType::Q8_0.as_u32(),
        });
    }
    let in_dim = usize::try_from(*info.dims.first().ok_or_else(|| EngineError::ShapeMismatch {
        name: name.to_string(),
        detail: "missing inner dimension".into(),
    })?)
    .map_err(|_| EngineError::Overflow("in_dim"))?;
    let out_dim = usize::try_from(info.dims.get(1).copied().unwrap_or(1))
        .map_err(|_| EngineError::Overflow("out_dim"))?;
    if !in_dim.is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(EngineError::ShapeMismatch {
            name: name.to_string(),
            detail: format!("in_dim {in_dim} not divisible by {Q8_0_BLOCK_ELEMS}"),
        });
    }
    let row_bytes = (in_dim / Q8_0_BLOCK_ELEMS)
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or(EngineError::Overflow("row_bytes"))?;
    let total_bytes = row_bytes
        .checked_mul(out_dim)
        .ok_or(EngineError::Overflow("total_bytes"))?;
    let range = byte_range(info, data_offset, file_len, total_bytes)?;
    Ok(Q8Tensor {
        range,
        out_dim,
        row_bytes,
    })
}

fn load_f32(
    mmap: &Mmap,
    map: &HashMap<&str, &TensorInfo>,
    data_offset: u64,
    file_len: u64,
    name: &str,
) -> EngineResult<Vec<f32>> {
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
    let mut elems = 1usize;
    for &d in &info.dims {
        let du = usize::try_from(d).map_err(|_| EngineError::Overflow("f32 dim"))?;
        elems = elems
            .checked_mul(du)
            .ok_or(EngineError::Overflow("f32 elem count"))?;
    }
    let n_bytes = elems
        .checked_mul(4)
        .ok_or(EngineError::Overflow("f32 bytes"))?;
    let range = byte_range(info, data_offset, file_len, n_bytes)?;
    let raw = &mmap[range];
    let mut out = Vec::with_capacity(elems);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn matmul_q8_parallel(data: &[u8], x: &[f32], out: &mut [f32], row_bytes: usize, n_threads: usize) {
    thread_local! {
        static Q8_ACT_SCRATCH: std::cell::RefCell<Vec<crate::kernels::q8_act::Q8ActBlock>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    Q8_ACT_SCRATCH.with(|cell| {
        let mut y = cell.borrow_mut();
        crate::kernels::q8_act::quantize_activations(x, &mut y);
        let rows = out.len();
        if n_threads <= 1 || rows.saturating_mul(x.len()) < 262_144 {
            crate::kernels::q8_0::matmul_q8_0_q8_rows(data, &y, x, out, 0, row_bytes);
            return;
        }
        let chunk = rows.div_ceil(n_threads);
        let out_addr = out.as_mut_ptr() as usize;
        let y_ref: &[crate::kernels::q8_act::Q8ActBlock] = &y;
        let pool = crate::runtime::par::global_par_pool();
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
            crate::kernels::q8_0::matmul_q8_0_q8_rows(data, y_ref, x, slice, r_start, row_bytes);
        });
    });
}

impl Mamba2Model {
    /// Load a Mamba-2 GGUF model (`Q8_0` weights + `F32` norms/SSM params).
    pub fn load(path: &Path) -> EngineResult<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        // SAFETY: read-only mapping of an immutable local model file.
        let mmap = unsafe { Mmap::map(&file)? };
        let parsed = parse_gguf_with_vocab(&mmap, file_len)?;
        let summary = parsed.summary;
        let d_off = summary.data_offset as u64;
        let tensor_map: HashMap<&str, &TensorInfo> = summary
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();

        let token_embd = resolve_q8(&tensor_map, d_off, file_len, "token_embd.weight")?;
        let output_weight = if tensor_map.contains_key("output.weight") {
            resolve_q8(&tensor_map, d_off, file_len, "output.weight")?
        } else {
            token_embd.clone()
        };
        let output_norm = load_f32(&mmap, &tensor_map, d_off, file_len, "output_norm.weight")?;

        let d_model = output_norm.len();
        let vocab_size = output_weight.out_dim;
        let n_layers = usize::try_from(summary.block_count.unwrap_or(0)).map_err(|_| EngineError::Overflow("n_layers"))?;
        let rms_eps = summary.rms_eps.unwrap_or(1e-5);

        let dt0 = tensor_map
            .get("blk.0.ssm_dt.bias")
            .ok_or_else(|| EngineError::TensorNotFound("blk.0.ssm_dt.bias".into()))?;
        let norm0 = tensor_map
            .get("blk.0.ssm_norm.weight")
            .ok_or_else(|| EngineError::TensorNotFound("blk.0.ssm_norm.weight".into()))?;
        let conv0 = tensor_map
            .get("blk.0.ssm_conv1d.weight")
            .ok_or_else(|| EngineError::TensorNotFound("blk.0.ssm_conv1d.weight".into()))?;

        let n_heads = usize::try_from(*dt0.dims.first().ok_or_else(|| EngineError::ShapeMismatch {
            name: "blk.0.ssm_dt.bias".into(),
            detail: "missing dim".into(),
        })?)
        .map_err(|_| EngineError::Overflow("n_heads"))?;
        let d_inner =
            usize::try_from(*norm0.dims.first().ok_or_else(|| EngineError::ShapeMismatch {
                name: "blk.0.ssm_norm.weight".into(),
                detail: "missing dim".into(),
            })?)
            .map_err(|_| EngineError::Overflow("d_inner"))?;
        let d_conv =
            usize::try_from(*conv0.dims.first().ok_or_else(|| EngineError::ShapeMismatch {
                name: "blk.0.ssm_conv1d.weight".into(),
                detail: "missing d_conv".into(),
            })?)
            .map_err(|_| EngineError::Overflow("d_conv"))?;
        let conv_dim =
            usize::try_from(conv0.dims.get(1).copied().unwrap_or(0)).map_err(|_| {
                EngineError::Overflow("conv_dim")
            })?;

        if n_heads == 0 || !d_inner.is_multiple_of(n_heads) || conv_dim <= d_inner {
            return Err(EngineError::ShapeMismatch {
                name: "mamba2".into(),
                detail: format!(
                    "invalid dims d_inner={d_inner} n_heads={n_heads} conv_dim={conv_dim}"
                ),
            });
        }
        let head_dim = d_inner / n_heads;
        let state_total = (conv_dim - d_inner) / 2;
        let n_groups = 1usize;
        let state_size = state_total / n_groups;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(Mamba2LayerWeights {
                attn_norm: load_f32(
                    &mmap,
                    &tensor_map,
                    d_off,
                    file_len,
                    &format!("blk.{l}.attn_norm.weight"),
                )?,
                ssm_in: resolve_q8(
                    &tensor_map,
                    d_off,
                    file_len,
                    &format!("blk.{l}.ssm_in.weight"),
                )?,
                ssm_conv1d_w: load_f32(
                    &mmap,
                    &tensor_map,
                    d_off,
                    file_len,
                    &format!("blk.{l}.ssm_conv1d.weight"),
                )?,
                ssm_conv1d_b: load_f32(
                    &mmap,
                    &tensor_map,
                    d_off,
                    file_len,
                    &format!("blk.{l}.ssm_conv1d.bias"),
                )?,
                ssm_dt_bias: load_f32(
                    &mmap,
                    &tensor_map,
                    d_off,
                    file_len,
                    &format!("blk.{l}.ssm_dt.bias"),
                )?,
                ssm_a: load_f32(&mmap, &tensor_map, d_off, file_len, &format!("blk.{l}.ssm_a"))?,
                ssm_d: load_f32(&mmap, &tensor_map, d_off, file_len, &format!("blk.{l}.ssm_d"))?,
                ssm_norm: load_f32(
                    &mmap,
                    &tensor_map,
                    d_off,
                    file_len,
                    &format!("blk.{l}.ssm_norm.weight"),
                )?,
                ssm_out: resolve_q8(
                    &tensor_map,
                    d_off,
                    file_len,
                    &format!("blk.{l}.ssm_out.weight"),
                )?,
            });
        }

        let tokenizer = Tokenizer::new(
            parsed.tokens,
            parsed.merges,
            summary.bos_token_id,
            summary.eos_token_id,
        );
        let n_threads = crate::runtime::par::default_threads();

        Ok(Self {
            summary,
            tokenizer,
            d_model,
            d_inner,
            conv_dim,
            n_layers,
            n_heads,
            head_dim,
            state_size,
            n_groups,
            d_conv,
            vocab_size,
            rms_eps,
            mmap,
            token_embd,
            output_weight,
            output_norm,
            layers,
            n_threads,
        })
    }

    /// Create a fresh constant-memory session for Mamba-2 inference.
    #[must_use]
    pub fn new_session(&self) -> Mamba2Session {
        let cfg = Mamba2Config {
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            state_size: self.state_size,
            d_conv: self.d_conv,
        };
        let states = (0..self.n_layers)
            .map(|_| Mamba2State::new(cfg))
            .collect();
        let conv_bufs = (0..self.n_layers)
            .map(|_| vec![0.0; self.conv_dim * self.d_conv])
            .collect();
        Mamba2Session {
            states,
            conv_bufs,
            x: vec![0.0; self.d_model],
            xb: vec![0.0; self.d_model],
            proj: vec![0.0; self.d_inner + self.conv_dim + self.n_heads],
            xbc: vec![0.0; self.conv_dim],
            y: vec![0.0; self.d_inner],
            y_norm: vec![0.0; self.d_inner],
            out_buf: vec![0.0; self.d_model],
            logits: vec![0.0; self.vocab_size],
        }
    }

    fn embed_into(&self, token_id: usize, dst: &mut [f32]) {
        let row_bytes = self.token_embd.row_bytes;
        let bytes = &self.mmap[self.token_embd.range.clone()];
        let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
        for (b, out_chunk) in row
            .as_chunks::<Q8_0_BLOCK_BYTES>().0.iter()
            .zip(dst.as_chunks_mut::<Q8_0_BLOCK_ELEMS>().0.iter_mut())
        {
            dequantize_q8_0_block(b, out_chunk);
        }
    }

    /// Run one autoregressive Mamba-2 token step in constant `O(1)` memory.
    pub fn forward_token<'a>(&self, token_id: usize, session: &'a mut Mamba2Session) -> &'a [f32] {
        self.embed_into(token_id, &mut session.x);
        let d_inner = self.d_inner;
        let conv_dim = self.conv_dim;
        let n_heads = self.n_heads;
        let head_dim = self.head_dim;
        let state_size = self.state_size;
        let d_conv = self.d_conv;
        let group_size = n_heads / self.n_groups;

        #[cfg(target_arch = "x86_64")]
        let has_avx2_fma = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2_fma = false;

        for ((lw, st), conv_buf) in self.layers.iter().zip(session.states.iter_mut()).zip(session.conv_bufs.iter_mut()) {
            rmsnorm(&mut session.xb, &session.x, &lw.attn_norm, self.rms_eps);
            matmul_q8_parallel(
                &self.mmap[lw.ssm_in.range.clone()],
                &session.xb,
                &mut session.proj,
                lw.ssm_in.row_bytes,
                self.n_threads,
            );

            let (z, rest) = session.proj.split_at(d_inner);
            let (xbc_in, dt_raw) = rest.split_at(conv_dim);

            // Causal depthwise Conv1D + SiLU via constant-size ring buffer.
            for c in 0..conv_dim {
                let buf = &mut conv_buf[c * d_conv..(c + 1) * d_conv];
                for k in 0..d_conv - 1 {
                    buf[k] = buf[k + 1];
                }
                buf[d_conv - 1] = xbc_in[c];
                let w = &lw.ssm_conv1d_w[c * d_conv..(c + 1) * d_conv];
                let mut acc = lw.ssm_conv1d_b[c];
                for (&bv, &wv) in buf.iter().zip(w.iter()) {
                    acc = bv.mul_add(wv, acc);
                }
                session.xbc[c] = silu(acc);
            }

            let x_ssm = &session.xbc[..d_inner];
            let b_vec = &session.xbc[d_inner..d_inner + self.n_groups * state_size];
            let c_vec = &session.xbc[d_inner + self.n_groups * state_size..conv_dim];

            // Selective SSM recurrence (single-threaded AVX2+FMA avoids 24 barriers/token).
            for h in 0..n_heads {
                let g = h / group_size;
                let dt = softplus(dt_raw[h] + lw.ssm_dt_bias[h]);
                let da = (dt * lw.ssm_a[h]).exp();
                let dh = lw.ssm_d[h];
                let bg = &b_vec[g * state_size..(g + 1) * state_size];
                let cg = &c_vec[g * state_size..(g + 1) * state_size];
                let h_base = h * head_dim * state_size;
                let x_base = h * head_dim;

                for p in 0..head_dim {
                    let xp = x_ssm[x_base + p];
                    let dt_x = dt * xp;
                    let hs = &mut st.h[h_base + p * state_size..h_base + (p + 1) * state_size];
                    let yv = if has_avx2_fma {
                        #[cfg(target_arch = "x86_64")]
                        {
                            // SAFETY: runtime check above confirmed AVX2 and FMA support.
                            unsafe { ssm_update_row_avx2(hs, bg, cg, da, dt_x) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            0.0f32
                        }
                    } else {
                        let mut acc = 0.0f32;
                        for ((slot, &bv), &cv) in hs.iter_mut().zip(bg.iter()).zip(cg.iter()) {
                            let s = (*slot).mul_add(da, dt_x * bv);
                            *slot = s;
                            acc = s.mul_add(cv, acc);
                        }
                        acc
                    };
                    session.y[x_base + p] = dh.mul_add(xp, yv);
                }
            }

            // Gated RMSNorm: rmsnorm(y * silu(z)) * ssm_norm.
            for i in 0..d_inner {
                session.y[i] *= silu(z[i]);
            }
            rmsnorm(&mut session.y_norm, &session.y, &lw.ssm_norm, self.rms_eps);

            matmul_q8_parallel(
                &self.mmap[lw.ssm_out.range.clone()],
                &session.y_norm,
                &mut session.out_buf,
                lw.ssm_out.row_bytes,
                self.n_threads,
            );
            for (dst, &delta) in session.x.iter_mut().zip(session.out_buf.iter()) {
                *dst += delta;
            }
        }

        rmsnorm(&mut session.xb, &session.x, &self.output_norm, self.rms_eps);
        matmul_q8_parallel(
            &self.mmap[self.output_weight.range.clone()],
            &session.xb,
            &mut session.logits,
            self.output_weight.row_bytes,
            self.n_threads,
        );
        &session.logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_and_stability_over_100k_steps() {
        let cfg = Mamba2Config {
            n_heads: 2,
            head_dim: 4,
            state_size: 8,
            d_conv: 4,
        };
        let mut st = Mamba2State::new(cfg);
        let initial_bytes = st.state_bytes();
        let x_in = [0.25f32; 8];
        let dt = [0.05f32; 2];
        let a_log = [-0.5f32; 2];
        let d_skip = [1.0f32; 2];
        let b_in = [0.1f32; 16];
        let c_in = [0.1f32; 16];
        let mut y_out = [0.0f32; 8];

        for _ in 0..100_000 {
            st.ssm_step(&x_in, &dt, &a_log, &d_skip, &b_in, &c_in, &mut y_out);
        }
        assert_eq!(st.state_bytes(), initial_bytes);
        assert!(st.h.iter().all(|v| v.is_finite()));
        assert!(y_out.iter().all(|v| v.is_finite()));
    }
}
