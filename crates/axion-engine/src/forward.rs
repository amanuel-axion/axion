use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;

use crate::gguf::{parse_gguf_with_tokens, GgufSummary, TensorInfo};
use crate::math::{
    dequantize_q8_0_block, dot_q8_0, rmsnorm, silu, softmax_in_place, Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMS,
};

struct Q8Slice {
    start: usize,
    end: usize,
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q: Q8Slice,
    attn_k: Q8Slice,
    attn_v: Q8Slice,
    attn_output: Q8Slice,
    ffn_gate: Q8Slice,
    ffn_up: Q8Slice,
    ffn_down: Q8Slice,
}

pub struct LlamaModel {
    mmap: Mmap,
    pub summary: GgufSummary,
    pub tokens: Vec<String>,
    token_to_id: HashMap<String, usize>,
    token_embd: Q8Slice,
    output_head: Q8Slice,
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
    n_threads: usize,
}

pub struct RunState {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k_cur: Vec<f32>,
    v_cur: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    att: Vec<f32>,
    pub logits: Vec<f32>,
    n_layers: usize,
    kv_dim: usize,
    max_seq_len: usize,
}

impl RunState {
    pub fn new(model: &LlamaModel) -> Self {
        let kv_dim = model.n_kv_heads * model.head_dim;
        let cache_size = model.n_layers * model.max_seq_len * kv_dim;
        Self {
            k: vec![0.0; cache_size],
            v: vec![0.0; cache_size],
            x: vec![0.0; model.dim],
            xb: vec![0.0; model.dim],
            xb2: vec![0.0; model.dim],
            q: vec![0.0; model.dim],
            k_cur: vec![0.0; kv_dim],
            v_cur: vec![0.0; kv_dim],
            hb: vec![0.0; model.hidden_dim],
            hb2: vec![0.0; model.hidden_dim],
            att: vec![0.0; model.max_seq_len],
            logits: vec![0.0; model.vocab_size],
            n_layers: model.n_layers,
            kv_dim,
            max_seq_len: model.max_seq_len,
        }
    }

    #[inline]
    fn kv_offset(&self, layer: usize, pos: usize) -> usize {
        debug_assert!(layer < self.n_layers && pos < self.max_seq_len);
        (layer * self.max_seq_len + pos) * self.kv_dim
    }
}

fn resolve_slice(
    map: &HashMap<String, TensorInfo>,
    data_offset: usize,
    file_len: usize,
    name: &str,
    expected_type: u32,
) -> Result<Q8Slice> {
    let info = map
        .get(name)
        .with_context(|| format!("missing tensor {name}"))?;
    if info.ggml_type != expected_type {
        bail!(
            "tensor {name} has type {}, expected {expected_type}",
            info.ggml_type
        );
    }
    let start = data_offset + info.offset as usize;
    let elems: usize = info.dims.iter().map(|&d| d as usize).product();
    let nbytes = match expected_type {
        0 => elems * 4,
        8 => (elems / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES,
        other => bail!("unsupported tensor type {other} for {name}"),
    };
    let end = start + nbytes;
    if end > file_len {
        bail!("tensor {name} extends past EOF");
    }
    Ok(Q8Slice { start, end })
}

fn read_f32_slice(mmap: &Mmap, slice: &Q8Slice) -> Vec<f32> {
    let bytes = &mmap[slice.start..slice.end];
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    out
}

impl LlamaModel {
    pub fn load(path: &Path, max_seq_len: usize) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open model file {}", path.display()))?;
        let file_size = file.metadata()?.len();
        // SAFETY: read-only memory map of an immutable model file during inference.
        let mmap = unsafe { Mmap::map(&file)? };
        let (summary, tokens) = parse_gguf_with_tokens(&mmap, file_size)?;

        let n_layers = summary.block_count.context("missing block_count")? as usize;
        let dim = summary
            .embedding_length
            .context("missing embedding_length")? as usize;
        let hidden_dim = summary
            .feed_forward_length
            .context("missing feed_forward_length")? as usize;
        let n_heads = summary.head_count.context("missing head_count")? as usize;
        let n_kv_heads = summary.head_count_kv.unwrap_or(n_heads as u64) as usize;
        let head_dim = dim / n_heads;
        let rms_eps = summary.rms_eps.unwrap_or(1e-5);
        let rope_freq_base = summary.rope_freq_base.unwrap_or(10_000.0);

        let mut tensor_map = HashMap::with_capacity(summary.tensors.len());
        for t in &summary.tensors {
            tensor_map.insert(t.name.clone(), t.clone());
        }

        let embd_info = tensor_map
            .get("token_embd.weight")
            .context("missing token_embd.weight")?;
        let vocab_size = embd_info
            .dims
            .get(1)
            .copied()
            .context("bad token_embd dims")? as usize;

        let d_off = summary.data_offset;
        let f_len = mmap.len();
        let token_embd = resolve_slice(&tensor_map, d_off, f_len, "token_embd.weight", 8)?;
        let output_head = if tensor_map.contains_key("output.weight") {
            resolve_slice(&tensor_map, d_off, f_len, "output.weight", 8)?
        } else {
            Q8Slice {
                start: token_embd.start,
                end: token_embd.end,
            }
        };
        let norm_slice = resolve_slice(&tensor_map, d_off, f_len, "output_norm.weight", 0)?;
        let output_norm = read_f32_slice(&mmap, &norm_slice);
        let rope_freqs = if tensor_map.contains_key("rope_freqs.weight") {
            let rf = resolve_slice(&tensor_map, d_off, f_len, "rope_freqs.weight", 0)?;
            Some(read_f32_slice(&mmap, &rf))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let an = resolve_slice(
                &tensor_map,
                d_off,
                f_len,
                &format!("blk.{l}.attn_norm.weight"),
                0,
            )?;
            let fnm = resolve_slice(
                &tensor_map,
                d_off,
                f_len,
                &format!("blk.{l}.ffn_norm.weight"),
                0,
            )?;
            layers.push(LayerWeights {
                attn_norm: read_f32_slice(&mmap, &an),
                ffn_norm: read_f32_slice(&mmap, &fnm),
                attn_q: resolve_slice(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_q.weight"),
                    8,
                )?,
                attn_k: resolve_slice(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_k.weight"),
                    8,
                )?,
                attn_v: resolve_slice(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_v.weight"),
                    8,
                )?,
                attn_output: resolve_slice(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.attn_output.weight"),
                    8,
                )?,
                ffn_gate: resolve_slice(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_gate.weight"),
                    8,
                )?,
                ffn_up: resolve_slice(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_up.weight"),
                    8,
                )?,
                ffn_down: resolve_slice(
                    &tensor_map,
                    d_off,
                    f_len,
                    &format!("blk.{l}.ffn_down.weight"),
                    8,
                )?,
            });
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(id);
        }

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        Ok(Self {
            mmap,
            summary,
            tokens,
            token_to_id,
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
            n_threads,
        })
    }

    fn embed_token(&self, token_id: usize, out: &mut [f32]) {
        let bytes = &self.mmap[self.token_embd.start..self.token_embd.end];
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

    #[inline]
    fn matmul_q8(&self, slice: &Q8Slice, x: &[f32], out: &mut [f32]) {
        let bytes = &self.mmap[slice.start..slice.end];
        let in_dim = x.len();
        let row_bytes = (in_dim / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        debug_assert_eq!(bytes.len(), out.len() * row_bytes);

        // Only pay OS thread-spawn overhead when the matrix is genuinely large
        let total_ops = out.len() * in_dim;
        let threads = if self.n_threads <= 1 || total_ops < 4_000_000 {
            1
        } else if total_ops < 16_000_000 {
            self.n_threads.min(4)
        } else {
            self.n_threads
        };

        if threads == 1 {
            for (i, dst) in out.iter_mut().enumerate() {
                let row = &bytes[i * row_bytes..(i + 1) * row_bytes];
                *dst = dot_q8_0(row, x);
            }
            return;
        }

        let chunk_rows = out.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for (t_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                let row_start = t_idx * chunk_rows;
                let byte_start = row_start * row_bytes;
                let byte_end = byte_start + out_chunk.len() * row_bytes;
                let weight_chunk = &bytes[byte_start..byte_end];
                scope.spawn(move || {
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let row = &weight_chunk[local_i * row_bytes..(local_i + 1) * row_bytes];
                        *dst = dot_q8_0(row, x);
                    }
                });
            }
        });
    }

    #[inline]
    fn apply_rope_with_freqs(&self, head: &mut [f32], pos: usize) {
        let hd = head.len();
        let rf = self.rope_freqs.as_deref();
        for i in (0..hd).step_by(2) {
            let mut freq = 1.0f32 / self.rope_freq_base.powf((i as f32) / (hd as f32));
            if let Some(table) = rf {
                if let Some(&scale) = table.get(i / 2) {
                    if scale != 0.0 {
                        freq /= scale;
                    }
                }
            }
            let (sin_a, cos_a) = ((pos as f32) * freq).sin_cos();
            let x0 = head[i];
            let x1 = head[i + 1];
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + 1] = x0 * sin_a + x1 * cos_a;
        }
    }

    pub fn forward_token(&self, token_id: usize, pos: usize, st: &mut RunState) {
        let kv_dim = self.n_kv_heads * self.head_dim;
        let gqa_ratio = self.n_heads / self.n_kv_heads;
        let attn_scale = 1.0f32 / (self.head_dim as f32).sqrt();

        self.embed_token(token_id, &mut st.x);

        for (l, lw) in self.layers.iter().enumerate() {
            rmsnorm(&mut st.xb, &st.x, &lw.attn_norm, self.rms_eps);

            self.matmul_q8(&lw.attn_q, &st.xb, &mut st.q);
            self.matmul_q8(&lw.attn_k, &st.xb, &mut st.k_cur);
            self.matmul_q8(&lw.attn_v, &st.xb, &mut st.v_cur);

            for h in 0..self.n_heads {
                let start = h * self.head_dim;
                self.apply_rope_with_freqs(&mut st.q[start..start + self.head_dim], pos);
            }
            for h in 0..self.n_kv_heads {
                let start = h * self.head_dim;
                self.apply_rope_with_freqs(&mut st.k_cur[start..start + self.head_dim], pos);
            }

            let cur_off = st.kv_offset(l, pos);
            st.k[cur_off..cur_off + kv_dim].copy_from_slice(&st.k_cur);
            st.v[cur_off..cur_off + kv_dim].copy_from_slice(&st.v_cur);

            st.xb.fill(0.0);
            let base_off = l * st.max_seq_len * kv_dim;
            for h in 0..self.n_heads {
                let q_head = &st.q[h * self.head_dim..(h + 1) * self.head_dim];
                let kvh = h / gqa_ratio;
                let scores = &mut st.att[..=pos];
                for (t, score) in scores.iter_mut().enumerate() {
                    let k_start = base_off + t * kv_dim + kvh * self.head_dim;
                    let k_head = &st.k[k_start..k_start + self.head_dim];
                    let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(a, b)| a * b).sum();
                    *score = dot * attn_scale;
                }
                softmax_in_place(scores);

                let out_head = &mut st.xb[h * self.head_dim..(h + 1) * self.head_dim];
                for (t, &w) in scores.iter().enumerate() {
                    let v_start = base_off + t * kv_dim + kvh * self.head_dim;
                    let v_head = &st.v[v_start..v_start + self.head_dim];
                    for (dst, &val) in out_head.iter_mut().zip(v_head.iter()) {
                        *dst += w * val;
                    }
                }
            }

            self.matmul_q8(&lw.attn_output, &st.xb, &mut st.xb2);
            for (dst, &delta) in st.x.iter_mut().zip(st.xb2.iter()) {
                *dst += delta;
            }

            rmsnorm(&mut st.xb, &st.x, &lw.ffn_norm, self.rms_eps);
            self.matmul_q8(&lw.ffn_gate, &st.xb, &mut st.hb);
            self.matmul_q8(&lw.ffn_up, &st.xb, &mut st.hb2);
            for (g, &u) in st.hb.iter_mut().zip(st.hb2.iter()) {
                *g = silu(*g) * u;
            }

            self.matmul_q8(&lw.ffn_down, &st.hb, &mut st.xb);
            for (dst, &delta) in st.x.iter_mut().zip(st.xb.iter()) {
                *dst += delta;
            }
        }

        rmsnorm(&mut st.xb, &st.x, &self.output_norm, self.rms_eps);
        self.matmul_q8(&self.output_head, &st.xb, &mut st.logits);
    }

    pub fn is_stop_token(&self, token_id: usize) -> bool {
        if Some(token_id as u32) == self.summary.eos_token_id {
            return true;
        }
        matches!(
            self.tokens.get(token_id).map(|s| s.as_str()),
            Some("<|eot_id|>" | "<|im_end|>" | "<|end_of_text|>")
        )
    }

    pub fn encode_basic(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        if let Some(bos) = self.summary.bos_token_id {
            if !text.starts_with("<|begin_of_text|>") {
                ids.push(bos as usize);
            }
        }
        self.encode_segment(text, &mut ids);
        ids
    }

    fn encode_segment(&self, text: &str, ids: &mut Vec<usize>) {
        const SPECIALS: &[&str] = &[
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|im_start|>",
            "<|im_end|>",
        ];

        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for &sp in SPECIALS {
                if let Some(idx) = rest.find(sp) {
                    if earliest.is_none_or(|(best, _)| idx < best) {
                        earliest = Some((idx, sp));
                    }
                }
            }
            match earliest {
                Some((0, sp)) => {
                    if let Some(&id) = self.token_to_id.get(sp) {
                        ids.push(id);
                    }
                    rest = &rest[sp.len()..];
                }
                Some((idx, _)) => {
                    self.encode_plain(&rest[..idx], ids);
                    rest = &rest[idx..];
                }
                None => {
                    self.encode_plain(rest, ids);
                    break;
                }
            }
        }
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<usize>) {
        let encoded = text.replace(' ', "Ġ").replace('\n', "Ċ");
        let chars: Vec<char> = encoded.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let max_len = (chars.len() - i).min(24);
            let mut matched = None;
            for len in (1..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.token_to_id.get(&cand) {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                ids.push(id);
                i += len;
            } else {
                i += 1;
            }
        }
    }

    pub fn decode_token_bytes(&self, token_id: usize) -> Vec<u8> {
        let Some(raw) = self.tokens.get(token_id) else {
            return Vec::new();
        };
        if raw.contains('▁') {
            return raw.replace('▁', " ").into_bytes();
        }
        let mut bytes = Vec::with_capacity(raw.len());
        for ch in raw.chars() {
            let cp = ch as u32;
            let b = match cp {
                0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => Some(cp as u8),
                0x100..=0x143 => {
                    let mut idx = 0x100u32;
                    let mut found = None;
                    for candidate in 0u32..=255 {
                        if matches!(candidate, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
                            continue;
                        }
                        if idx == cp {
                            found = Some(candidate as u8);
                            break;
                        }
                        idx += 1;
                    }
                    found
                }
                _ => None,
            };
            if let Some(byte) = b {
                bytes.push(byte);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    pub fn decode_token(&self, token_id: usize) -> String {
        String::from_utf8_lossy(&self.decode_token_bytes(token_id)).into_owned()
    }
}

pub fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}
