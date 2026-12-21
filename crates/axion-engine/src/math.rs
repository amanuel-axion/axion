/// Converts an IEEE-754 binary16 bit pattern to f32 without external crates.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant == 0 { 0 } else { mant << 13 };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }

    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// GGML Q8_0 block: 2-byte f16 scale followed by 32 signed i8 quants (34 bytes total).
pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Dequantizes a single 34-byte Q8_0 block into 32 f32 values.
pub fn dequantize_q8_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert_eq!(block.len(), Q8_0_BLOCK_BYTES);
    debug_assert_eq!(out.len(), Q8_0_BLOCK_ELEMS);
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (dst, &q) in out.iter_mut().zip(&block[2..]) {
        *dst = (q as i8 as f32) * scale;
    }
}

fn dot_q8_0_scalar(q8_row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    debug_assert_eq!(q8_row.len(), n_blocks * Q8_0_BLOCK_BYTES);

    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let block = &q8_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let xb = &x[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let qs = &block[2..];
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut j = 0;
        while j < Q8_0_BLOCK_ELEMS {
            a0 += (qs[j] as i8 as f32) * xb[j];
            a1 += (qs[j + 1] as i8 as f32) * xb[j + 1];
            a2 += (qs[j + 2] as i8 as f32) * xb[j + 2];
            a3 += (qs[j + 3] as i8 as f32) * xb[j + 3];
            j += 4;
        }
        total += ((a0 + a1) + (a2 + a3)) * scale;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_avx2(q8_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    let mut sum_vec = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let block = q8_row.as_ptr().add(b * Q8_0_BLOCK_BYTES);
        let scale_bits = u16::from_le_bytes([*block, *block.add(1)]);
        let scale = _mm256_set1_ps(f16_to_f32(scale_bits));
        let qs = block.add(2);
        let xp = x.as_ptr().add(b * Q8_0_BLOCK_ELEMS);

        let mut acc = _mm256_setzero_ps();
        for chunk in 0..4 {
            let off = chunk * 8;
            let q8 = _mm_loadl_epi64(qs.add(off) as *const __m128i);
            let q32 = _mm256_cvtepi8_epi32(q8);
            let qf = _mm256_cvtepi32_ps(q32);
            let xv = _mm256_loadu_ps(xp.add(off));
            acc = _mm256_fmadd_ps(qf, xv, acc);
        }
        sum_vec = _mm256_fmadd_ps(acc, scale, sum_vec);
    }

    let hi = _mm256_extractf128_ps::<1>(sum_vec);
    let lo = _mm256_castps256_ps128(sum_vec);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum4, sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_shuffle_ps::<0x55>(sum2, sum2);
    let sum1 = _mm_add_ss(sum2, shuf2);
    _mm_cvtss_f32(sum1)
}

/// Computes the dot product of a Q8_0-quantized row with an f32 activation vector.
/// Uses AVX2+FMA automatically on supported x86_64 CPUs with a safe scalar fallback.
#[inline]
pub fn dot_q8_0(q8_row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature flags checked above; slices are validated by debug_assert.
            debug_assert_eq!(
                q8_row.len(),
                (x.len() / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
            );
            return unsafe { dot_q8_0_avx2(q8_row, x) };
        }
    }
    dot_q8_0_scalar(q8_row, x)
}

/// RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(x.len(), weight.len());
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0f32 / (ss + eps).sqrt();
    for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = xv * inv_rms * wv;
    }
}

/// In-place numerically stable softmax.
pub fn softmax_in_place(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max_val = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv = 1.0f32 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Applies Rotary Position Embedding (RoPE) in-place to a single head vector.
pub fn apply_rope(head: &mut [f32], pos: usize, freq_base: f32) {
    let head_dim = head.len();
    for i in (0..head_dim).step_by(2) {
        let freq = 1.0f32 / freq_base.powf((i as f32) / (head_dim as f32));
        let angle = (pos as f32) * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let x0 = head[i];
        let x1 = head[i + 1];
        head[i] = x0 * cos_a - x1 * sin_a;
        head[i + 1] = x0 * sin_a + x1 * cos_a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_f16_common_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!((f16_to_f32(0x4000) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn q8_0_dot_matches_dequantized_dot() {
        let mut block = [0u8; Q8_0_BLOCK_BYTES];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for i in 0..Q8_0_BLOCK_ELEMS {
            block[2 + i] = ((i as i8) - 16) as u8;
        }
        let x: Vec<f32> = (0..Q8_0_BLOCK_ELEMS).map(|i| (i as f32) * 0.25).collect();
        let mut deq = [0.0f32; Q8_0_BLOCK_ELEMS];
        dequantize_q8_0_block(&block, &mut deq);

        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((ref_dot - dot_q8_0_scalar(&block, &x)).abs() < 1e-4);
        assert!((ref_dot - dot_q8_0(&block, &x)).abs() < 1e-4);
    }

    #[test]
    fn rmsnorm_and_softmax_are_accurate() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        rmsnorm(&mut out, &x, &w, 1e-5);
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-3);

        let mut logits = [1.0f32, 2.0, 3.0];
        softmax_in_place(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);
    }

    #[test]
    fn rope_preserves_vector_norm() {
        let mut head = [1.0f32, 2.0, -0.5, 0.25];
        let norm_before: f32 = head.iter().map(|v| v * v).sum();
        apply_rope(&mut head, 7, 10_000.0);
        let norm_after: f32 = head.iter().map(|v| v * v).sum();
        assert!((norm_before - norm_after).abs() < 1e-5);
    }
}
