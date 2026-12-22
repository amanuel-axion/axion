pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = i32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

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

pub fn dequantize_q8_0_block(block: &[u8], out: &mut [f32]) {
    assert_eq!(block.len(), Q8_0_BLOCK_BYTES);
    assert_eq!(out.len(), Q8_0_BLOCK_ELEMS);
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (dst, &q) in out.iter_mut().zip(&block[2..]) {
        *dst = f32::from(q.cast_signed()) * scale;
    }
}

pub fn dot_q8_0_scalar(q8_row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    assert_eq!(x.len() % Q8_0_BLOCK_ELEMS, 0);
    assert_eq!(q8_row.len(), n_blocks * Q8_0_BLOCK_BYTES);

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
            a0 = f32::from(qs[j].cast_signed()).mul_add(xb[j], a0);
            a1 = f32::from(qs[j + 1].cast_signed()).mul_add(xb[j + 1], a1);
            a2 = f32::from(qs[j + 2].cast_signed()).mul_add(xb[j + 2], a2);
            a3 = f32::from(qs[j + 3].cast_signed()).mul_add(xb[j + 3], a3);
            j += 4;
        }
        total = ((a0 + a1) + (a2 + a3)).mul_add(scale, total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_avx2(q8_row: &[u8], x: &[f32]) -> f32 {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;

    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    let mut sum_vec = _mm256_setzero_ps();

    for b in 0..n_blocks {
        // SAFETY: Caller asserts exact slice lengths in release mode; `b < n_blocks`
        // guarantees all offsets inside this 34-byte block and 32-element x slice are valid.
        let block = unsafe { q8_row.as_ptr().add(b * Q8_0_BLOCK_BYTES) };
        // SAFETY: First 2 bytes of every 34-byte Q8_0 block hold the f16 scale.
        let scale_bits = unsafe { u16::from_le_bytes([*block, *block.add(1)]) };
        let scale = _mm256_set1_ps(f16_to_f32(scale_bits));
        // SAFETY: Offset +2 points to the 32 signed quant bytes inside the block.
        let qs = unsafe { block.add(2) };
        // SAFETY: `b * 32 + 32 <= x.len()` is guaranteed by caller assertion.
        let xp = unsafe { x.as_ptr().add(b * Q8_0_BLOCK_ELEMS) };

        let mut acc = _mm256_setzero_ps();
        for chunk in 0..4 {
            let off = chunk * 8;
            // SAFETY: `_mm_loadl_epi64` reads 8 unaligned bytes from `[qs + off .. qs + off + 8]`,
            // where `off + 8 <= 32`. Casting to `*const __m128i` is only for the intrinsic signature.
            #[allow(clippy::cast_ptr_alignment)]
            let q8 = unsafe { _mm_loadl_epi64(qs.add(off).cast::<__m128i>()) };
            let q32 = _mm256_cvtepi8_epi32(q8);
            let qf = _mm256_cvtepi32_ps(q32);
            // SAFETY: `_mm256_loadu_ps` loads 8 unaligned f32s within `[xp + off .. xp + off + 8]`.
            let xv = unsafe { _mm256_loadu_ps(xp.add(off)) };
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

#[inline]
pub fn dot_q8_0(q8_row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(x.len() % Q8_0_BLOCK_ELEMS, 0);
    assert_eq!(
        q8_row.len(),
        (x.len() / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA CPU features verified at runtime, and exact slice lengths
            // were asserted above in release mode as well as debug mode.
            return unsafe { dot_q8_0_avx2(q8_row, x) };
        }
    }
    dot_q8_0_scalar(q8_row, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_f16_common_values() {
        assert!((f16_to_f32(0x0000) - 0.0).abs() < f32::EPSILON);
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < f32::EPSILON);
        assert!((f16_to_f32(0xbc00) - (-1.0)).abs() < f32::EPSILON);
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
}
