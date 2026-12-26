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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q8_0_avx2_f16c(q8_row: &[u8], x: &[f32]) -> f32 {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;

    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    let mut sum_vec = _mm256_setzero_ps();

    for b in 0..n_blocks {
        // SAFETY: Caller asserts exact slice lengths; `b < n_blocks` guarantees valid offsets.
        let block = unsafe { q8_row.as_ptr().add(b * Q8_0_BLOCK_BYTES) };
        // SAFETY: First 2 bytes of every 34-byte Q8_0 block hold the f16 scale.
        let scale_bits = unsafe { u16::from_le_bytes([*block, *block.add(1)]) };
        let scale_f = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(scale_bits))));
        let scale = _mm256_set1_ps(scale_f);
        // SAFETY: Offset +2 points to the 32 signed quant bytes inside the block.
        let qs = unsafe { block.add(2) };
        // SAFETY: `b * 32 + 32 <= x.len()` guaranteed by caller assertion.
        let xp = unsafe { x.as_ptr().add(b * Q8_0_BLOCK_ELEMS) };

        let mut acc = _mm256_setzero_ps();
        for chunk in 0..4 {
            let off = chunk * 8;
            #[allow(clippy::cast_ptr_alignment)]
            // SAFETY: off + 8 <= 32.
            let q8 = unsafe { _mm_loadl_epi64(qs.add(off).cast::<__m128i>()) };
            let q32 = _mm256_cvtepi8_epi32(q8);
            let qf = _mm256_cvtepi32_ps(q32);
            // SAFETY: xp + off + 8 <= x.len().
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
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2+FMA+F16C verified at runtime, exact lengths asserted above.
            return unsafe { dot_q8_0_avx2_f16c(q8_row, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA CPU features verified at runtime, and exact slice lengths
            // were asserted above in release mode as well as debug mode.
            return unsafe { dot_q8_0_avx2(q8_row, x) };
        }
    }
    dot_q8_0_scalar(q8_row, x)
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_q8_0_q8_avx2_f16c(
    q8_row: &[u8],
    y_blocks: &[crate::kernels::q8_act::Q8ActBlock],
) -> f32 {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_set1_epi16, _mm256_sign_epi8, _mm_add_epi32, _mm_cvtph_ps,
        _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_cvtss_f32, _mm_shuffle_epi32,
    };
    let ones = _mm256_set1_epi16(1);
    let n_blocks = y_blocks.len().min(q8_row.len() / Q8_0_BLOCK_BYTES);
    let mut total0 = 0.0f32;
    let mut total1 = 0.0f32;
    let mut b = 0usize;

    while b + 2 <= n_blocks {
        let yb0 = &y_blocks[b];
        let yb1 = &y_blocks[b + 1];
        // SAFETY: b + 2 <= n_blocks guarantees both 34-byte Q8_0 blocks and Q8ActBlocks are in bounds.
        let (d0, i0, d1, i1) = unsafe {
            let blk0 = q8_row.as_ptr().add(b * Q8_0_BLOCK_BYTES);
            let blk1 = blk0.add(Q8_0_BLOCK_BYTES);
            let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                u16::from_le_bytes([*blk0, *blk0.add(1)]),
            ))));
            let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                u16::from_le_bytes([*blk1, *blk1.add(1)]),
            ))));

            let vw0 = _mm256_loadu_si256(blk0.add(2).cast());
            let vy0 = _mm256_loadu_si256(yb0.qs.as_ptr().cast());
            let vw1 = _mm256_loadu_si256(blk1.add(2).cast());
            let vy1 = _mm256_loadu_si256(yb1.qs.as_ptr().cast());

            let p32_0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vy0, vw0)),
                ones,
            );
            let p32_1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vy1, vw1)),
                ones,
            );

            let s4_0 = _mm_add_epi32(_mm256_castsi256_si128(p32_0), _mm256_extracti128_si256::<1>(p32_0));
            let s2_0 = _mm_add_epi32(s4_0, _mm_shuffle_epi32::<0x4e>(s4_0));
            let s1_0 = _mm_add_epi32(s2_0, _mm_shuffle_epi32::<0x01>(s2_0));

            let s4_1 = _mm_add_epi32(_mm256_castsi256_si128(p32_1), _mm256_extracti128_si256::<1>(p32_1));
            let s2_1 = _mm_add_epi32(s4_1, _mm_shuffle_epi32::<0x4e>(s4_1));
            let s1_1 = _mm_add_epi32(s2_1, _mm_shuffle_epi32::<0x01>(s2_1));

            (d0, _mm_cvtsi128_si32(s1_0), d1, _mm_cvtsi128_si32(s1_1))
        };
        #[allow(clippy::cast_precision_loss)]
        {
            total0 = (d0 * yb0.d).mul_add(i0 as f32, total0);
            total1 = (d1 * yb1.d).mul_add(i1 as f32, total1);
        }
        b += 2;
    }
    let mut total = total0 + total1;
    if b < n_blocks {
        let yb = &y_blocks[b];
        // SAFETY: b < n_blocks guarantees valid offsets.
        let (d_w, dot_i32) = unsafe {
            let block = q8_row.as_ptr().add(b * Q8_0_BLOCK_BYTES);
            let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                u16::from_le_bytes([*block, *block.add(1)]),
            ))));
            let vw = _mm256_loadu_si256(block.add(2).cast());
            let vy = _mm256_loadu_si256(yb.qs.as_ptr().cast());
            let p32 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vy, vw)),
                ones,
            );
            let s4 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256::<1>(p32));
            let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4e>(s4));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0x01>(s2));
            (d_w, _mm_cvtsi128_si32(s1))
        };
        #[allow(clippy::cast_precision_loss)]
        {
            total = (d_w * yb.d).mul_add(dot_i32 as f32, total);
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn matmul_q8_0_q8_rows_avx2_f16c(
    data: &[u8],
    y_blocks: &[crate::kernels::q8_act::Q8ActBlock],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        // SAFETY: Caller verified AVX2+FMA+F16C support.
        *dst = unsafe { dot_q8_0_q8_avx2_f16c(row, y_blocks) };
    }
}

/// Multiplies a contiguous slice of `Q8_0` rows by quantized `Q8` activations.
pub fn matmul_q8_0_q8_rows(
    data: &[u8],
    y_blocks: &[crate::kernels::q8_act::Q8ActBlock],
    x_fallback: &[f32],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: Runtime check above confirmed AVX2, FMA, and F16C support.
        unsafe {
            matmul_q8_0_q8_rows_avx2_f16c(data, y_blocks, out, start_row, row_bytes);
        }
        return;
    }
    let _ = y_blocks;
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        *dst = dot_q8_0(row, x_fallback);
    }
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
