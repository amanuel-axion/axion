#[cfg(any(target_arch = "x86_64", test))]
use crate::kernels::q4_k::{Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS};
#[cfg(any(target_arch = "x86_64", test))]
use crate::kernels::q6_k::{Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS};

pub const Q8_ACT_BLOCK: usize = 32;

/// One 32-element quantized activation block (`x ≈ d * qs`).
#[derive(Debug, Clone, Copy)]
pub struct Q8ActBlock {
    pub d: f32,
    pub qs: [i8; Q8_ACT_BLOCK],
    pub bsum: i32,
    pub bsum_lo: i16,
    pub bsum_hi: i16,
}

impl Default for Q8ActBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; Q8_ACT_BLOCK],
            bsum: 0,
            bsum_lo: 0,
            bsum_hi: 0,
        }
    }
}

/// Quantizes `x` into 32-element `i8` activation blocks for integer SIMD matmul.
pub fn quantize_activations(x: &[f32], out: &mut Vec<Q8ActBlock>) {
    out.clear();
    let chunks = x.as_chunks::<Q8_ACT_BLOCK>().0;
    out.reserve(chunks.len());
    for chunk in chunks {
        let mut amax = 0.0f32;
        for &v in chunk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0f32;
        let id = if amax > 0.0 { 127.0f32 / amax } else { 0.0 };
        let mut qs = [0i8; Q8_ACT_BLOCK];
        let mut bsum_lo = 0i16;
        let mut bsum_hi = 0i16;
        for (i, (dst, &v)) in qs.iter_mut().zip(chunk.iter()).enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            *dst = q;
            if i < 16 {
                bsum_lo += i16::from(q);
            } else {
                bsum_hi += i16::from(q);
            }
        }
        let bsum = i32::from(bsum_lo) + i32::from(bsum_hi);
        out.push(Q8ActBlock {
            d,
            qs,
            bsum,
            bsum_lo,
            bsum_hi,
        });
    }
}

#[cfg(target_arch = "x86_64")]
const fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_m256i_i32_avx2(p32: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm_add_epi32, _mm_cvtsi128_si32,
        _mm_shuffle_epi32,
    };
    let hi = _mm256_extracti128_si256::<1>(p32);
    let lo = _mm256_castsi256_si128(p32);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4e>(s4));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0x01>(s2));
    _mm_cvtsi128_si32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_m256i_split16_avx2(p32: std::arch::x86_64::__m256i) -> (i32, i32) {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm_add_epi32, _mm_cvtsi128_si32,
        _mm_shuffle_epi32,
    };
    let lo = _mm256_castsi256_si128(p32);
    let lo2 = _mm_add_epi32(lo, _mm_shuffle_epi32::<0x4e>(lo));
    let lo1 = _mm_add_epi32(lo2, _mm_shuffle_epi32::<0x01>(lo2));

    let hi = _mm256_extracti128_si256::<1>(p32);
    let hi2 = _mm_add_epi32(hi, _mm_shuffle_epi32::<0x4e>(hi));
    let hi1 = _mm_add_epi32(hi2, _mm_shuffle_epi32::<0x01>(hi2));

    (_mm_cvtsi128_si32(lo1), _mm_cvtsi128_si32(hi1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16_to_f32_f16c(bits: u16) -> f32 {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi32_si128, _mm_cvtss_f32};
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_q4_k_q8_row_avx2(row: &[u8], y_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_set1_epi8, _mm256_srli_epi16,
    };

    let mask_0f = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut total = 0.0f32;
    let blocks_per_super = Q4_K_BLOCK_ELEMS / Q8_ACT_BLOCK;

    for (block, y_sup) in row
        .as_chunks::<Q4_K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(y_blocks.chunks_exact(blocks_per_super))
    {
        // SAFETY: caller verified F16C.
        let d_all = unsafe { f16_to_f32_f16c(u16::from_le_bytes([block[0], block[1]])) };
        // SAFETY: caller verified F16C.
        let dmin_all = unsafe { f16_to_f32_f16c(u16::from_le_bytes([block[2], block[3]])) };
        let scales = &block[4..16];
        let qs = &block[16..144];

        for group in 0..4 {
            let j = group * 2;
            let (sc0, m0) = get_scale_min_k4(j, scales);
            let (sc1, m1) = get_scale_min_k4(j + 1, scales);
            let y0 = &y_sup[j];
            let y1 = &y_sup[j + 1];

            // SAFETY: `qs[group*32..(group+1)*32]` and `y0.qs`/`y1.qs` are 32 bytes in bounds; AVX2 verified by caller.
            let (dot0, dot1) = unsafe {
                let qv = _mm256_loadu_si256(qs.as_ptr().add(group * 32).cast());
                let vu_lo = _mm256_and_si256(qv, mask_0f);
                let vu_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_0f);
                let vy0 = _mm256_loadu_si256(y0.qs.as_ptr().cast());
                let vy1 = _mm256_loadu_si256(y1.qs.as_ptr().cast());
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(vu_lo, vy0), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(vu_hi, vy1), ones);
                (hsum_m256i_i32_avx2(p0), hsum_m256i_i32_avx2(p1))
            };

            let s0 = f32::from(sc0);
            let mn0 = f32::from(m0);
            let s1 = f32::from(sc1);
            let mn1 = f32::from(m1);

            #[allow(clippy::cast_precision_loss)]
            let term0 =
                y0.d * d_all.mul_add(s0 * (dot0 as f32), -(dmin_all * mn0 * (y0.bsum as f32)));
            #[allow(clippy::cast_precision_loss)]
            let term1 =
                y1.d * d_all.mul_add(s1 * (dot1 as f32), -(dmin_all * mn1 * (y1.bsum as f32)));
            total += term0 + term1;
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_q6_k_q8_row_avx2(row: &[u8], y_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_or_si256, _mm256_set1_epi16, _mm256_set1_epi8, _mm256_slli_epi16,
        _mm256_srli_epi16,
    };

    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_0c = _mm256_set1_epi8(0x0c);
    let mask_30 = _mm256_set1_epi8(0x30);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut total = 0.0f32;
    let blocks_per_super = Q6_K_BLOCK_ELEMS / Q8_ACT_BLOCK;

    for (block, y_sup) in row
        .as_chunks::<Q6_K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(y_blocks.chunks_exact(blocks_per_super))
    {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        // SAFETY: caller verified F16C.
        let d = unsafe { f16_to_f32_f16c(u16::from_le_bytes([block[208], block[209]])) };

        for half in 0..2 {
            let ql_b = half * 64;
            let qh_b = half * 32;
            let sc_b = half * 8;
            let yb = half * 4;

            // SAFETY: `ql[ql_b..ql_b+64]` and `qh[qh_b..qh_b+32]` stay in bounds; AVX2 verified by caller.
            let u_vecs = unsafe {
                let vql_lo = _mm256_loadu_si256(ql.as_ptr().add(ql_b).cast());
                let vql_hi = _mm256_loadu_si256(ql.as_ptr().add(ql_b + 32).cast());
                let vqh = _mm256_loadu_si256(qh.as_ptr().add(qh_b).cast());

                let u1 = _mm256_or_si256(
                    _mm256_and_si256(vql_lo, mask_0f),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(vqh, mask_03)),
                );
                let u2 = _mm256_or_si256(
                    _mm256_and_si256(vql_hi, mask_0f),
                    _mm256_slli_epi16::<2>(_mm256_and_si256(vqh, mask_0c)),
                );
                let u3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(vql_lo), mask_0f),
                    _mm256_and_si256(vqh, mask_30),
                );
                let u4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(vql_hi), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(vqh), mask_30),
                );
                [u1, u2, u3, u4]
            };

            for (q_idx, vu) in u_vecs.into_iter().enumerate() {
                let y = &y_sup[yb + q_idx];
                // SAFETY: `y.qs` is a 32-byte array; AVX2 verified by caller.
                let (d_lo, d_hi) = unsafe {
                    let vy = _mm256_loadu_si256(y.qs.as_ptr().cast());
                    let pd = _mm256_madd_epi16(_mm256_maddubs_epi16(vu, vy), ones_i16);
                    hsum_m256i_split16_avx2(pd)
                };
                let b_lo = i32::from(y.bsum_lo);
                let b_hi = i32::from(y.bsum_hi);
                let s_lo = i32::from(scales[sc_b + q_idx * 2].cast_signed());
                let s_hi = i32::from(scales[sc_b + q_idx * 2 + 1].cast_signed());
                let acc_i32 = s_lo * (d_lo - 32 * b_lo) + s_hi * (d_hi - 32 * b_hi);
                #[allow(clippy::cast_precision_loss)]
                {
                    total = (d * y.d).mul_add(acc_i32 as f32, total);
                }
            }
        }
    }
    total
}

/// Multiplies a contiguous slice of `Q4_K` rows by quantized `Q8` activations.
pub fn matmul_q4_k_q8_rows(
    data: &[u8],
    y_blocks: &[Q8ActBlock],
    x_fallback: &[f32],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        // SAFETY: Runtime check above confirmed AVX2 and FMA support.
        unsafe {
            matmul_q4_k_q8_rows_avx2(data, y_blocks, out, start_row, row_bytes);
        }
        return;
    }
    let _ = y_blocks;
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        *dst = crate::kernels::q4_k::dot_q4_k_row(row, x_fallback);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matmul_q4_k_q8_rows_avx2(
    data: &[u8],
    y_blocks: &[Q8ActBlock],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        // SAFETY: Caller verified AVX2+FMA support.
        *dst = unsafe { dot_q4_k_q8_row_avx2(row, y_blocks) };
    }
}

/// Multiplies a contiguous slice of `Q6_K` rows by quantized `Q8` activations.
pub fn matmul_q6_k_q8_rows(
    data: &[u8],
    y_blocks: &[Q8ActBlock],
    x_fallback: &[f32],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        // SAFETY: Runtime check above confirmed AVX2 and FMA support.
        unsafe {
            matmul_q6_k_q8_rows_avx2(data, y_blocks, out, start_row, row_bytes);
        }
        return;
    }
    let _ = y_blocks;
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        *dst = crate::kernels::q6_k::dot_q6_k_row(row, x_fallback);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matmul_q6_k_q8_rows_avx2(
    data: &[u8],
    y_blocks: &[Q8ActBlock],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        // SAFETY: Caller verified AVX2+FMA support.
        *dst = unsafe { dot_q6_k_q8_row_avx2(row, y_blocks) };
    }
}

/// Computes `Q4_K × Q8` integer dot product when AVX2+FMA is available.
#[must_use]
pub fn dot_q4_k_q8_row(row: &[u8], y_blocks: &[Q8ActBlock], x_fallback: &[f32]) -> f32 {
    let _ = y_blocks;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            // SAFETY: Runtime check above confirmed AVX2 and FMA support.
            return unsafe { dot_q4_k_q8_row_avx2(row, y_blocks) };
        }
    }
    crate::kernels::q4_k::dot_q4_k_row(row, x_fallback)
}

/// Computes `Q6_K × Q8` integer dot product when AVX2+FMA is available.
#[must_use]
pub fn dot_q6_k_q8_row(row: &[u8], y_blocks: &[Q8ActBlock], x_fallback: &[f32]) -> f32 {
    let _ = y_blocks;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            // SAFETY: Runtime check above confirmed AVX2 and FMA support.
            return unsafe { dot_q6_k_q8_row_avx2(row, y_blocks) };
        }
    }
    crate::kernels::q6_k::dot_q6_k_row(row, x_fallback)
}


/// Row/stride geometry for batched quantized matrix multiplication.
#[derive(Debug, Clone, Copy)]
pub struct BatchMatmulLayout {
    pub start_row: usize,
    pub row_count: usize,
    pub total_rows: usize,
    pub row_bytes: usize,
}

/// Multiplies a slice of `Q4_K` rows by a batch of `Q8` activation vectors in L1 cache.
pub fn matmul_q4_k_q8_batch_rows(
    data: &[u8],
    y_batch: &[Vec<Q8ActBlock>],
    x_fallbacks: &[&[f32]],
    out: &mut [f32],
    layout: BatchMatmulLayout,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: Runtime check above confirmed AVX2, FMA, and F16C support.
        unsafe {
            matmul_q4_k_q8_batch_rows_avx2(data, y_batch, out, layout);
        }
        return;
    }
    let _ = y_batch;
    for offset in 0..layout.row_count {
        let r = layout.start_row + offset;
        let row = &data[r * layout.row_bytes..(r + 1) * layout.row_bytes];
        for (b, x) in x_fallbacks.iter().enumerate() {
            out[b * layout.total_rows + r] = crate::kernels::q4_k::dot_q4_k_row(row, x);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matmul_q4_k_q8_batch_rows_avx2(
    data: &[u8],
    y_batch: &[Vec<Q8ActBlock>],
    out: &mut [f32],
    layout: BatchMatmulLayout,
) {
    for offset in 0..layout.row_count {
        let r = layout.start_row + offset;
        let row = &data[r * layout.row_bytes..(r + 1) * layout.row_bytes];
        for (b, y_blocks) in y_batch.iter().enumerate() {
            // SAFETY: Caller verified AVX2+FMA+F16C support.
            out[b * layout.total_rows + r] = unsafe { dot_q4_k_q8_row_avx2(row, y_blocks) };
        }
    }
}

/// Multiplies a slice of `Q6_K` rows by a batch of `Q8` activation vectors in L1 cache.
pub fn matmul_q6_k_q8_batch_rows(
    data: &[u8],
    y_batch: &[Vec<Q8ActBlock>],
    x_fallbacks: &[&[f32]],
    out: &mut [f32],
    layout: BatchMatmulLayout,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: Runtime check above confirmed AVX2, FMA, and F16C support.
        unsafe {
            matmul_q6_k_q8_batch_rows_avx2(data, y_batch, out, layout);
        }
        return;
    }
    let _ = y_batch;
    for offset in 0..layout.row_count {
        let r = layout.start_row + offset;
        let row = &data[r * layout.row_bytes..(r + 1) * layout.row_bytes];
        for (b, x) in x_fallbacks.iter().enumerate() {
            out[b * layout.total_rows + r] = crate::kernels::q6_k::dot_q6_k_row(row, x);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matmul_q6_k_q8_batch_rows_avx2(
    data: &[u8],
    y_batch: &[Vec<Q8ActBlock>],
    out: &mut [f32],
    layout: BatchMatmulLayout,
) {
    for offset in 0..layout.row_count {
        let r = layout.start_row + offset;
        let row = &data[r * layout.row_bytes..(r + 1) * layout.row_bytes];
        for (b, y_blocks) in y_batch.iter().enumerate() {
            // SAFETY: Caller verified AVX2+FMA+F16C support.
            out[b * layout.total_rows + r] = unsafe { dot_q6_k_q8_row_avx2(row, y_blocks) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::q4_k::dot_q4_k_row;
    use crate::kernels::q6_k::dot_q6_k_row;

    #[test]
    fn q4_k_q8_matches_f32_dot() {
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        for i in 0..12 {
            block[4 + i] = u8::try_from((i * 3 + 1) & 0x3f).unwrap_or(1);
        }
        for i in 0..128 {
            block[16 + i] = u8::try_from((i * 17 + 5) & 0xff).unwrap_or(0);
        }
        let x: Vec<f32> = (0..Q4_K_BLOCK_ELEMS)
            .map(|i| f32::from(i16::try_from(i % 13).unwrap_or(0) - 6) * 0.125)
            .collect();
        let mut y = Vec::new();
        quantize_activations(&x, &mut y);
        let ref_dot = dot_q4_k_row(&block, &x);
        let int_dot = dot_q4_k_q8_row(&block, &y, &x);
        let rel = (ref_dot - int_dot).abs() / ref_dot.abs().max(1.0);
        assert!(rel < 0.03, "ref={ref_dot} int={int_dot} rel={rel}");
    }

    #[test]
    fn q6_k_q8_matches_f32_dot() {
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        for (i, byte) in block.iter_mut().enumerate().take(128) {
            *byte = u8::try_from((i * 29 + 7) & 0xff).unwrap_or(0);
        }
        for i in 0..64 {
            block[128 + i] = u8::try_from((i * 13 + 3) & 0xff).unwrap_or(0);
        }
        for i in 0..16 {
            let s = i8::try_from((i % 9) + 1).unwrap_or(1) - 5;
            block[192 + i] = s.cast_unsigned();
        }
        block[208..210].copy_from_slice(&0x3800u16.to_le_bytes());
        let x: Vec<f32> = (0..Q6_K_BLOCK_ELEMS)
            .map(|i| f32::from(i16::try_from(i % 11).unwrap_or(0) - 5) * 0.25)
            .collect();
        let mut y = Vec::new();
        quantize_activations(&x, &mut y);
        let ref_dot = dot_q6_k_row(&block, &x);
        let int_dot = dot_q6_k_q8_row(&block, &y, &x);
        let rel = (ref_dot - int_dot).abs() / ref_dot.abs().max(1.0);
        assert!(rel < 0.03, "ref={ref_dot} int={int_dot} rel={rel}");
    }
}
