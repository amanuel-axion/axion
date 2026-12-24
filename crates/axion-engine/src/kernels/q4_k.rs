use crate::kernels::f16_to_f32;

pub const Q4_K_BLOCK_ELEMS: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;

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

/// Dequantizes a single 144-byte `Q4_K` super-block into 256 `f32` values.
pub fn dequantize_q4_k_block(block: &[u8], out: &mut [f32]) {
    assert_eq!(block.len(), Q4_K_BLOCK_BYTES, "invalid Q4_K block size");
    assert_eq!(out.len(), Q4_K_BLOCK_ELEMS, "invalid Q4_K output size");

    let d_all = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin_all = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];

    for group in 0..4 {
        let j = group * 2;
        let (sc0, m0) = get_scale_min_k4(j, scales);
        let (sc1, m1) = get_scale_min_k4(j + 1, scales);
        let d1 = d_all * f32::from(sc0);
        let min1 = dmin_all * f32::from(m0);
        let d2 = d_all * f32::from(sc1);
        let min2 = dmin_all * f32::from(m1);

        let q_slice = &qs[group * 32..(group + 1) * 32];
        let o_lo = &mut out[group * 64..group * 64 + 32];
        for (dst, &qv) in o_lo.iter_mut().zip(q_slice.iter()) {
            *dst = d1.mul_add(f32::from(qv & 0x0f), -min1);
        }
        let o_hi = &mut out[group * 64 + 32..(group + 1) * 64];
        for (dst, &qv) in o_hi.iter_mut().zip(q_slice.iter()) {
            *dst = d2.mul_add(f32::from(qv >> 4), -min2);
        }
    }
}

/// Computes the scalar dot product of one 144-byte `Q4_K` super-block with 256 `f32` activations.
#[must_use]
pub fn dot_q4_k_block(block: &[u8], x: &[f32]) -> f32 {
    assert_eq!(block.len(), Q4_K_BLOCK_BYTES, "invalid Q4_K block size");
    assert_eq!(x.len(), Q4_K_BLOCK_ELEMS, "invalid Q4_K input size");

    let d_all = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin_all = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];

    let mut sum = 0.0f32;
    for group in 0..4 {
        let j = group * 2;
        let (sc0, m0) = get_scale_min_k4(j, scales);
        let (sc1, m1) = get_scale_min_k4(j + 1, scales);
        let d1 = d_all * f32::from(sc0);
        let min1 = dmin_all * f32::from(m0);
        let d2 = d_all * f32::from(sc1);
        let min2 = dmin_all * f32::from(m1);

        let q_slice = &qs[group * 32..(group + 1) * 32];
        let x_lo = &x[group * 64..group * 64 + 32];
        let x_hi = &x[group * 64 + 32..(group + 1) * 64];

        let mut s_lo = 0.0f32;
        let mut sum_x_lo = 0.0f32;
        let mut s_hi = 0.0f32;
        let mut sum_x_hi = 0.0f32;
        for l in 0..32 {
            let qv = q_slice[l];
            let xl = x_lo[l];
            let xh = x_hi[l];
            s_lo = f32::from(qv & 0x0f).mul_add(xl, s_lo);
            sum_x_lo += xl;
            s_hi = f32::from(qv >> 4).mul_add(xh, s_hi);
            sum_x_hi += xh;
        }
        sum += d1.mul_add(s_lo, -(min1 * sum_x_lo)) + d2.mul_add(s_hi, -(min2 * sum_x_hi));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_q4_k_row_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_and_si256, _mm256_castps256_ps128, _mm256_cvtepi32_ps,
        _mm256_cvtepu8_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_set1_epi32, _mm256_setzero_ps, _mm256_srli_epi32, _mm_add_ps, _mm_add_ss,
        _mm_cvtss_f32, _mm_loadl_epi64, _mm_movehdup_ps, _mm_movehl_ps,
    };

    let mask_0f = _mm256_set1_epi32(0x0f);
    let mut total = 0.0f32;

    for (block, x_chunk) in row
        .as_chunks::<Q4_K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<Q4_K_BLOCK_ELEMS>().0.iter())
    {
        let d_all = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin_all = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qs = &block[16..144];

        for group in 0..4 {
            let j = group * 2;
            let (sc0, m0) = get_scale_min_k4(j, scales);
            let (sc1, m1) = get_scale_min_k4(j + 1, scales);
            let d1 = d_all * f32::from(sc0);
            let min1 = dmin_all * f32::from(m0);
            let d2 = d_all * f32::from(sc1);
            let min2 = dmin_all * f32::from(m1);

            let q_base = group * 32;
            let x_lo_base = group * 64;
            let x_hi_base = x_lo_base + 32;

            let mut s_lo = _mm256_setzero_ps();
            let mut sum_x_lo = _mm256_setzero_ps();
            let mut s_hi = _mm256_setzero_ps();
            let mut sum_x_hi = _mm256_setzero_ps();

            for c in 0..4 {
                let off = c * 8;
                // SAFETY: `qs` has 128 bytes and `q_base + off + 8 <= 128`; `x_chunk` has 256 floats and `x_hi_base + off + 8 <= 256`.
                let (q8, xl, xh) = unsafe {
                    (
                        _mm_loadl_epi64(qs.as_ptr().add(q_base + off).cast()),
                        _mm256_loadu_ps(x_chunk.as_ptr().add(x_lo_base + off)),
                        _mm256_loadu_ps(x_chunk.as_ptr().add(x_hi_base + off)),
                    )
                };
                let q32 = _mm256_cvtepu8_epi32(q8);
                let ql = _mm256_cvtepi32_ps(_mm256_and_si256(q32, mask_0f));
                let qh = _mm256_cvtepi32_ps(_mm256_srli_epi32::<4>(q32));

                s_lo = _mm256_fmadd_ps(ql, xl, s_lo);
                sum_x_lo = _mm256_add_ps(sum_x_lo, xl);
                s_hi = _mm256_fmadd_ps(qh, xh, s_hi);
                sum_x_hi = _mm256_add_ps(sum_x_hi, xh);
            }

            let hsum = |v| {
                let hi = _mm256_extractf128_ps::<1>(v);
                let lo = _mm256_castps256_ps128(v);
                let sum = _mm_add_ps(lo, hi);
                let shuf = _mm_movehdup_ps(sum);
                let sums = _mm_add_ps(sum, shuf);
                let shuf2 = _mm_movehl_ps(sums, sums);
                _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
            };

            total += d1.mul_add(hsum(s_lo), -(min1 * hsum(sum_x_lo)))
                + d2.mul_add(hsum(s_hi), -(min2 * hsum(sum_x_hi)));
        }
    }
    total
}

/// Computes the dot product of one quantized `Q4_K` matrix row with `x`.
#[must_use]
pub fn dot_q4_k_row(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check above confirmed AVX2 and FMA support; `as_chunks` bounds all loads inside `dot_q4_k_row_avx2`.
            return unsafe { dot_q4_k_row_avx2(row, x) };
        }
    }
    let mut sum = 0.0f32;
    for (block, x_chunk) in row
        .as_chunks::<Q4_K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<Q4_K_BLOCK_ELEMS>().0.iter())
    {
        sum += dot_q4_k_block(block, x_chunk);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_dot_matches_dequant() {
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
            .map(|i| {
                let signed = i16::try_from(i % 13).unwrap_or(0) - 6;
                f32::from(signed) * 0.125
            })
            .collect();

        let mut deq = [0.0f32; Q4_K_BLOCK_ELEMS];
        dequantize_q4_k_block(&block, &mut deq);
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let scalar_dot = dot_q4_k_block(&block, &x);
        let row_dot = dot_q4_k_row(&block, &x);
        assert!((ref_dot - scalar_dot).abs() < 1e-3);
        assert!((ref_dot - row_dot).abs() < 1e-3);
    }
}
