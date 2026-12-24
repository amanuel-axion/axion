use crate::kernels::f16_to_f32;

pub const Q6_K_BLOCK_ELEMS: usize = 256;
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Dequantizes a single 210-byte `Q6_K` super-block into 256 `f32` values.
pub fn dequantize_q6_k_block(block: &[u8], out: &mut [f32]) {
    assert_eq!(block.len(), Q6_K_BLOCK_BYTES, "invalid Q6_K block size");
    assert_eq!(out.len(), Q6_K_BLOCK_ELEMS, "invalid Q6_K output size");

    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    for half in 0..2 {
        let ql_b = half * 64;
        let qh_b = half * 32;
        let sc_b = half * 8;
        let o_b = half * 128;

        for l in 0..32 {
            let is = l / 16;
            let ql_lo = ql[ql_b + l];
            let ql_hi = ql[ql_b + l + 32];
            let qh_byte = qh[qh_b + l];

            let q1 = i16::from((ql_lo & 0x0f) | ((qh_byte & 0x03) << 4)) - 32;
            let q2 = i16::from((ql_hi & 0x0f) | (((qh_byte >> 2) & 0x03) << 4)) - 32;
            let q3 = i16::from((ql_lo >> 4) | (((qh_byte >> 4) & 0x03) << 4)) - 32;
            let q4 = i16::from((ql_hi >> 4) | (((qh_byte >> 6) & 0x03) << 4)) - 32;

            out[o_b + l] = d * f32::from(scales[sc_b + is].cast_signed()) * f32::from(q1);
            out[o_b + l + 32] = d * f32::from(scales[sc_b + is + 2].cast_signed()) * f32::from(q2);
            out[o_b + l + 64] = d * f32::from(scales[sc_b + is + 4].cast_signed()) * f32::from(q3);
            out[o_b + l + 96] = d * f32::from(scales[sc_b + is + 6].cast_signed()) * f32::from(q4);
        }
    }
}

/// Computes the scalar dot product of one 210-byte `Q6_K` super-block with 256 `f32` activations.
#[must_use]
pub fn dot_q6_k_block(block: &[u8], x: &[f32]) -> f32 {
    assert_eq!(block.len(), Q6_K_BLOCK_BYTES, "invalid Q6_K block size");
    assert_eq!(x.len(), Q6_K_BLOCK_ELEMS, "invalid Q6_K input size");

    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    let mut sum = 0.0f32;
    for half in 0..2 {
        let ql_b = half * 64;
        let qh_b = half * 32;
        let sc_b = half * 8;
        let x_b = half * 128;

        for l in 0..32 {
            let is = l / 16;
            let ql_lo = ql[ql_b + l];
            let ql_hi = ql[ql_b + l + 32];
            let qh_byte = qh[qh_b + l];

            let q1 = f32::from(i16::from((ql_lo & 0x0f) | ((qh_byte & 0x03) << 4)) - 32);
            let q2 = f32::from(i16::from((ql_hi & 0x0f) | (((qh_byte >> 2) & 0x03) << 4)) - 32);
            let q3 = f32::from(i16::from((ql_lo >> 4) | (((qh_byte >> 4) & 0x03) << 4)) - 32);
            let q4 = f32::from(i16::from((ql_hi >> 4) | (((qh_byte >> 6) & 0x03) << 4)) - 32);

            let s0 = f32::from(scales[sc_b + is].cast_signed());
            let s2 = f32::from(scales[sc_b + is + 2].cast_signed());
            let s4 = f32::from(scales[sc_b + is + 4].cast_signed());
            let s6 = f32::from(scales[sc_b + is + 6].cast_signed());

            sum = (q1 * s0).mul_add(
                x[x_b + l],
                (q2 * s2).mul_add(
                    x[x_b + l + 32],
                    (q3 * s4).mul_add(x[x_b + l + 64], (q4 * s6).mul_add(x[x_b + l + 96], sum)),
                ),
            );
        }
    }
    sum * d
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_q6_k_row_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_and_si256, _mm256_castps256_ps128, _mm256_cvtepi32_ps,
        _mm256_cvtepu8_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_slli_epi32, _mm256_srli_epi32, _mm256_sub_epi32, _mm_add_ps, _mm_add_ss,
        _mm_cvtss_f32, _mm_loadl_epi64, _mm_movehdup_ps, _mm_movehl_ps,
    };

    let mask_0f = _mm256_set1_epi32(0x0f);
    let mask_03 = _mm256_set1_epi32(0x03);
    let bias_32 = _mm256_set1_epi32(32);
    let mut total = 0.0f32;

    for (block, x_chunk) in row
        .as_chunks::<Q6_K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<Q6_K_BLOCK_ELEMS>().0.iter())
    {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

        let mut acc = _mm256_setzero_ps();
        for half in 0..2 {
            let ql_b = half * 64;
            let qh_b = half * 32;
            let sc_b = half * 8;
            let x_b = half * 128;

            for c in 0..4 {
                let off = c * 8;
                let is = c / 2;
                let s0 = _mm256_set1_ps(f32::from(scales[sc_b + is].cast_signed()));
                let s2 = _mm256_set1_ps(f32::from(scales[sc_b + is + 2].cast_signed()));
                let s4 = _mm256_set1_ps(f32::from(scales[sc_b + is + 4].cast_signed()));
                let s6 = _mm256_set1_ps(f32::from(scales[sc_b + is + 6].cast_signed()));

                // SAFETY: `ql` has 128 bytes, `qh` has 64 bytes, `x_chunk` has 256 floats; all offsets stay strictly in bounds.
                let (ql_lo_8, ql_hi_8, qh_8, x0, x1, x2, x3) = unsafe {
                    (
                        _mm_loadl_epi64(ql.as_ptr().add(ql_b + off).cast()),
                        _mm_loadl_epi64(ql.as_ptr().add(ql_b + off + 32).cast()),
                        _mm_loadl_epi64(qh.as_ptr().add(qh_b + off).cast()),
                        _mm256_loadu_ps(x_chunk.as_ptr().add(x_b + off)),
                        _mm256_loadu_ps(x_chunk.as_ptr().add(x_b + off + 32)),
                        _mm256_loadu_ps(x_chunk.as_ptr().add(x_b + off + 64)),
                        _mm256_loadu_ps(x_chunk.as_ptr().add(x_b + off + 96)),
                    )
                };

                let ql_lo = _mm256_cvtepu8_epi32(ql_lo_8);
                let ql_hi = _mm256_cvtepu8_epi32(ql_hi_8);
                let qh_32 = _mm256_cvtepu8_epi32(qh_8);

                let q1 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(ql_lo, mask_0f),
                        _mm256_slli_epi32::<4>(_mm256_and_si256(qh_32, mask_03)),
                    ),
                    bias_32,
                );
                let q2 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(ql_hi, mask_0f),
                        _mm256_slli_epi32::<4>(_mm256_and_si256(
                            _mm256_srli_epi32::<2>(qh_32),
                            mask_03,
                        )),
                    ),
                    bias_32,
                );
                let q3 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_srli_epi32::<4>(ql_lo),
                        _mm256_slli_epi32::<4>(_mm256_and_si256(
                            _mm256_srli_epi32::<4>(qh_32),
                            mask_03,
                        )),
                    ),
                    bias_32,
                );
                let q4 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_srli_epi32::<4>(ql_hi),
                        _mm256_slli_epi32::<4>(_mm256_and_si256(
                            _mm256_srli_epi32::<6>(qh_32),
                            mask_03,
                        )),
                    ),
                    bias_32,
                );

                let mut blk = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q1), s0), x0);
                blk = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q2), s2), x1, blk);
                blk = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q3), s4), x2, blk);
                blk = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q4), s6), x3, blk);
                acc = _mm256_add_ps(acc, blk);
            }
        }

        let hi = _mm256_extractf128_ps::<1>(acc);
        let lo = _mm256_castps256_ps128(acc);
        let sum = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum);
        let sums = _mm_add_ps(sum, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2)).mul_add(d, total);
    }
    total
}

/// Computes the dot product of one quantized `Q6_K` matrix row with `x`.
#[must_use]
pub fn dot_q6_k_row(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: Runtime check above confirmed AVX2 and FMA support; `as_chunks` bounds all loads inside `dot_q6_k_row_avx2`.
            return unsafe { dot_q6_k_row_avx2(row, x) };
        }
    }
    let mut sum = 0.0f32;
    for (block, x_chunk) in row
        .as_chunks::<Q6_K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<Q6_K_BLOCK_ELEMS>().0.iter())
    {
        sum += dot_q6_k_block(block, x_chunk);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_k_dot_matches_dequant() {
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
            .map(|i| {
                let signed = i16::try_from(i % 11).unwrap_or(0) - 5;
                f32::from(signed) * 0.25
            })
            .collect();

        let mut deq = [0.0f32; Q6_K_BLOCK_ELEMS];
        dequantize_q6_k_block(&block, &mut deq);
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let scalar_dot = dot_q6_k_block(&block, &x);
        let row_dot = dot_q6_k_row(&block, &x);
        assert!((ref_dot - scalar_dot).abs() < 1e-3);
        assert!((ref_dot - row_dot).abs() < 1e-3);
    }
}
