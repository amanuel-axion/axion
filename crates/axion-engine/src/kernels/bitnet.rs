//! `BitNet` b1.58 zero-multiplication ternary kernel (`{-1, 0, +1}` packed 4 weights per byte).
//!
//! 2-bit encoding (LSB-first inside each byte):
//! - `0b00` -> `0`
//! - `0b01` -> `+1`
//! - `0b10` -> `-1`
//! - `0b11` -> `0` (reserved / treated as zero)

/// Pack ternary weights (`-1`, `0`, `+1`) into 2-bit codes (4 weights per `u8`).
pub fn pack_ternary(weights: &[i8]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(weights.len().div_ceil(4));
    for chunk in weights.chunks(4) {
        let mut byte = 0u8;
        for (i, &w) in chunk.iter().enumerate() {
            let code = match w {
                1 => 0b01u8,
                -1 => 0b10u8,
                _ => 0b00u8,
            };
            byte |= code << (i * 2);
        }
        packed.push(byte);
    }
    packed
}

/// Scalar zero-multiplication dot product between packed 2-bit ternary weights and `i8` activations.
pub fn dot_bitnet_i8_scalar(packed_w: &[u8], act: &[i8]) -> i32 {
    let mut acc = 0i32;
    let total = act.len().min(packed_w.len() * 4);
    for (idx, &a) in act.iter().take(total).enumerate() {
        let byte = packed_w[idx / 4];
        let code = (byte >> ((idx % 4) * 2)) & 0b11;
        let val = i32::from(a);
        if code == 0b01 {
            acc += val;
        } else if code == 0b10 {
            acc -= val;
        }
    }
    acc
}

/// Runtime-dispatched zero-multiplication `BitNet` b1.58 dot product.
pub fn dot_bitnet_i8(packed_w: &[u8], act: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check above guarantees AVX2 support on this CPU.
            return unsafe { dot_bitnet_i8_avx2(packed_w, act) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime check above guarantees NEON support on this ARM64 CPU.
            return unsafe { dot_bitnet_i8_neon(packed_w, act) };
        }
    }
    dot_bitnet_i8_scalar(packed_w, act)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
/// ARM NEON zero-multiplication dot product for 2-bit packed ternary weights and `i8` activations.
///
/// Processes 16 activations (4 packed weight bytes) per loop iteration using only shifts,
/// masks, byte compares, and integer add/sub instructions.
///
/// # Safety
/// Caller must ensure the current CPU supports ARM NEON.
pub unsafe fn dot_bitnet_i8_neon(packed_w: &[u8], act: &[i8]) -> i32 {
    use std::arch::aarch64::{
        vaddl_s8, vaddlvq_s16, vaddq_s16, vandq_s8, vceqq_s8, vdupq_n_s16, vdupq_n_s8,
        vget_high_s8, vget_low_s8, vld1q_s8, vreinterpretq_s8_u8, vsubl_s8,
    };

    let total = act.len().min(packed_w.len() * 4);
    let vec_len = total / 16 * 16;
    let one = vdupq_n_s8(1);
    let two = vdupq_n_s8(2);
    let mut acc_lo = vdupq_n_s16(0);
    let mut acc_hi = vdupq_n_s16(0);
    let mut total_acc = 0i32;
    let mut codes = [0i8; 16];
    let mut i = 0usize;
    let mut chunks = 0usize;

    while i < vec_len {
        let base_byte = i / 4;
        for b in 0..4 {
            let byte = packed_w[base_byte + b];
            codes[b * 4] = (byte & 0b11).cast_signed();
            codes[b * 4 + 1] = ((byte >> 2) & 0b11).cast_signed();
            codes[b * 4 + 2] = ((byte >> 4) & 0b11).cast_signed();
            codes[b * 4 + 3] = ((byte >> 6) & 0b11).cast_signed();
        }

        // SAFETY: `codes` holds 16 initialized bytes and `act[i..i+16]` is in bounds.
        unsafe {
            let c = vld1q_s8(codes.as_ptr());
            let a = vld1q_s8(act.as_ptr().add(i));
            let pos_mask = vreinterpretq_s8_u8(vceqq_s8(c, one));
            let neg_mask = vreinterpretq_s8_u8(vceqq_s8(c, two));
            let a_pos = vandq_s8(a, pos_mask);
            let a_neg = vandq_s8(a, neg_mask);

            let pos_lo = vaddl_s8(vget_low_s8(a_pos), vdup_n_s8_zero());
            let pos_hi = vaddl_s8(vget_high_s8(a_pos), vdup_n_s8_zero());
            let neg_lo = vsubl_s8(vdup_n_s8_zero(), vget_low_s8(a_neg));
            let neg_hi = vsubl_s8(vdup_n_s8_zero(), vget_high_s8(a_neg));

            acc_lo = vaddq_s16(acc_lo, vaddq_s16(pos_lo, neg_lo));
            acc_hi = vaddq_s16(acc_hi, vaddq_s16(pos_hi, neg_hi));
        }

        chunks += 1;
        // Flush before i16 overflow (max |a| = 128, 128 * 128 = 16384 < i16::MAX).
        if chunks == 128 {
            total_acc += vaddlvq_s16(vaddq_s16(acc_lo, acc_hi));
            acc_lo = vdupq_n_s16(0);
            acc_hi = vdupq_n_s16(0);
            chunks = 0;
        }
        i += 16;
    }

    if chunks > 0 {
        total_acc += vaddlvq_s16(vaddq_s16(acc_lo, acc_hi));
    }

    for (offset, &a) in act[vec_len..total].iter().enumerate() {
        let idx = vec_len + offset;
        let byte = packed_w[idx / 4];
        let code = (byte >> ((idx % 4) * 2)) & 0b11;
        let val = i32::from(a);
        if code == 0b01 {
            total_acc += val;
        } else if code == 0b10 {
            total_acc -= val;
        }
    }

    total_acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
/// Helper returning a zeroed 8-lane signed 8-bit NEON vector.
///
/// # Safety
/// Caller must ensure ARM NEON is available.
unsafe fn vdup_n_s8_zero() -> std::arch::aarch64::int8x8_t {
    std::arch::aarch64::vdup_n_s8(0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// AVX2 zero-multiplication dot product using only shifts, masks, compares, and add/sub.
///
/// Processes 32 activations (8 packed weight bytes) per loop iteration.
///
/// # Safety
/// Caller must ensure the current CPU supports AVX2.
pub unsafe fn dot_bitnet_i8_avx2(packed_w: &[u8], act: &[i8]) -> i32 {
    use std::arch::x86_64::{
        _mm256_add_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_cmpeq_epi8,
        _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi8,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };

    let total = act.len().min(packed_w.len() * 4);
    let vec_len = total / 32 * 32;
    let one = _mm256_set1_epi8(1);
    let two = _mm256_set1_epi8(2);
    let mut acc_lo = _mm256_setzero_si256();
    let mut acc_hi = _mm256_setzero_si256();

    let mut codes = [0u8; 32];
    let mut i = 0usize;
    let mut acc16_chunks = 0usize;

    let mut total_acc = 0i32;

    while i < vec_len {
        let base_byte = i / 4;
        for b in 0..8 {
            let byte = packed_w[base_byte + b];
            codes[b * 4] = byte & 0b11;
            codes[b * 4 + 1] = (byte >> 2) & 0b11;
            codes[b * 4 + 2] = (byte >> 4) & 0b11;
            codes[b * 4 + 3] = (byte >> 6) & 0b11;
        }

        // SAFETY: `codes` is a 32-byte initialized stack array and `act[i..i+32]` is in bounds.
        unsafe {
            let c = _mm256_loadu_si256(codes.as_ptr().cast());
            let a = _mm256_loadu_si256(act.as_ptr().add(i).cast());

            let pos_mask = _mm256_cmpeq_epi8(c, one);
            let neg_mask = _mm256_cmpeq_epi8(c, two);

            let a_pos = _mm256_and_si256(a, pos_mask);
            let a_neg = _mm256_and_si256(a, neg_mask);

            let a_pos_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<0>(a_pos));
            let a_pos_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(a_pos));
            let a_neg_lo = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<0>(a_neg));
            let a_neg_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(a_neg));

            acc_lo = _mm256_add_epi16(acc_lo, _mm256_sub_epi16(a_pos_lo, a_neg_lo));
            acc_hi = _mm256_add_epi16(acc_hi, _mm256_sub_epi16(a_pos_hi, a_neg_hi));
        }

        acc16_chunks += 1;
        // Flush 16-bit accumulators before overflow (max |a| = 128, 128 * 128 = 16384 < i16::MAX).
        if acc16_chunks == 128 {
            // SAFETY: `acc_lo` and `acc_hi` are valid AVX2 registers.
            let sum = _mm256_add_epi16(acc_lo, acc_hi);
            let mut lanes = [0i16; 16];
            // SAFETY: `lanes` is a 32-byte aligned/sized stack buffer.
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
            for v in lanes {
                total_acc += i32::from(v);
            }
            acc_lo = _mm256_setzero_si256();
            acc_hi = _mm256_setzero_si256();
            acc16_chunks = 0;
        }

        i += 32;
    }

    if acc16_chunks > 0 {
        let sum = _mm256_add_epi16(acc_lo, acc_hi);
        // SAFETY: AVX2 is guaranteed by the caller contract of `dot_bitnet_i8_avx2`.
        let sum_lo = unsafe { sum_i16_lanes(sum) };
        let _ = _mm256_add_epi32;
        total_acc += sum_lo;
    }

    // Scalar tail for lengths not divisible by 32.
    for (offset, &a) in act[vec_len..total].iter().enumerate() {
        let idx = vec_len + offset;
        let byte = packed_w[idx / 4];
        let code = (byte >> ((idx % 4) * 2)) & 0b11;
        let val = i32::from(a);
        if code == 0b01 {
            total_acc += val;
        } else if code == 0b10 {
            total_acc -= val;
        }
    }

    total_acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// Reduce 16 packed `i16` lanes in an AVX2 register to a scalar `i32` sum.
///
/// # Safety
/// Caller must ensure the current CPU supports AVX2.
unsafe fn sum_i16_lanes(v: std::arch::x86_64::__m256i) -> i32 {
    let mut lanes = [0i16; 16];
    // SAFETY: `lanes` is 16 * 2 = 32 bytes, matching the AVX2 register width.
    unsafe { std::arch::x86_64::_mm256_storeu_si256(lanes.as_mut_ptr().cast(), v) };
    lanes.iter().map(|&x| i32::from(x)).sum()
}

#[cfg(test)]
mod tests {
    use super::{dot_bitnet_i8, dot_bitnet_i8_scalar, pack_ternary};

    #[test]
    fn pack_and_dot_basic_patterns() {
        let weights = vec![1i8, -1, 0, 1, -1, -1, 1, 0];
        let act = vec![10i8, 20, 30, 40, 5, -5, 7, 100];
        let packed = pack_ternary(&weights);
        // 10 - 20 + 0 + 40 - 5 + 5 + 7 + 0 = 37
        assert_eq!(dot_bitnet_i8_scalar(&packed, &act), 37);
        assert_eq!(dot_bitnet_i8(&packed, &act), 37);
    }

    #[test]
    fn avx2_matches_scalar_on_256_and_odd_tail() {
        for len in [256usize, 275, 512, 1024] {
            let weights: Vec<i8> = (0..len)
                .map(|i| match i % 3 {
                    0 => 1,
                    1 => -1,
                    _ => 0,
                })
                .collect();
            let act: Vec<i8> = (0..len)
                .map(|i| (i16::from(((i * 37 + 13) % 255) as u8) - 127) as i8)
                .collect();
            let packed = pack_ternary(&weights);
            assert_eq!(
                dot_bitnet_i8(&packed, &act),
                dot_bitnet_i8_scalar(&packed, &act)
            );
        }
    }

    #[test]
    fn handles_min_i8_without_overflow() {
        let weights = vec![-1i8; 256];
        let act = vec![i8::MIN; 256];
        let packed = pack_ternary(&weights);
        assert_eq!(dot_bitnet_i8(&packed, &act), 256 * 128);
        assert_eq!(dot_bitnet_i8_scalar(&packed, &act), 256 * 128);
    }
}

/// Number of ternary weights per GGML `TQ2_0` block.
pub const TQ2_0_BLOCK_ELEMS: usize = 256;
/// Byte size of one GGML `TQ2_0` block (`64` packed bytes + `2`-byte `f16` scale `d`).
pub const TQ2_0_BLOCK_BYTES: usize = 66;

/// Dequantize a single 66-byte GGML `TQ2_0` block into 256 `f32` weights.
///
/// Each 2-bit code maps `(q & 0b11) - 1` (`0 -> -1`, `1 -> 0`, `2 -> +1`, `3 -> +2`),
/// scaled by the block's trailing IEEE-754 `f16` delta `d`.
pub fn dequantize_tq2_0_block(block: &[u8], out: &mut [f32; TQ2_0_BLOCK_ELEMS]) {
    let qs = &block[..64];
    let d_bits = u16::from_le_bytes([block[64], block[65]]);
    let d = crate::kernels::q8_0::f16_to_f32(d_bits);
    for half in 0..2 {
        let qs_half = &qs[half * 32..half * 32 + 32];
        let out_half = &mut out[half * 128..half * 128 + 128];
        for (l, &byte) in qs_half.iter().enumerate() {
            let q0 = i8::try_from(byte & 0b11).unwrap_or(1) - 1;
            let q1 = i8::try_from((byte >> 2) & 0b11).unwrap_or(1) - 1;
            let q2 = i8::try_from((byte >> 4) & 0b11).unwrap_or(1) - 1;
            let q3 = i8::try_from((byte >> 6) & 0b11).unwrap_or(1) - 1;
            out_half[l] = f32::from(q0) * d;
            out_half[l + 32] = f32::from(q1) * d;
            out_half[l + 64] = f32::from(q2) * d;
            out_half[l + 96] = f32::from(q3) * d;
        }
    }
}

/// Compute dot product of a `TQ2_0`-quantized weight row against an `f32` activation vector.
///
/// Accumulates with add/sub per block (no weight multiplication), applying the `f16` block
/// scale `d` once per 256-element block.
fn dot_tq2_0_row_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let n_blocks = (x.len() / TQ2_0_BLOCK_ELEMS).min(row_bytes.len() / TQ2_0_BLOCK_BYTES);
    let mut total = 0.0f32;

    for b in 0..n_blocks {
        let block = &row_bytes[b * TQ2_0_BLOCK_BYTES..(b + 1) * TQ2_0_BLOCK_BYTES];
        let qs = &block[..64];
        let d_bits = u16::from_le_bytes([block[64], block[65]]);
        let d = crate::kernels::q8_0::f16_to_f32(d_bits);
        let xb = &x[b * TQ2_0_BLOCK_ELEMS..(b + 1) * TQ2_0_BLOCK_ELEMS];

        let mut block_acc = 0.0f32;
        for half in 0..2 {
            let qs_half = &qs[half * 32..half * 32 + 32];
            let xh = &xb[half * 128..half * 128 + 128];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for (l, &byte) in qs_half.iter().enumerate() {
                s0 = f32::mul_add(f32::from(i8::try_from(byte & 0b11).unwrap_or(1) - 1), xh[l], s0);
                s1 = f32::mul_add(f32::from(i8::try_from((byte >> 2) & 0b11).unwrap_or(1) - 1), xh[l + 32], s1);
                s2 = f32::mul_add(f32::from(i8::try_from((byte >> 4) & 0b11).unwrap_or(1) - 1), xh[l + 64], s2);
                s3 = f32::mul_add(f32::from(i8::try_from((byte >> 6) & 0b11).unwrap_or(1) - 1), xh[l + 96], s3);
            }
            block_acc += (s0 + s1) + (s2 + s3);
        }
        total = block_acc.mul_add(d, total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_tq2_0_row_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_and_si256, _mm256_castps256_ps128, _mm256_cvtepi32_ps,
        _mm256_cvtepu8_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_set1_epi32, _mm256_setzero_ps, _mm256_srli_epi32, _mm256_sub_epi32,
        _mm_add_ps, _mm_cvtss_f32, _mm_loadl_epi64, _mm_movehl_ps, _mm_shuffle_ps,
    };
    let n_blocks = (x.len() / TQ2_0_BLOCK_ELEMS).min(row_bytes.len() / TQ2_0_BLOCK_BYTES);
    let mask3 = _mm256_set1_epi32(0b11);
    let one = _mm256_set1_epi32(1);
    let mut total = 0.0f32;

    for b in 0..n_blocks {
        let block = &row_bytes[b * TQ2_0_BLOCK_BYTES..(b + 1) * TQ2_0_BLOCK_BYTES];
        let d_bits = u16::from_le_bytes([block[64], block[65]]);
        let d = crate::kernels::q8_0::f16_to_f32(d_bits);
        let xb = &x[b * TQ2_0_BLOCK_ELEMS..(b + 1) * TQ2_0_BLOCK_ELEMS];

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for half in 0..2 {
            let qs_base = half * 32;
            let x_base = half * 128;
            for chunk in 0..4 {
                let l = chunk * 8;
                // SAFETY: qs_base + l + 8 <= 64 <= block.len(); x_base + l + 96 + 8 <= 256 <= xb.len().
                let (q8, x0, x1, x2, x3) = unsafe {
                    let xp = xb.as_ptr().add(x_base + l);
                    (
                        _mm_loadl_epi64(block.as_ptr().add(qs_base + l).cast()),
                        _mm256_loadu_ps(xp),
                        _mm256_loadu_ps(xp.add(32)),
                        _mm256_loadu_ps(xp.add(64)),
                        _mm256_loadu_ps(xp.add(96)),
                    )
                };
                let q32 = _mm256_cvtepu8_epi32(q8);
                let w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(q32, mask3), one));
                let w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srli_epi32::<2>(q32), mask3),
                    one,
                ));
                let w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srli_epi32::<4>(q32), mask3),
                    one,
                ));
                let w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srli_epi32::<6>(q32), mask3),
                    one,
                ));
                acc0 = _mm256_fmadd_ps(w0, x0, acc0);
                acc1 = _mm256_fmadd_ps(w1, x1, acc1);
                acc2 = _mm256_fmadd_ps(w2, x2, acc2);
                acc3 = _mm256_fmadd_ps(w3, x3, acc3);
            }
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let hi = _mm256_extractf128_ps::<1>(acc);
        let lo = _mm256_castps256_ps128(acc);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ps(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        total = _mm_cvtss_f32(s1).mul_add(d, total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_m256i_tq2_avx2(p32: std::arch::x86_64::__m256i) -> i32 {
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
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn dot_tq2_0_q8_row_avx2(
    row_bytes: &[u8],
    y_blocks: &[crate::kernels::q8_act::Q8ActBlock],
) -> f32 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_set1_epi8, _mm256_srli_epi16,
    };
    let mask3 = _mm256_set1_epi8(0b11);
    let ones = _mm256_set1_epi16(1);
    let blocks_per_super = TQ2_0_BLOCK_ELEMS / crate::kernels::q8_act::Q8_ACT_BLOCK;
    let mut total = 0.0f32;

    for (block, y_sup) in row_bytes
        .as_chunks::<TQ2_0_BLOCK_BYTES>().0.iter()
        .zip(y_blocks.chunks_exact(blocks_per_super))
    {
        let d_bits = u16::from_le_bytes([block[64], block[65]]);
        let d = crate::kernels::q8_0::f16_to_f32(d_bits);
        let mut block_acc = 0.0f32;

        for half in 0..2 {
            let yb = half * 4;
            // SAFETY: `block[half*32..(half+1)*32]` and each `y_sup[yb + k].qs` are 32 bytes in bounds.
            let dots = unsafe {
                let qv = _mm256_loadu_si256(block.as_ptr().add(half * 32).cast());
                let u0 = _mm256_and_si256(qv, mask3);
                let u1 = _mm256_and_si256(_mm256_srli_epi16::<2>(qv), mask3);
                let u2 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask3);
                let u3 = _mm256_and_si256(_mm256_srli_epi16::<6>(qv), mask3);

                let vy0 = _mm256_loadu_si256(y_sup[yb].qs.as_ptr().cast());
                let vy1 = _mm256_loadu_si256(y_sup[yb + 1].qs.as_ptr().cast());
                let vy2 = _mm256_loadu_si256(y_sup[yb + 2].qs.as_ptr().cast());
                let vy3 = _mm256_loadu_si256(y_sup[yb + 3].qs.as_ptr().cast());

                [
                    hsum_m256i_tq2_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, vy0), ones)),
                    hsum_m256i_tq2_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, vy1), ones)),
                    hsum_m256i_tq2_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(u2, vy2), ones)),
                    hsum_m256i_tq2_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(u3, vy3), ones)),
                ]
            };

            for (k, dot_k) in dots.into_iter().enumerate() {
                let y = &y_sup[yb + k];
                #[allow(clippy::cast_precision_loss)]
                {
                    block_acc = y.d.mul_add((dot_k - y.bsum) as f32, block_acc);
                }
            }
        }
        total = block_acc.mul_add(d, total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matmul_tq2_0_q8_rows_avx2(
    data: &[u8],
    y_blocks: &[crate::kernels::q8_act::Q8ActBlock],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        // SAFETY: Caller verified AVX2+FMA support.
        *dst = unsafe { dot_tq2_0_q8_row_avx2(row, y_blocks) };
    }
}

/// Multiplies a contiguous slice of `TQ2_0` rows by quantized `Q8` activations.
pub fn matmul_tq2_0_q8_rows(
    data: &[u8],
    y_blocks: &[crate::kernels::q8_act::Q8ActBlock],
    x_fallback: &[f32],
    out: &mut [f32],
    start_row: usize,
    row_bytes: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check above confirmed AVX2 and FMA support.
        unsafe {
            matmul_tq2_0_q8_rows_avx2(data, y_blocks, out, start_row, row_bytes);
        }
        return;
    }
    let _ = y_blocks;
    for (offset, dst) in out.iter_mut().enumerate() {
        let r = start_row + offset;
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        *dst = dot_tq2_0_row(row, x_fallback);
    }
}

pub fn dot_tq2_0_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: runtime feature check verified AVX2 and FMA support.
        return unsafe { dot_tq2_0_row_avx2(row_bytes, x) };
    }
    dot_tq2_0_row_scalar(row_bytes, x)
}

#[cfg(test)]
mod tq2_0_tests {
    use super::{dequantize_tq2_0_block, dot_tq2_0_row, TQ2_0_BLOCK_BYTES, TQ2_0_BLOCK_ELEMS};
    use crate::gguf::types::GgmlType;

    #[test]
    fn ggml_type_tq_ids_round_trip() {
        assert_eq!(GgmlType::from_u32(34), GgmlType::Tq1_0);
        assert_eq!(GgmlType::Tq1_0.as_u32(), 34);
        assert_eq!(GgmlType::Tq1_0.name(), "TQ1_0");
        assert_eq!(GgmlType::from_u32(35), GgmlType::Tq2_0);
        assert_eq!(GgmlType::Tq2_0.as_u32(), 35);
        assert_eq!(GgmlType::Tq2_0.name(), "TQ2_0");
    }

    #[test]
    fn dot_tq2_0_row_matches_dequant_dot() {
        let n_blocks = 3usize;
        let mut raw = Vec::with_capacity(n_blocks * TQ2_0_BLOCK_BYTES);
        // f16 0.5 = 0x3800
        let d_bits: [u8; 2] = 0x3800u16.to_le_bytes();
        for b in 0..n_blocks {
            for j in 0..64usize {
                let q0 = ((b + j) % 3) as u8;
                let q1 = ((b + j + 1) % 3) as u8;
                let q2 = ((b + j + 2) % 3) as u8;
                let q3 = ((j * 3) % 3) as u8;
                raw.push(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
            }
            raw.extend_from_slice(&d_bits);
        }

        let x: Vec<f32> = (0..n_blocks * TQ2_0_BLOCK_ELEMS)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.25)
            .collect();

        let fast = dot_tq2_0_row(&raw, &x);
        let mut ref_sum = 0.0f32;
        let mut deq = [0.0f32; TQ2_0_BLOCK_ELEMS];
        for b in 0..n_blocks {
            dequantize_tq2_0_block(
                &raw[b * TQ2_0_BLOCK_BYTES..(b + 1) * TQ2_0_BLOCK_BYTES],
                &mut deq,
            );
            for (w, &xv) in deq
                .iter()
                .zip(&x[b * TQ2_0_BLOCK_ELEMS..(b + 1) * TQ2_0_BLOCK_ELEMS])
            {
                ref_sum += w * xv;
            }
        }
        assert!((fast - ref_sum).abs() < 1e-4, "fast={fast} ref={ref_sum}");

        let mut y = Vec::new();
        crate::kernels::q8_act::quantize_activations(&x, &mut y);
        let mut q8_out = [0.0f32; 1];
        super::matmul_tq2_0_q8_rows(&raw, &y, &x, &mut q8_out, 0, raw.len());
        let rel = (q8_out[0] - ref_sum).abs() / ref_sum.abs().max(1.0);
        assert!(rel < 0.03, "q8={} ref={ref_sum} rel={rel}", q8_out[0]);
    }
}
