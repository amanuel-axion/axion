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

/// Computes the dot product of one 144-byte `Q4_K` super-block with 256 `f32` activations.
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

/// Computes the dot product of one quantized `Q4_K` matrix row with `x`.
#[must_use]
pub fn dot_q4_k_row(row: &[u8], x: &[f32]) -> f32 {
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
        // d = 1.0 (0x3c00), dmin = 0.5 (0x3800)
        block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        // scales[0..8] set to small values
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
        let fast_dot = dot_q4_k_block(&block, &x);
        assert!((ref_dot - fast_dot).abs() < 1e-3);
    }
}
