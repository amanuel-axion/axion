pub mod bitnet;
pub mod q4_k;
pub mod q6_k;
pub mod q8_0;
pub mod q8_act;

/// Converts an IEEE-754 binary16 (`f16`) bit pattern into `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^sign * frac * 2^-24
        let val = f32::from(frac) * (1.0f32 / 16_777_216.0f32);
        return if sign == 0 { val } else { -val };
    }
    if exp == 31 {
        // Inf or NaN
        return f32::from_bits(sign | 0x7f80_0000 | (u32::from(frac) << 13));
    }
    // Normal: bias shifts from 15 to 127 (+112)
    f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (u32::from(frac) << 13))
}
