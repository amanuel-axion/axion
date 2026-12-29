//! Pillar 3A: Computer Architecture & Bare-Metal Internals.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Provides IEEE 754
//! inspection, 64-byte cache-line/false-sharing checks, struct padding calculation,
//! roofline modeling, and Amdahl/Little scaling laws.

/// Standard `x86_64`/`ARM64` L1 cache-line size in bytes.
pub const CACHE_LINE_BYTES: usize = 64;

/// Classification of an IEEE 754 floating-point value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatClass {
    Zero,
    Normal,
    Subnormal,
    Infinite,
    NaN,
}

/// Decoded IEEE 754 floating-point fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatParts {
    pub sign: bool,
    pub exponent_raw: u32,
    pub exponent_unbiased: i32,
    pub mantissa: u32,
    pub class: FloatClass,
}

/// Inspect the exact IEEE 754 bit fields of an `f32`.
#[must_use]
pub const fn inspect_f32(val: f32) -> FloatParts {
    let bits = val.to_bits();
    let sign = (bits >> 31) != 0;
    let exponent_raw = (bits >> 23) & 0xFF;
    let mantissa = bits & 0x007F_FFFF;
    let class = if exponent_raw == 0xFF {
        if mantissa == 0 {
            FloatClass::Infinite
        } else {
            FloatClass::NaN
        }
    } else if exponent_raw == 0 {
        if mantissa == 0 {
            FloatClass::Zero
        } else {
            FloatClass::Subnormal
        }
    } else {
        FloatClass::Normal
    };
    #[allow(clippy::cast_possible_wrap)]
    let exponent_unbiased = if exponent_raw == 0 {
        -126
    } else {
        (exponent_raw as i32) - 127
    };
    FloatParts {
        sign,
        exponent_raw,
        exponent_unbiased,
        mantissa,
        class,
    }
}

/// Convert `f32` to `BF16` bits using round-to-nearest-even.
#[must_use]
pub const fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32.wrapping_add(lsb);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Expand `BF16` bits back to an exact `f32`.
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round `value` up to the next multiple of a power-of-two `alignment`.
#[must_use]
pub const fn align_up(value: usize, alignment: usize) -> Option<usize> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    let mask = alignment - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Count how many 64-byte cache lines a span `[addr, addr + size)` touches.
#[must_use]
pub const fn cache_lines_spanned(addr: usize, size: usize) -> usize {
    if size == 0 {
        return 0;
    }
    let start_line = addr / CACHE_LINE_BYTES;
    let end_addr = match addr.checked_add(size - 1) {
        Some(v) => v,
        None => usize::MAX,
    };
    let end_line = end_addr / CACHE_LINE_BYTES;
    end_line - start_line + 1
}

/// Return `true` if two memory ranges share at least one 64-byte cache line (false-sharing risk).
#[must_use]
pub const fn shares_cache_line(addr_a: usize, size_a: usize, addr_b: usize, size_b: usize) -> bool {
    if size_a == 0 || size_b == 0 {
        return false;
    }
    let a_start = addr_a / CACHE_LINE_BYTES;
    let a_end = match addr_a.checked_add(size_a - 1) {
        Some(v) => v / CACHE_LINE_BYTES,
        None => usize::MAX / CACHE_LINE_BYTES,
    };
    let b_start = addr_b / CACHE_LINE_BYTES;
    let b_end = match addr_b.checked_add(size_b - 1) {
        Some(v) => v / CACHE_LINE_BYTES,
        None => usize::MAX / CACHE_LINE_BYTES,
    };
    a_start <= b_end && b_start <= a_end
}

/// Computed layout for a single C-ABI struct field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldLayout {
    pub name: String,
    pub offset: usize,
    pub size: usize,
    pub align: usize,
    pub padding_before: usize,
}

/// Computed C-ABI struct layout including trailing padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructLayout {
    pub fields: Vec<FieldLayout>,
    pub total_size: usize,
    pub struct_align: usize,
    pub data_bytes: usize,
    pub padding_bytes: usize,
}

/// Compute exact C-ABI field offsets and padding waste for `(name, size, align)` tuples.
#[must_use]
pub fn compute_struct_layout(fields: &[(&str, usize, usize)]) -> Option<StructLayout> {
    let mut offset = 0usize;
    let mut max_align = 1usize;
    let mut data_bytes = 0usize;
    let mut out = Vec::with_capacity(fields.len());

    for &(name, size, align) in fields {
        let aligned = align_up(offset, align)?;
        let padding_before = aligned - offset;
        offset = aligned.checked_add(size)?;
        data_bytes = data_bytes.checked_add(size)?;
        if align > max_align {
            max_align = align;
        }
        out.push(FieldLayout {
            name: name.to_string(),
            offset: aligned,
            size,
            align,
            padding_before,
        });
    }

    let total_size = align_up(offset, max_align)?;
    let padding_bytes = total_size.saturating_sub(data_bytes);
    Some(StructLayout {
        fields: out,
        total_size,
        struct_align: max_align,
        data_bytes,
        padding_bytes,
    })
}

/// Bottleneck classification from the Roofline model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bottleneck {
    /// Limited by memory bandwidth (typical for single-token LLM decode).
    MemoryBound,
    /// Limited by peak arithmetic throughput (typical for large-batch prefill).
    ComputeBound,
}

/// Output of a Roofline performance analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RooflineReport {
    pub arithmetic_intensity_flops_per_byte: f64,
    pub ridge_point_flops_per_byte: f64,
    pub attainable_gflops: f64,
    pub min_time_ns: f64,
    pub bottleneck: Bottleneck,
}

/// Analyze a kernel using the Roofline model.
///
/// Returns `None` if `bytes <= 0`, `peak_gflops <= 0`, or `bandwidth_gb_s <= 0`.
#[must_use]
pub fn roofline_analyze(
    flops: f64,
    bytes: f64,
    peak_gflops: f64,
    bandwidth_gb_s: f64,
) -> Option<RooflineReport> {
    if flops < 0.0 || bytes <= 0.0 || peak_gflops <= 0.0 || bandwidth_gb_s <= 0.0 {
        return None;
    }
    let ai = flops / bytes;
    let ridge = peak_gflops / bandwidth_gb_s;
    let mem_cap = ai * bandwidth_gb_s;
    let (attainable, bottleneck) = if mem_cap < peak_gflops {
        (mem_cap, Bottleneck::MemoryBound)
    } else {
        (peak_gflops, Bottleneck::ComputeBound)
    };
    // flops / (attainable * 1e9) seconds -> * 1e9 ns = flops / attainable
    let min_time_ns = if attainable > 0.0 {
        flops / attainable
    } else {
        0.0
    };
    Some(RooflineReport {
        arithmetic_intensity_flops_per_byte: ai,
        ridge_point_flops_per_byte: ridge,
        attainable_gflops: attainable,
        min_time_ns,
        bottleneck,
    })
}

/// Typical desktop/laptop memory hierarchy tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    Register,
    L1Cache,
    L2Cache,
    L3Cache,
    Dram,
    NvmeSsd,
}

impl MemoryTier {
    /// Order-of-magnitude access latency in nanoseconds on modern `x86_64` CPUs.
    #[must_use]
    pub const fn typical_latency_ns(self) -> f64 {
        match self {
            Self::Register => 0.3,
            Self::L1Cache => 1.0,
            Self::L2Cache => 4.0,
            Self::L3Cache => 15.0,
            Self::Dram => 80.0,
            Self::NvmeSsd => 100_000.0,
        }
    }
}

/// Theoretical maximum speedup under Amdahl's Law.
#[must_use]
pub fn amdahl_speedup(parallel_fraction: f64, cores: usize) -> Option<f64> {
    if !(0.0..=1.0).contains(&parallel_fraction) || cores == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let denom = (1.0 - parallel_fraction) + (parallel_fraction / (cores as f64));
    Some(1.0 / denom)
}

/// Little's Law: average in-flight items `L = λ · W`.
#[must_use]
pub fn littles_law_concurrency(arrival_rate_per_s: f64, avg_latency_s: f64) -> Option<f64> {
    if arrival_rate_per_s < 0.0 || avg_latency_s < 0.0 {
        return None;
    }
    Some(arrival_rate_per_s * avg_latency_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee754_and_bf16_round_trip() {
        let p = inspect_f32(-6.5);
        assert!(p.sign);
        assert_eq!(p.exponent_unbiased, 2);
        assert_eq!(p.class, FloatClass::Normal);

        let bf = f32_to_bf16_bits(1.5);
        assert!((bf16_bits_to_f32(bf) - 1.5).abs() < 1e-6);
    }

    #[test]
    fn cache_lines_and_false_sharing() {
        assert_eq!(align_up(1, 64), Some(64));
        assert_eq!(align_up(64, 64), Some(64));
        assert_eq!(align_up(10, 3), None);
        assert_eq!(cache_lines_spanned(60, 8), 2);
        assert!(shares_cache_line(0, 8, 56, 8));
        assert!(!shares_cache_line(0, 8, 64, 8));
    }

    #[test]
    fn struct_padding_calculation() {
        // { u8, u64, u8 } -> 1 + 7 pad + 8 + 1 + 7 pad = 24 bytes (14 wasted)
        let layout = compute_struct_layout(&[("a", 1, 1), ("b", 8, 8), ("c", 1, 1)]);
        assert!(matches!(
            layout,
            Some(l) if l.total_size == 24 && l.padding_bytes == 14 && l.struct_align == 8
        ));
    }

    #[test]
    fn roofline_and_scaling_laws() {
        // LLM decode: ~1 FLOP/byte on 50 GB/s DRAM vs 200 GFLOP/s CPU -> MemoryBound.
        let r = roofline_analyze(2e9, 2e9, 200.0, 50.0);
        assert!(matches!(
            r,
            Some(rep) if rep.bottleneck == Bottleneck::MemoryBound
                && (rep.attainable_gflops - 50.0).abs() < 1e-9
        ));

        // 90% parallel on 6 cores -> 1 / (0.1 + 0.15) = 4.0x.
        let sp = amdahl_speedup(0.9, 6);
        assert!(matches!(sp, Some(s) if (s - 4.0).abs() < 1e-9));

        assert_eq!(littles_law_concurrency(100.0, 0.2), Some(20.0));
        assert!(MemoryTier::Register.typical_latency_ns() < MemoryTier::Dram.typical_latency_ns());
    }
}
