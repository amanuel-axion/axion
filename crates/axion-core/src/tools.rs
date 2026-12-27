//! Unified deterministic tool dispatcher bridging LLM outputs to Pillars 1–4.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

use crate::arch::{amdahl_speedup, compute_struct_layout, f32_to_bf16_bits, inspect_f32, roofline_analyze};
use crate::binary::crc32_ieee;
use crate::calculus_prob::bayes_update;
use crate::linalg::cosine_similarity;
use crate::math_verify::{eval_expr, extract_simple_equation, is_prime, solve_linear_equation};
use crate::physics_sim::{
    landauer_limit_j, simulate_cpu_thermal, wavelength_m, ThermalConfig,
};
use crate::systems::{contains_secret_pattern, joules_per_token, roi_ratio, sla_error_budget_s};
use crate::units::{cmos_dynamic_power, speed_of_light_latency_s, SPEED_OF_LIGHT_M_S};

/// Extract the inner command of a `<tool>...</tool>` tag, if present.
#[must_use]
pub fn extract_tool_call(text: &str) -> Option<&str> {
    let start_tag = "<tool>";
    let end_tag = "</tool>";
    let start = text.find(start_tag)? + start_tag.len();
    let rest = text.get(start..)?;
    let end = rest.find(end_tag)?;
    let inner = rest.get(..end)?.trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner)
    }
}

/// Dispatch a deterministic first-principles tool command across Pillars 1–4.
///
/// # Errors
/// Returns a concise human-readable error string on unknown commands or bad arguments.
pub fn dispatch_tool(call: &str) -> Result<String, String> {
    let trimmed = call.trim();
    let (cmd, rest) = trimmed
        .split_once(char::is_whitespace)
        .map_or((trimmed, ""), |(c, r)| (c, r.trim()));
    let cmd_low = cmd.to_ascii_lowercase();

    match cmd_low.as_str() {
        "help" | "list" => Ok(
            "tools: eval | solve | prime | bayes | cosine | cmos | latency | thermal | wavelength | landauer | ieee | padding | roofline | amdahl | crc32 | sla | jpt | roi | secret"
                .to_string(),
        ),
        // Pillar 1: Math
        "eval" => {
            if rest.is_empty() {
                return Err("usage: eval <expr>".to_string());
            }
            let val = eval_expr(rest).map_err(|e| e.to_string())?;
            Ok(format!("[eval] {rest} = {val}"))
        }
        "solve" => {
            let (eq, var) = extract_simple_equation(rest)
                .ok_or_else(|| "usage: solve <lhs = rhs> (single variable)".to_string())?;
            let root = solve_linear_equation(&eq, &var).map_err(|e| e.to_string())?;
            Ok(format!("[solve] {eq} -> {var} = {root}"))
        }
        "prime" => {
            let n: u64 = rest
                .parse()
                .map_err(|_| "usage: prime <unsigned_int>".to_string())?;
            Ok(format!("[prime] {n} -> {}", is_prime(n)))
        }
        "bayes" => {
            let nums = parse_f64_args(rest, 3, "usage: bayes <prior> <sens> <fpr>")?;
            let post = bayes_update(nums[0], nums[1], nums[2]).map_err(|e| e.to_string())?;
            Ok(format!("[bayes] P(H|E) = {post:.6} ({:.2}%)", post * 100.0))
        }
        "cosine" => {
            let mut parts = rest.split_whitespace();
            let a_s = parts.next().ok_or("usage: cosine <a,b,c> <d,e,f>")?;
            let b_s = parts.next().ok_or("usage: cosine <a,b,c> <d,e,f>")?;
            let vec_a = parse_csv_f64(a_s)?;
            let vec_b = parse_csv_f64(b_s)?;
            let sim = cosine_similarity(&vec_a, &vec_b).map_err(|e| e.to_string())?;
            Ok(format!("[cosine] {sim:.6}"))
        }
        // Pillar 2: Physics & Hardware Laws
        "cmos" => {
            let nums = parse_f64_args(rest, 3, "usage: cmos <C_farads> <voltage_v> <freq_hz>")?;
            let p = cmos_dynamic_power(nums[0], nums[1], nums[2]);
            Ok(format!("[cmos] P = {p}"))
        }
        "latency" => {
            let nums = parse_f64_args(rest, 1, "usage: latency <distance_m>")?;
            let t = speed_of_light_latency_s(nums[0]).map_err(|e| e.to_string())?;
            Ok(format!("[latency] min = {t} ({:.3} ns)", t.value * 1e9))
        }
        "thermal" => {
            let nums = parse_f64_args(
                rest,
                6,
                "usage: thermal <power_w> <r_th> <c_th> <ambient_c> <throttle_c> <duration_s>",
            )?;
            let trace = simulate_cpu_thermal(ThermalConfig {
                power_w: nums[0],
                thermal_resistance_k_per_w: nums[1],
                thermal_capacitance_j_per_k: nums[2],
                ambient_c: nums[3],
                initial_c: nums[3],
                throttle_c: nums[4],
                duration_s: nums[5],
                dt_s: 0.25,
            })
            .map_err(|e| e.to_string())?;
            Ok(format!(
                "[thermal] final={:.2}C steady={:.2}C throttled={} t_throttle={:?}",
                trace.final_temp_c,
                trace.steady_state_temp_c,
                trace.throttled,
                trace.time_to_throttle_s
            ))
        }
        "wavelength" => {
            let nums = parse_f64_args(rest, 1, "usage: wavelength <freq_hz>")?;
            let wl = wavelength_m(SPEED_OF_LIGHT_M_S, nums[0]).map_err(|e| e.to_string())?;
            Ok(format!("[wavelength] {wl}"))
        }
        "landauer" => {
            let nums = parse_f64_args(rest, 1, "usage: landauer <temp_k>")?;
            let e = landauer_limit_j(nums[0]).map_err(|e| e.to_string())?;
            Ok(format!("[landauer] {:.4e} [{}]/bit", e.value, e.dim))
        }
        // Pillar 3: Computer Architecture & Bare Metal
        "ieee" => {
            let v: f32 = rest.parse().map_err(|_| "usage: ieee <f32>".to_string())?;
            let parts = inspect_f32(v);
            let bf16 = f32_to_bf16_bits(v);
            Ok(format!(
                "[ieee] {v}: sign={} exp={} mant=0x{:06x} class={:?} bf16=0x{bf16:04x}",
                u8::from(parts.sign),
                parts.exponent_unbiased,
                parts.mantissa,
                parts.class
            ))
        }
        "padding" => {
            if rest.is_empty() {
                return Err("usage: padding <name:size:align,...>".to_string());
            }
            let mut fields: Vec<(&str, usize, usize)> = Vec::new();
            for item in rest.split(',') {
                let mut segs = item.trim().split(':');
                let name = segs.next().ok_or("bad field format")?;
                let sz: usize = segs
                    .next()
                    .ok_or("missing size")?
                    .parse()
                    .map_err(|_| "invalid size")?;
                let al: usize = segs
                    .next()
                    .ok_or("missing align")?
                    .parse()
                    .map_err(|_| "invalid align")?;
                fields.push((name, sz, al));
            }
            let layout = compute_struct_layout(&fields).ok_or("invalid alignment or overflow")?;
            Ok(format!(
                "[padding] size={}B align={}B data={}B wasted={}B",
                layout.total_size, layout.struct_align, layout.data_bytes, layout.padding_bytes
            ))
        }
        "roofline" => {
            let nums = parse_f64_args(
                rest,
                4,
                "usage: roofline <flops> <bytes> <peak_gflops> <bw_gb_s>",
            )?;
            let rep = roofline_analyze(nums[0], nums[1], nums[2], nums[3])
                .ok_or("invalid roofline parameters")?;
            Ok(format!(
                "[roofline] AI={:.2} FLOP/B ridge={:.2} {:?} attainable={:.2} GFLOP/s min_t={:.2} ns",
                rep.arithmetic_intensity_flops_per_byte,
                rep.ridge_point_flops_per_byte,
                rep.bottleneck,
                rep.attainable_gflops,
                rep.min_time_ns
            ))
        }
        "amdahl" => {
            let nums = parse_f64_args(rest, 2, "usage: amdahl <parallel_frac> <cores>")?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let cores = nums[1].round() as usize;
            let sp = amdahl_speedup(nums[0], cores).ok_or("invalid amdahl params")?;
            Ok(format!("[amdahl] max speedup = {sp:.3}x on {cores} cores"))
        }
        "crc32" => {
            let crc = crc32_ieee(rest.as_bytes());
            Ok(format!("[crc32] 0x{crc:08X}"))
        }
        // Pillar 4: Real-World Systems & Security
        "sla" => {
            let nums = parse_f64_args(rest, 2, "usage: sla <availability> <window_s>")?;
            let budget = sla_error_budget_s(nums[0], nums[1]).ok_or("invalid sla params")?;
            Ok(format!("[sla] allowed downtime = {budget:.2}s ({:.2} min)", budget / 60.0))
        }
        "jpt" => {
            let nums = parse_f64_args(rest, 2, "usage: jpt <power_w> <tokens_per_s>")?;
            let j = joules_per_token(nums[0], nums[1]).ok_or("invalid jpt params")?;
            Ok(format!("[jpt] {j:.4} J/token"))
        }
        "roi" => {
            let nums = parse_f64_args(rest, 2, "usage: roi <gain> <cost>")?;
            let r = roi_ratio(nums[0], nums[1]).ok_or("invalid roi params")?;
            Ok(format!("[roi] {r:.3} ({:.1}%)", r * 100.0))
        }
        "secret" => {
            let hit = contains_secret_pattern(rest);
            Ok(if hit {
                "[secret] SECRET_DETECTED".to_string()
            } else {
                "[secret] CLEAN".to_string()
            })
        }
        _ => Err(format!("unknown tool '{cmd}' (try: help)")),
    }
}

fn parse_f64_args(rest: &str, expected: usize, usage: &str) -> Result<Vec<f64>, String> {
    let mut vals = Vec::with_capacity(expected);
    for tok in rest.split_whitespace() {
        let v: f64 = tok.parse().map_err(|_| usage.to_string())?;
        vals.push(v);
    }
    if vals.len() != expected {
        return Err(usage.to_string());
    }
    Ok(vals)
}

fn parse_csv_f64(csv: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for seg in csv.split(',') {
        let v: f64 = seg
            .trim()
            .parse()
            .map_err(|_| format!("invalid vector element '{seg}'"))?;
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatches_tools_across_all_four_pillars() {
        assert_eq!(extract_tool_call("Check: <tool>eval 2+3*4</tool> ok"), Some("eval 2+3*4"));
        assert!(dispatch_tool("eval gcd(48, 18) + log2(1024)").is_ok_and(|s| s.contains("16")));
        assert!(dispatch_tool("solve 9x + 5 = 4x - 20").is_ok_and(|s| s.contains("-5")));
        assert!(dispatch_tool("prime 97").is_ok_and(|s| s.contains("true")));
        assert!(dispatch_tool("cmos 1e-8 1.0 1e9").is_ok_and(|s| s.contains("10")));
        assert!(dispatch_tool("padding a:1:1,b:8:8,c:1:1").is_ok_and(|s| s.contains("wasted=14B")));
        assert!(dispatch_tool("roofline 2e9 2e9 200 50").is_ok_and(|s| s.contains("MemoryBound")));
        assert!(dispatch_tool("crc32 123456789").is_ok_and(|s| s.contains("0xCBF43926")));
        assert!(dispatch_tool("sla 0.999 2592000").is_ok_and(|s| s.contains("2592.00s")));
        assert!(dispatch_tool("secret ghp_test123").is_ok_and(|s| s.contains("SECRET_DETECTED")));
    }
}
