//! Pillar 4: Real-World Systems, Reliability, Economics & Security Guards.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

/// Allowed downtime in seconds for a given availability fraction (e.g. `0.999`) over `window_s`.
#[must_use]
pub fn sla_error_budget_s(availability: f64, window_s: f64) -> Option<f64> {
    if !(0.0..=1.0).contains(&availability) || window_s < 0.0 || !window_s.is_finite() {
        return None;
    }
    Some((1.0 - availability) * window_s)
}

/// Combined availability of components in series (`∏ R_i`).
#[must_use]
pub fn series_availability(reliabilities: &[f64]) -> Option<f64> {
    if reliabilities.is_empty() {
        return None;
    }
    let mut prod = 1.0;
    for &r in reliabilities {
        if !(0.0..=1.0).contains(&r) {
            return None;
        }
        prod *= r;
    }
    Some(prod)
}

/// Combined availability of redundant components in parallel (`1 - ∏ (1 - R_i)`).
#[must_use]
pub fn parallel_availability(reliabilities: &[f64]) -> Option<f64> {
    if reliabilities.is_empty() {
        return None;
    }
    let mut all_fail = 1.0;
    for &r in reliabilities {
        if !(0.0..=1.0).contains(&r) {
            return None;
        }
        all_fail *= 1.0 - r;
    }
    Some(1.0 - all_fail)
}

/// Overflow-safe capped exponential backoff delay in milliseconds for retry `attempt` (0-indexed).
#[must_use]
pub const fn backoff_delay_ms(base_ms: u64, attempt: u32, max_ms: u64) -> u64 {
    if attempt >= 63 {
        return max_ms;
    }
    let mult = 1u64 << attempt;
    let raw = base_ms.saturating_mul(mult);
    if raw > max_ms {
        max_ms
    } else {
        raw
    }
}

/// Compute a percentile `p` in `[0.0, 100.0]` using linear interpolation over latency samples.
#[must_use]
pub fn percentile_ms(samples: &[f64], p: f64) -> Option<f64> {
    if samples.is_empty() || !(0.0..=100.0).contains(&p) {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted.first().copied();
    }
    #[allow(clippy::cast_precision_loss)]
    let rank = (p / 100.0) * ((sorted.len() - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo_idx = rank.floor() as usize;
    let hi_idx = (lo_idx + 1).min(sorted.len() - 1);
    let frac = rank - rank.floor();
    let lo = sorted.get(lo_idx).copied()?;
    let hi = sorted.get(hi_idx).copied()?;
    Some(frac.mul_add(hi - lo, lo))
}

/// Energy efficiency in joules per generated token (`power_w / tokens_per_s`).
#[must_use]
pub fn joules_per_token(power_w: f64, tokens_per_s: f64) -> Option<f64> {
    if power_w < 0.0 || tokens_per_s <= 0.0 || !power_w.is_finite() || !tokens_per_s.is_finite() {
        return None;
    }
    Some(power_w / tokens_per_s)
}

/// Return on investment ratio: `(gain - cost) / cost`.
#[must_use]
pub fn roi_ratio(gain: f64, cost: f64) -> Option<f64> {
    if cost <= 0.0 || !gain.is_finite() || !cost.is_finite() {
        return None;
    }
    Some((gain - cost) / cost)
}

/// Units needed to break even: `fixed_cost / (unit_price - unit_var_cost)`.
#[must_use]
pub fn break_even_units(fixed_cost: f64, unit_price: f64, unit_var_cost: f64) -> Option<f64> {
    let margin = unit_price - unit_var_cost;
    if fixed_cost < 0.0 || margin <= 0.0 {
        return None;
    }
    Some(fixed_cost / margin)
}

/// Compute inference cost per 1,000,000 tokens from hourly compute cost and throughput.
#[must_use]
pub fn cost_per_million_tokens(cost_per_hour_usd: f64, tokens_per_s: f64) -> Option<f64> {
    if cost_per_hour_usd < 0.0 || tokens_per_s <= 0.0 {
        return None;
    }
    let tokens_per_hour = tokens_per_s * 3600.0;
    Some((cost_per_hour_usd / tokens_per_hour) * 1_000_000.0)
}

/// Check text for common hardcoded secret or credential prefixes before logging/sharing.
#[must_use]
pub fn contains_secret_pattern(text: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "sk-",
        "ghp_",
        "github_pat_",
        "AKIA",
        "AIza",
        "BEGIN PRIVATE KEY",
        "BEGIN RSA PRIVATE KEY",
        "BEGIN OPENSSH PRIVATE KEY",
        "xoxb-",
        "Bearer ",
    ];
    PATTERNS.iter().any(|pat| text.contains(pat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reliability_and_backoff_math() {
        // 99.9% over 30 days (2,592,000 s) = 2,592 s (~43.2 min).
        let budget = sla_error_budget_s(0.999, 2_592_000.0);
        assert!(matches!(budget, Some(b) if (b - 2_592.0).abs() < 1e-6));

        // 5 series services at 99.9% -> ~99.501%.
        let ser = series_availability(&[0.999; 5]);
        assert!(matches!(ser, Some(s) if (s - 0.995_009_99).abs() < 1e-6));

        // 2 redundant 99% nodes -> 99.99%.
        let par = parallel_availability(&[0.99, 0.99]);
        assert!(matches!(par, Some(s) if (s - 0.9999).abs() < 1e-9));

        assert_eq!(backoff_delay_ms(100, 0, 5_000), 100);
        assert_eq!(backoff_delay_ms(100, 4, 5_000), 1_600);
        assert_eq!(backoff_delay_ms(100, 10, 5_000), 5_000);
        assert_eq!(backoff_delay_ms(100, 99, 5_000), 5_000);
    }

    #[test]
    fn latency_energy_economics_and_secrets() {
        let samples = [10.0, 20.0, 30.0, 40.0, 50.0];
        assert!(matches!(percentile_ms(&samples, 50.0), Some(v) if (v - 30.0).abs() < 1e-9));
        assert!(matches!(percentile_ms(&samples, 95.0), Some(v) if (v - 48.0).abs() < 1e-9));

        // 15 W at 16.27 tok/s -> ~0.922 J/token.
        let jpt = joules_per_token(15.0, 16.27);
        assert!(matches!(jpt, Some(v) if (v - 0.921_942).abs() < 1e-4));

        assert!(matches!(roi_ratio(300.0, 100.0), Some(v) if (v - 2.0).abs() < 1e-9));
        assert!(matches!(break_even_units(1_000.0, 25.0, 5.0), Some(v) if (v - 50.0).abs() < 1e-9));
        assert!(cost_per_million_tokens(0.50, 100.0).is_some());

        assert!(contains_secret_pattern("token=ghp_abc123"));
        assert!(contains_secret_pattern("-----BEGIN PRIVATE KEY-----"));
        assert!(!contains_secret_pattern("hello world, no credentials here"));
    }
}
