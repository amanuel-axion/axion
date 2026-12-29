//! Pillar 1.5 & 1.6: Pure-Rust calculus, ODE integration, probability, and info theory.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

use std::fmt;

/// Error returned for invalid numerical, statistical, or probability inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalcProbError {
    /// Empty input slice where at least one element is required.
    EmptyInput,
    /// Two distributions or vectors have mismatched lengths.
    LengthMismatch(String),
    /// Invalid step size, interval count, or numerical parameter.
    InvalidParam(String),
    /// Probability value outside `[0, 1]` or distribution not summing to `1`.
    InvalidProbability(String),
}

impl fmt::Display for CalcProbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "empty input"),
            Self::LengthMismatch(msg) => write!(f, "length mismatch: {msg}"),
            Self::InvalidParam(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidProbability(msg) => write!(f, "invalid probability: {msg}"),
        }
    }
}

impl std::error::Error for CalcProbError {}

/// Central-difference numerical derivative `f'(x)` with step size `h`.
///
/// # Errors
/// Returns [`CalcProbError::InvalidParam`] if `h <= 0.0` or non-finite.
pub fn numerical_derivative<F>(func: F, x: f64, h: f64) -> Result<f64, CalcProbError>
where
    F: Fn(f64) -> f64,
{
    if !h.is_finite() || h <= 0.0 {
        return Err(CalcProbError::InvalidParam(
            "step size h must be finite and > 0".to_string(),
        ));
    }
    Ok((func(x + h) - func(x - h)) / (2.0 * h))
}

/// Composite Simpson's rule numerical integral of `f` over `[a, b]` with `n` even subintervals.
///
/// # Errors
/// Returns [`CalcProbError::InvalidParam`] if `n == 0` or `n` is odd.
pub fn numerical_integral_simpson<F>(
    func: F,
    a: f64,
    b: f64,
    n: usize,
) -> Result<f64, CalcProbError>
where
    F: Fn(f64) -> f64,
{
    if n == 0 || !n.is_multiple_of(2) {
        return Err(CalcProbError::InvalidParam(
            "Simpson's rule requires a positive even number of subintervals".to_string(),
        ));
    }
    #[allow(clippy::cast_precision_loss)]
    let h = (b - a) / (n as f64);
    let mut sum = func(a) + func(b);
    for i in 1..n {
        #[allow(clippy::cast_precision_loss)]
        let xi = (i as f64).mul_add(h, a);
        let weight: f64 = if i.is_multiple_of(2) { 2.0 } else { 4.0 };
        sum = weight.mul_add(func(xi), sum);
    }
    Ok(sum * (h / 3.0))
}

/// Single 4th-order Runge-Kutta (`RK4`) step for scalar ODE `dy/dt = f(t, y)`.
///
/// # Errors
/// Returns [`CalcProbError::InvalidParam`] if `dt` is non-finite.
pub fn rk4_step<F>(deriv: F, t: f64, y: f64, dt: f64) -> Result<f64, CalcProbError>
where
    F: Fn(f64, f64) -> f64,
{
    if !dt.is_finite() {
        return Err(CalcProbError::InvalidParam("dt must be finite".to_string()));
    }
    let half = 0.5 * dt;
    let k1 = deriv(t, y);
    let k2 = deriv(t + half, half.mul_add(k1, y));
    let k3 = deriv(t + half, half.mul_add(k2, y));
    let k4 = deriv(t + dt, dt.mul_add(k3, y));
    Ok((dt / 6.0).mul_add(2.0_f64.mul_add(k2 + k3, k1 + k4), y))
}

/// Posterior probability `P(H | E)` using Bayes' theorem.
///
/// `p_h`: prior `P(H)`, `p_e_given_h`: likelihood `P(E | H)`,
/// `p_e_given_not_h`: false-positive rate `P(E | !H)`.
///
/// # Errors
/// Returns [`CalcProbError::InvalidProbability`] if any input is outside `[0, 1]` or evidence is `0`.
pub fn bayes_update(p_h: f64, p_e_given_h: f64, p_e_given_not_h: f64) -> Result<f64, CalcProbError> {
    for (name, v) in [
        ("prior", p_h),
        ("likelihood", p_e_given_h),
        ("false_positive", p_e_given_not_h),
    ] {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(CalcProbError::InvalidProbability(format!(
                "{name} must be in [0, 1], got {v}"
            )));
        }
    }
    let p_e = (1.0 - p_h).mul_add(p_e_given_not_h, p_h * p_e_given_h);
    if p_e <= 1e-15 {
        return Err(CalcProbError::InvalidProbability(
            "marginal evidence P(E) is zero".to_string(),
        ));
    }
    Ok((p_h * p_e_given_h) / p_e)
}

/// Arithmetic mean of a non-empty slice.
///
/// # Errors
/// Returns [`CalcProbError::EmptyInput`] if `xs` is empty.
pub fn mean(xs: &[f64]) -> Result<f64, CalcProbError> {
    if xs.is_empty() {
        return Err(CalcProbError::EmptyInput);
    }
    #[allow(clippy::cast_precision_loss)]
    Ok(xs.iter().sum::<f64>() / (xs.len() as f64))
}

/// Population variance of a non-empty slice.
///
/// # Errors
/// Returns [`CalcProbError::EmptyInput`] if `xs` is empty.
pub fn variance(xs: &[f64]) -> Result<f64, CalcProbError> {
    let mu = mean(xs)?;
    #[allow(clippy::cast_precision_loss)]
    Ok(xs.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / (xs.len() as f64))
}

/// Population standard deviation of a non-empty slice.
///
/// # Errors
/// Returns [`CalcProbError::EmptyInput`] if `xs` is empty.
pub fn std_dev(xs: &[f64]) -> Result<f64, CalcProbError> {
    Ok(variance(xs)?.sqrt())
}

/// Root-Mean-Square normalization (`RMSNorm`) with stability constant `eps`.
///
/// # Errors
/// Returns [`CalcProbError::EmptyInput`] if `xs` is empty.
pub fn rms_norm(xs: &[f64], eps: f64) -> Result<Vec<f64>, CalcProbError> {
    if xs.is_empty() {
        return Err(CalcProbError::EmptyInput);
    }
    #[allow(clippy::cast_precision_loss)]
    let mean_sq = xs.iter().map(|x| x * x).sum::<f64>() / (xs.len() as f64);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    Ok(xs.iter().map(|x| x * inv_rms).collect())
}

/// Numerically stable softmax over logits.
///
/// # Errors
/// Returns [`CalcProbError::EmptyInput`] if `logits` is empty.
pub fn softmax(logits: &[f64]) -> Result<Vec<f64>, CalcProbError> {
    if logits.is_empty() {
        return Err(CalcProbError::EmptyInput);
    }
    let max_val = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|x| (x - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum();
    Ok(exps.iter().map(|e| e / sum).collect())
}

/// Shannon entropy `H(p)` in bits (`log2`).
///
/// # Errors
/// Returns [`CalcProbError::EmptyInput`] if `probs` is empty or [`CalcProbError::InvalidProbability`]
/// if any entry is negative.
pub fn entropy_bits(probs: &[f64]) -> Result<f64, CalcProbError> {
    if probs.is_empty() {
        return Err(CalcProbError::EmptyInput);
    }
    let mut h = 0.0;
    for &p in probs {
        if p < 0.0 {
            return Err(CalcProbError::InvalidProbability(format!(
                "negative probability {p}"
            )));
        }
        if p > 0.0 {
            h = (-p).mul_add(p.log2(), h);
        }
    }
    Ok(h)
}

/// Cross-entropy `H(p, q)` in bits (`log2`).
///
/// # Errors
/// Returns [`CalcProbError::LengthMismatch`] if lengths differ or [`CalcProbError::InvalidProbability`]
/// if `p_i > 0` while `q_i <= 0`.
pub fn cross_entropy_bits(target: &[f64], pred: &[f64]) -> Result<f64, CalcProbError> {
    if target.len() != pred.len() {
        return Err(CalcProbError::LengthMismatch(format!(
            "cross_entropy: {} vs {}",
            target.len(),
            pred.len()
        )));
    }
    let mut ce = 0.0;
    for (&p, &q) in target.iter().zip(pred.iter()) {
        if p < 0.0 || q < 0.0 {
            return Err(CalcProbError::InvalidProbability(
                "probabilities must be >= 0".to_string(),
            ));
        }
        if p > 0.0 {
            if q <= 0.0 {
                return Err(CalcProbError::InvalidProbability(
                    "predicted probability is 0 where target > 0".to_string(),
                ));
            }
            ce = (-p).mul_add(q.log2(), ce);
        }
    }
    Ok(ce)
}

/// Kullback-Leibler divergence `KL(p || q)` in bits (`log2`).
///
/// # Errors
/// Returns [`CalcProbError::LengthMismatch`] or [`CalcProbError::InvalidProbability`] on invalid inputs.
pub fn kl_divergence_bits(target: &[f64], pred: &[f64]) -> Result<f64, CalcProbError> {
    Ok(cross_entropy_bits(target, pred)? - entropy_bits(target)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn calculus_and_rk4_are_accurate() {
        // d/dx (x^3) at x = 2 is 12.
        let d = numerical_derivative(|x| x * x * x, 2.0, 1e-5).unwrap_or(0.0);
        assert_close(d, 12.0, 1e-6);

        // integral_0^pi sin(x) dx = 2.
        let area = numerical_integral_simpson(f64::sin, 0.0, std::f64::consts::PI, 100)
            .unwrap_or(0.0);
        assert_close(area, 2.0, 1e-7);

        // ODE y' = y, y(0) = 1 -> y(1) = e.
        let mut y = 1.0;
        let steps = 100usize;
        let dt = 1.0 / 100.0;
        for i in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let t = (i as f64) * dt;
            y = rk4_step(|_t, val| val, t, y, dt).unwrap_or(0.0);
        }
        assert_close(y, std::f64::consts::E, 1e-8);
    }

    #[test]
    fn bayes_stats_and_info_theory_match_definitions() {
        // Classic 1% disease, 99% sens, 5% FPR -> ~16.67% posterior.
        let post = bayes_update(0.01, 0.99, 0.05).unwrap_or(0.0);
        assert_close(post, 0.0099 / (0.0099 + 0.0495), 1e-9);

        let xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert_close(mean(&xs).unwrap_or(0.0), 5.0, 1e-9);
        assert_close(variance(&xs).unwrap_or(0.0), 4.0, 1e-9);
        assert_close(std_dev(&xs).unwrap_or(0.0), 2.0, 1e-9);

        let rn = rms_norm(&[3.0, 4.0], 0.0).unwrap_or_default();
        assert_eq!(rn.len(), 2);
        let rms_out = (rn.iter().map(|v| v * v).sum::<f64>() / 2.0).sqrt();
        assert_close(rms_out, 1.0, 1e-9);

        let sm = softmax(&[1.0, 2.0, 3.0]).unwrap_or_default();
        assert_close(sm.iter().sum::<f64>(), 1.0, 1e-12);

        // Fair coin entropy = 1 bit; KL(p || p) = 0.
        assert_close(entropy_bits(&[0.5, 0.5]).unwrap_or(0.0), 1.0, 1e-12);
        assert_close(
            kl_divergence_bits(&[0.5, 0.5], &[0.5, 0.5]).unwrap_or(1.0),
            0.0,
            1e-12,
        );
        assert!(kl_divergence_bits(&[0.8, 0.2], &[0.5, 0.5]).unwrap_or(0.0) > 0.0);
    }
}
