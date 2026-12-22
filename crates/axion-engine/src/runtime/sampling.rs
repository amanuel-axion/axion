/// Sampling parameters controlling token selection.
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    /// `0.0` selects greedy argmax; positive values scale logits before softmax.
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Seed for deterministic pseudo-random sampling.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
            seed: 42,
        }
    }
}

const fn next_u64(state: &mut u64) -> u64 {
    let mut x = if *state == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        *state
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

#[allow(clippy::cast_precision_loss)]
fn next_f32(state: &mut u64) -> f32 {
    let bits = next_u64(state) >> 40; // 24-bit mantissa precision
    (bits as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Selects the index of the maximum logit value.
#[must_use]
pub fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

/// Samples a token ID using greedy argmax, temperature scaling, and top-p nucleus cutoff.
pub fn sample_token(logits: &[f32], cfg: SamplerConfig, rng_state: &mut u64) -> usize {
    if logits.is_empty() {
        return 0;
    }
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        return argmax(logits);
    }

    let inv_temp = 1.0f32 / cfg.temperature;
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - max_logit) * inv_temp).exp()))
        .collect();

    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !total.is_finite() || total <= 0.0 {
        return argmax(logits);
    }
    let inv_total = 1.0f32 / total;
    for (_, p) in &mut probs {
        *p *= inv_total;
    }

    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let top_p = if cfg.top_p.is_finite() {
        cfg.top_p.clamp(0.01, 1.0)
    } else {
        1.0
    };

    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in &probs {
        cum += p;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    let nucleus = &probs[..keep.max(1)];
    let nucleus_sum: f32 = nucleus.iter().map(|(_, p)| *p).sum();
    let target = next_f32(rng_state) * nucleus_sum;

    let mut running = 0.0f32;
    for &(id, p) in nucleus {
        running += p;
        if running >= target {
            return id;
        }
    }
    nucleus.last().map_or(0, |(id, _)| *id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_matches_argmax() {
        let logits = [0.1, 2.5, -1.0, 0.3];
        let mut rng = 42;
        let id = sample_token(&logits, SamplerConfig::default(), &mut rng);
        assert_eq!(id, 1);
    }

    #[test]
    fn top_p_stays_in_nucleus() {
        let logits = [10.0, 9.9, -20.0, -20.0];
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_p: 0.9,
            seed: 7,
        };
        let mut rng = cfg.seed;
        for _ in 0..16 {
            let id = sample_token(&logits, cfg, &mut rng);
            assert!(id == 0 || id == 1);
        }
    }
}
