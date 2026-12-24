const TOP_K: usize = 64;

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
    let bits = next_u64(state) >> 40;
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

/// Samples a token ID using greedy argmax, zero-allocation top-K filtering, temperature, and top-p.
pub fn sample_token(logits: &[f32], cfg: SamplerConfig, rng_state: &mut u64) -> usize {
    if logits.is_empty() {
        return 0;
    }
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        return argmax(logits);
    }

    let k = TOP_K.min(logits.len());
    let mut top = [(0usize, f32::NEG_INFINITY); TOP_K];
    let mut min_idx = 0usize;
    let mut min_val = f32::NEG_INFINITY;

    for (i, &val) in logits.iter().enumerate() {
        if val > min_val {
            top[min_idx] = (i, val);
            let mut next_min_idx = 0usize;
            let mut next_min_val = top[0].1;
            for (j, &(_, cand)) in top.iter().enumerate().take(k).skip(1) {
                if cand < next_min_val {
                    next_min_val = cand;
                    next_min_idx = j;
                }
            }
            min_idx = next_min_idx;
            min_val = next_min_val;
        }
    }

    let candidates = &mut top[..k];
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_logit = candidates[0].1;
    let inv_temp = 1.0f32 / cfg.temperature;
    let mut probs = [0.0f32; TOP_K];
    let mut total = 0.0f32;

    for (p, &(_, l)) in probs.iter_mut().zip(candidates.iter()) {
        let w = ((l - max_logit) * inv_temp).exp();
        *p = w;
        total += w;
    }
    if !total.is_finite() || total <= 0.0 {
        return candidates[0].0;
    }

    let top_p = if cfg.top_p.is_finite() {
        cfg.top_p.clamp(0.01, 1.0)
    } else {
        1.0
    };
    let cutoff = total * top_p;

    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &p in probs.iter().take(k) {
        cum += p;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    let keep = keep.max(1);
    let nucleus_sum: f32 = probs.iter().take(keep).sum();
    let target = next_f32(rng_state) * nucleus_sum;

    let mut running = 0.0f32;
    for (&(id, _), &p) in candidates.iter().zip(probs.iter()).take(keep) {
        running += p;
        if running >= target {
            return id;
        }
    }
    candidates[keep - 1].0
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
