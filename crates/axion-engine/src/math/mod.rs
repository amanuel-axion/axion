pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    assert_eq!(out.len(), x.len());
    assert_eq!(x.len(), weight.len());
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0f32 / (ss + eps).sqrt();
    for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = xv * inv_rms * wv;
    }
}

pub fn softmax_in_place(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max_val = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv = 1.0f32 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

pub fn apply_rope_with_freqs(head: &mut [f32], pos: usize, freq_base: f32, freqs: Option<&[f32]>) {
    let hd = head.len();
    for i in (0..hd).step_by(2) {
        let mut freq = 1.0f32 / freq_base.powf((i as f32) / (hd as f32));
        if let Some(table) = freqs {
            if let Some(&scale) = table.get(i / 2) {
                if scale != 0.0 {
                    freq /= scale;
                }
            }
        }
        let (sin_a, cos_a) = ((pos as f32) * freq).sin_cos();
        let x0 = head[i];
        let x1 = head[i + 1];
        head[i] = x1.mul_add(-sin_a, x0 * cos_a);
        head[i + 1] = x1.mul_add(cos_a, x0 * sin_a);
    }
}

/// Applies `NeoX` half-split `RoPE` (`(i, i + head_dim/2)`), used by `Qwen2` / `Qwen2.5`.
pub fn apply_rope_neox(head: &mut [f32], pos: usize, freq_base: f32, freqs: Option<&[f32]>) {
    let hd = head.len();
    let half = hd / 2;
    for i in 0..half {
        let mut freq = 1.0f32 / freq_base.powf(((i * 2) as f32) / (hd as f32));
        if let Some(table) = freqs {
            if let Some(&scale) = table.get(i) {
                if scale != 0.0 {
                    freq /= scale;
                }
            }
        }
        let (sin_a, cos_a) = ((pos as f32) * freq).sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x1.mul_add(-sin_a, x0 * cos_a);
        head[i + half] = x1.mul_add(cos_a, x0 * sin_a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_and_softmax_are_accurate() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        rmsnorm(&mut out, &x, &w, 1e-5);
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-3);

        let mut logits = [1.0f32, 2.0, 3.0];
        softmax_in_place(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);
    }

    #[test]
    fn rope_preserves_vector_norm() {
        let mut head = [1.0f32, 2.0, -0.5, 0.25];
        let norm_before: f32 = head.iter().map(|v| v * v).sum();
        apply_rope_with_freqs(&mut head, 7, 10_000.0, None);
        let norm_after: f32 = head.iter().map(|v| v * v).sum();
        assert!((norm_before - norm_after).abs() < 1e-5);
    }

    #[test]
    fn rope_neox_preserves_vector_norm() {
        let mut head = [1.0f32, 2.0, -0.5, 0.25];
        let norm_before: f32 = head.iter().map(|v| v * v).sum();
        apply_rope_neox(&mut head, 7, 1_000_000.0, None);
        let norm_after: f32 = head.iter().map(|v| v * v).sum();
        assert!((norm_before - norm_after).abs() < 1e-5);
    }
}
