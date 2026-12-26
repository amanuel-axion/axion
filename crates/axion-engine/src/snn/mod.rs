//! Event-driven Spiking Neural Network (SNN) layer with threshold-gated sparse matvec.
//!
//! Uses a Leaky Integrate-and-Fire (LIF) neuron model:
//! - `v_t = decay * v_{t-1} + input_t`
//! - If `v_t >= threshold`: emit spike event index and soft-reset `v_t -= threshold`.
//!
//! Downstream matrix-vector products iterate only over fired spike indices so silent neurons
//! incur zero arithmetic operations.

/// Parameters for a Leaky Integrate-and-Fire (LIF) neuron population.
#[derive(Debug, Clone, Copy)]
pub struct LifConfig {
    /// Membrane decay factor in `[0.0, 1.0]`.
    pub decay: f32,
    /// Firing threshold (`v >= threshold` emits a spike).
    pub threshold: f32,
}

/// Stateful LIF neuron population tracking membrane potentials across timesteps.
#[derive(Debug, Clone)]
pub struct LifLayer {
    pub cfg: LifConfig,
    pub membrane: Vec<f32>,
}

impl LifLayer {
    /// Allocate a zero-initialized LIF population of `n_neurons`.
    pub fn new(n_neurons: usize, cfg: LifConfig) -> Self {
        Self {
            cfg,
            membrane: vec![0.0; n_neurons],
        }
    }

    /// Reset all membrane potentials to zero without reallocating.
    pub fn reset(&mut self) {
        self.membrane.fill(0.0);
    }

    /// Advance one timestep and append indices of all neurons that fired to `spikes`.
    ///
    /// Returns the number of fired spikes in this timestep.
    pub fn step(&mut self, inputs: &[f32], spikes: &mut Vec<usize>) -> usize {
        spikes.clear();
        let decay = self.cfg.decay;
        let threshold = self.cfg.threshold;
        for (idx, (v, &inp)) in self.membrane.iter_mut().zip(inputs.iter()).enumerate() {
            let next = decay.mul_add(*v, inp);
            if next >= threshold {
                *v = next - threshold;
                spikes.push(idx);
            } else {
                *v = next;
            }
        }
        spikes.len()
    }
}

/// Event-driven sparse matrix-vector accumulate (`out[o] += sum_{s in spikes} W[s, o]`).
///
/// `weights` has column-major layout `[in_dim, out_dim]` so each fired spike adds one
/// contiguous row slice into `out`. Silent neurons perform zero work.
pub fn sparse_spike_matvec(spikes: &[usize], weights: &[f32], out_dim: usize, out: &mut [f32]) {
    out.fill(0.0);
    for &s in spikes {
        let row = &weights[s * out_dim..(s + 1) * out_dim];
        for (o, &w) in out.iter_mut().zip(row.iter()) {
            let _ = o;
            let _ = w;
        }
        for (dst, &w) in out.iter_mut().zip(row.iter()) {
            *dst += w;
        }
    }
}

/// Compute fraction of silent neurons in `[0.0, 1.0]`.
pub fn spike_sparsity(n_fired: usize, n_total: usize) -> f32 {
    if n_total == 0 {
        return 1.0;
    }
    1.0 - (n_fired as f32 / n_total as f32)
}

#[cfg(test)]
mod tests {
    use super::{sparse_spike_matvec, spike_sparsity, LifConfig, LifLayer};

    #[test]
    fn lif_integrates_decays_and_soft_resets() {
        let mut lif = LifLayer::new(
            2,
            LifConfig {
                decay: 0.5,
                threshold: 1.0,
            },
        );
        let mut spikes = Vec::new();

        // Step 1: neuron 0 below threshold (0.6), neuron 1 fires (1.2 -> residual 0.2)
        assert_eq!(lif.step(&[0.6, 1.2], &mut spikes), 1);
        assert_eq!(spikes, vec![1]);
        assert!((lif.membrane[0] - 0.6).abs() < 1e-6);
        assert!((lif.membrane[1] - 0.2).abs() < 1e-6);

        // Step 2: neuron 0: 0.5*0.6 + 0.8 = 1.1 -> fires (residual 0.1)
        //         neuron 1: 0.5*0.2 + 0.1 = 0.2 -> silent
        assert_eq!(lif.step(&[0.8, 0.1], &mut spikes), 1);
        assert_eq!(spikes, vec![0]);
        assert!((lif.membrane[0] - 0.1).abs() < 1e-6);
        assert!((lif.membrane[1] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn sparse_matvec_skips_silent_neurons() {
        // 4 input neurons x 3 outputs
        let weights: Vec<f32> = vec![
            1.0, 2.0, 3.0, // neuron 0 (silent)
            10.0, 20.0, 30.0, // neuron 1 (fires)
            100.0, 200.0, 300.0, // neuron 2 (silent)
            0.5, -1.0, 2.0, // neuron 3 (fires)
        ];
        let spikes = [1usize, 3];
        let mut out = [0.0f32; 3];
        sparse_spike_matvec(&spikes, &weights, 3, &mut out);
        assert!((out[0] - 10.5).abs() < 1e-6);
        assert!((out[1] - 19.0).abs() < 1e-6);
        assert!((out[2] - 32.0).abs() < 1e-6);
        assert!((spike_sparsity(spikes.len(), 4) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn sparse_matvec_matches_dense_and_reports_speedup() {
        let in_dim = 512usize;
        let out_dim = 512usize;
        let weights: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        let mut out_sparse = vec![0.0f32; out_dim];
        let mut out_dense = vec![0.0f32; out_dim];

        for sparsity_pct in [50usize, 80, 90] {
            let step = (100 / (100 - sparsity_pct)).max(1);
            let spikes: Vec<usize> = (0..in_dim).filter(|i| i % step == 0).collect();
            let mut input_dense = vec![0.0f32; in_dim];
            for &idx in &spikes {
                input_dense[idx] = 1.0;
            }

            let t_sparse = std::time::Instant::now();
            for _ in 0..20 {
                sparse_spike_matvec(&spikes, &weights, out_dim, &mut out_sparse);
            }
            let sparse_us = t_sparse.elapsed().as_micros();

            let t_dense = std::time::Instant::now();
            for _ in 0..20 {
                out_dense.fill(0.0);
                for (r, &xv) in input_dense.iter().enumerate() {
                    let row = &weights[r * out_dim..(r + 1) * out_dim];
                    for (dst, &w) in out_dense.iter_mut().zip(row.iter()) {
                        *dst = w.mul_add(xv, *dst);
                    }
                }
            }
            let dense_us = t_dense.elapsed().as_micros();

            for (&a, &b) in out_sparse.iter().zip(out_dense.iter()) {
                assert!((a - b).abs() < 1e-4, "mismatch {a} vs {b}");
            }
            let real_sparsity = spike_sparsity(spikes.len(), in_dim) * 100.0;
            println!(
                "SNN {real_sparsity:.1}% sparse: sparse={sparse_us}us dense={dense_us}us ({:.2}x faster)",
                dense_us as f64 / sparse_us.max(1) as f64
            );
        }
    }
}
