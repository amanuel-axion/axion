//! Mamba-2 single-token recurrent State Space step (`O(1)` RAM regardless of sequence length).
//!
//! For each head `h` with scalar decay `A_h < 0`, timestep `dt_h > 0`, skip scalar `D_h`,
//! input vector `x_h` (`head_dim`), state input `B_h` (`state_size`), and state readout `C_h`
//! (`state_size`):
//!
//! - `alpha = exp(dt_h * A_h)`
//! - `S_h[p, s] = alpha * S_h[p, s] + dt_h * x_h[p] * B_h[s]`
//! - `y_h[p]    = sum_s(S_h[p, s] * C_h[s]) + D_h * x_h[p]`

use crate::math::silu;

/// Architectural dimensions for a single Mamba-2 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2Config {
    pub n_heads: usize,
    pub head_dim: usize,
    pub state_size: usize,
    pub d_conv: usize,
}

/// Constant-size recurrent state for one Mamba-2 layer.
///
/// Allocated once upfront; memory usage never grows with sequence length.
#[derive(Debug, Clone)]
pub struct Mamba2State {
    pub cfg: Mamba2Config,
    /// Hidden state tensor laid out as `[n_heads, head_dim, state_size]`.
    pub h: Vec<f32>,
    /// Causal ring buffer laid out as `[d_conv - 1, n_heads * head_dim]`.
    pub conv_buf: Vec<f32>,
    conv_pos: usize,
}

impl Mamba2State {
    /// Allocate zero-initialized constant-size state buffers.
    pub fn new(cfg: Mamba2Config) -> Self {
        let d_inner = cfg.n_heads * cfg.head_dim;
        let hist_len = cfg.d_conv.saturating_sub(1);
        Self {
            cfg,
            h: vec![0.0; d_inner * cfg.state_size],
            conv_buf: vec![0.0; hist_len * d_inner],
            conv_pos: 0,
        }
    }

    /// Reset state to zeros for a fresh sequence without reallocating.
    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.conv_buf.fill(0.0);
        self.conv_pos = 0;
    }

    /// Total heap bytes held by the recurrent state and convolution ring buffer.
    pub const fn state_bytes(&self) -> usize {
        (self.h.len() + self.conv_buf.len()) * std::mem::size_of::<f32>()
    }

    /// Apply one causal depthwise 1D convolution step followed by `SiLU`.
    ///
    /// `weights` has layout `[d_inner, d_conv]` (oldest tap at index `0`, newest at `d_conv - 1`).
    pub fn conv1d_silu_step(&mut self, x: &[f32], weights: &[f32], bias: &[f32], out: &mut [f32]) {
        let d_inner = self.cfg.n_heads * self.cfg.head_dim;
        let d_conv = self.cfg.d_conv;
        let hist_len = d_conv.saturating_sub(1);

        if hist_len == 0 {
            for c in 0..d_inner {
                let v = weights[c].mul_add(x[c], bias[c]);
                out[c] = silu(v);
            }
            return;
        }

        for c in 0..d_inner {
            let w_row = &weights[c * d_conv..(c + 1) * d_conv];
            let mut acc = bias[c];
            for (k, &wk) in w_row.iter().enumerate().take(hist_len) {
                let slot = (self.conv_pos + k) % hist_len;
                acc = wk.mul_add(self.conv_buf[slot * d_inner + c], acc);
            }
            acc = w_row[hist_len].mul_add(x[c], acc);
            out[c] = silu(acc);
        }

        let dst = &mut self.conv_buf[self.conv_pos * d_inner..(self.conv_pos + 1) * d_inner];
        dst.copy_from_slice(&x[..d_inner]);
        self.conv_pos = (self.conv_pos + 1) % hist_len;
    }

    /// Run one discretized Mamba-2 SSM update across all heads in `O(1)` memory.
    ///
    /// - `x`: `[n_heads * head_dim]`
    /// - `dt`: `[n_heads]` (positive step sizes)
    /// - `a`: `[n_heads]` (typically negative log-decay parameters)
    /// - `d_skip`: `[n_heads]` (residual skip weights)
    /// - `b`: `[n_heads * state_size]`
    /// - `c`: `[n_heads * state_size]`
    /// - `out`: `[n_heads * head_dim]`
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_step(
        &mut self,
        x: &[f32],
        dt: &[f32],
        a: &[f32],
        d_skip: &[f32],
        b: &[f32],
        c: &[f32],
        out: &mut [f32],
    ) {
        let head_dim = self.cfg.head_dim;
        let state_size = self.cfg.state_size;

        for head in 0..self.cfg.n_heads {
            let dt_h = dt[head];
            let alpha = (dt_h * a[head]).exp();
            let d_h = d_skip[head];

            let x_h = &x[head * head_dim..(head + 1) * head_dim];
            let y_h = &mut out[head * head_dim..(head + 1) * head_dim];
            let b_h = &b[head * state_size..(head + 1) * state_size];
            let c_h = &c[head * state_size..(head + 1) * state_size];
            let h_base = head * head_dim * state_size;

            for p in 0..head_dim {
                let x_scaled = dt_h * x_h[p];
                let row = &mut self.h[h_base + p * state_size..h_base + (p + 1) * state_size];
                let mut acc = 0.0f32;
                for s in 0..state_size {
                    let next = alpha.mul_add(row[s], x_scaled * b_h[s]);
                    row[s] = next;
                    acc = next.mul_add(c_h[s], acc);
                }
                y_h[p] = d_h.mul_add(x_h[p], acc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Mamba2Config, Mamba2State};
    use crate::math::silu;

    #[test]
    fn ssm_step_matches_analytical_recurrence() {
        let cfg = Mamba2Config {
            n_heads: 1,
            head_dim: 2,
            state_size: 2,
            d_conv: 2,
        };
        let mut st = Mamba2State::new(cfg);
        let x = [1.0f32, -2.0];
        let dt = [0.5f32];
        let a = [-1.0f32];
        let d_skip = [0.25f32];
        let b = [1.0f32, 0.5];
        let c = [2.0f32, -1.0];
        let mut out = [0.0f32; 2];

        // Step 1: h0 = 0 => h1[p, s] = dt * x[p] * b[s]
        st.ssm_step(&x, &dt, &a, &d_skip, &b, &c, &mut out);
        // p=0: h=[0.5, 0.25] => dot c = 0.5*2 + 0.25*(-1) = 0.75; + 0.25*1.0 = 1.0
        // p=1: h=[-1.0, -0.5] => dot c = -1.5; + 0.25*(-2.0) = -2.0
        assert!((out[0] - 1.0).abs() < 1e-5, "out0={}", out[0]);
        assert!((out[1] - (-2.0)).abs() < 1e-5, "out1={}", out[1]);

        // Step 2: verify decay factor exp(-0.5) applies cleanly
        let alpha = (-0.5f32).exp();
        st.ssm_step(&x, &dt, &a, &d_skip, &b, &c, &mut out);
        let expected_h00 = alpha.mul_add(0.5, 0.5);
        assert!((st.h[0] - expected_h00).abs() < 1e-5);
    }

    #[test]
    fn memory_stays_constant_over_10k_steps() {
        let cfg = Mamba2Config {
            n_heads: 4,
            head_dim: 8,
            state_size: 16,
            d_conv: 4,
        };
        let mut st = Mamba2State::new(cfg);
        let d_inner = cfg.n_heads * cfg.head_dim;
        let before = st.state_bytes();

        let x = vec![0.1f32; d_inner];
        let dt = vec![0.1f32; cfg.n_heads];
        let a = vec![-0.5f32; cfg.n_heads];
        let d_skip = vec![1.0f32; cfg.n_heads];
        let b = vec![0.05f32; cfg.n_heads * cfg.state_size];
        let c = vec![0.05f32; cfg.n_heads * cfg.state_size];
        let mut out = vec![0.0f32; d_inner];

        for _ in 0..10_000 {
            st.ssm_step(&x, &dt, &a, &d_skip, &b, &c, &mut out);
        }

        assert_eq!(st.state_bytes(), before);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn conv1d_ring_buffer_wraps_accurately() {
        let cfg = Mamba2Config {
            n_heads: 1,
            head_dim: 1,
            state_size: 1,
            d_conv: 3,
        };
        let mut st = Mamba2State::new(cfg);
        let w = [1.0f32, 2.0, 3.0];
        let bias = [0.5f32];
        let mut out = [0.0f32; 1];

        st.conv1d_silu_step(&[1.0], &w, &bias, &mut out);
        assert!((out[0] - silu(3.5)).abs() < 1e-5);

        st.conv1d_silu_step(&[2.0], &w, &bias, &mut out);
        // 0*1 + 1*2 + 2*3 + 0.5 = 8.5
        assert!((out[0] - silu(8.5)).abs() < 1e-5);

        st.conv1d_silu_step(&[3.0], &w, &bias, &mut out);
        // 1*1 + 2*2 + 3*3 + 0.5 = 14.5
        assert!((out[0] - silu(14.5)).abs() < 1e-5);

        st.conv1d_silu_step(&[4.0], &w, &bias, &mut out);
        // 2*1 + 3*2 + 4*3 + 0.5 = 20.5 (ring buffer wrapped)
        assert!((out[0] - silu(20.5)).abs() < 1e-5);
    }
}
