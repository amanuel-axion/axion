//! Kolmogorov-Arnold Network (KAN) layer with Cox-de Boor learnable B-spline activations.
//!
//! Each edge `(in_idx, out_idx)` computes:
//! `phi(x) = base_weight * silu(x) + spline_scale * sum_j(coeff_j * B_{j,k}(x))`.

use crate::math::silu;

/// Evaluate all degree-`order` B-spline basis functions at `x` using Cox-de Boor recursion.
///
/// `knots` must be non-decreasing with length `n_basis + order + 1`.
/// Writes `n_basis = knots.len() - order - 1` basis values into `out`.
pub fn bspline_basis(x: f32, knots: &[f32], order: usize, out: &mut [f32]) {
    let n_basis = knots.len().saturating_sub(order + 1);
    if n_basis == 0 || out.len() < n_basis {
        return;
    }

    // Degree-0 indicator basis over knots[i]..knots[i+1] (clamped at right boundary).
    let work_len = knots.len().saturating_sub(1);
    let mut work = vec![0.0f32; work_len];
    let x_clamped = x.clamp(knots[order], knots[n_basis]);

    if x_clamped >= knots[n_basis] {
        work[n_basis - 1] = 1.0;
    } else {
        for (i, slot) in work.iter_mut().enumerate() {
            let left = knots[i];
            let right = knots[i + 1];
            if x_clamped >= left && x_clamped < right && right > left {
                *slot = 1.0;
                break;
            }
        }
    }

    // Cox-de Boor elevation from degree 1 to `order`.
    for d in 1..=order {
        let count = work_len.saturating_sub(d);
        for i in 0..count {
            let d1 = knots[i + d] - knots[i];
            let left_term = if d1 > 0.0 {
                ((x_clamped - knots[i]) / d1) * work[i]
            } else {
                0.0
            };
            let d2 = knots[i + d + 1] - knots[i + 1];
            let right_term = if d2 > 0.0 {
                ((knots[i + d + 1] - x_clamped) / d2) * work[i + 1]
            } else {
                0.0
            };
            work[i] = left_term + right_term;
        }
    }

    out[..n_basis].copy_from_slice(&work[..n_basis]);
}

/// Build an extended uniform knot vector covering `[domain_min, domain_max]`.
pub fn uniform_knots(grid_size: usize, order: usize, domain_min: f32, domain_max: f32) -> Vec<f32> {
    let step = (domain_max - domain_min) / grid_size as f32;
    let total = grid_size + 2 * order + 1;
    let mut knots = Vec::with_capacity(total);
    for i in 0..total {
        let offset = (i as f32) - (order as f32);
        knots.push(offset.mul_add(step, domain_min));
    }
    knots
}

/// Single KAN layer replacing fixed MLP activations with learnable univariate B-splines.
#[derive(Debug, Clone)]
pub struct KanLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub order: usize,
    pub n_basis: usize,
    pub knots: Vec<f32>,
    /// Layout: `[out_dim, in_dim, n_basis]`.
    pub coeffs: Vec<f32>,
    /// Residual `SiLU` base weights, layout `[out_dim, in_dim]`.
    pub base_weights: Vec<f32>,
    /// Per-edge spline scaling factors, layout `[out_dim, in_dim]`.
    pub spline_scales: Vec<f32>,
}

impl KanLayer {
    /// Construct a KAN layer with zero-initialized spline coefficients and custom base weights.
    pub fn new(in_dim: usize, out_dim: usize, grid_size: usize, order: usize) -> Self {
        let knots = uniform_knots(grid_size, order, -1.0, 1.0);
        let n_basis = knots.len().saturating_sub(order + 1);
        Self {
            in_dim,
            out_dim,
            order,
            n_basis,
            knots,
            coeffs: vec![0.0; out_dim * in_dim * n_basis],
            base_weights: vec![0.0; out_dim * in_dim],
            spline_scales: vec![1.0; out_dim * in_dim],
        }
    }

    /// Evaluate the KAN layer forward pass for one input vector `x` (`len == in_dim`).
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        out.fill(0.0);
        let mut basis = vec![0.0f32; self.n_basis];

        for (i, &xi) in x.iter().enumerate().take(self.in_dim) {
            bspline_basis(xi, &self.knots, self.order, &mut basis);
            let base_act = silu(xi);

            for (o, dst) in out.iter_mut().enumerate().take(self.out_dim) {
                let edge = o * self.in_dim + i;
                let c_slice = &self.coeffs[edge * self.n_basis..(edge + 1) * self.n_basis];
                let mut spline_val = 0.0f32;
                for (&c, &b) in c_slice.iter().zip(basis.iter()) {
                    spline_val = c.mul_add(b, spline_val);
                }
                let contrib = self.base_weights[edge]
                    .mul_add(base_act, self.spline_scales[edge] * spline_val);
                *dst += contrib;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{bspline_basis, uniform_knots, KanLayer};
    use crate::math::silu;

    #[test]
    fn bspline_basis_satisfies_partition_of_unity() {
        let grid_size = 6usize;
        let order = 3usize;
        let knots = uniform_knots(grid_size, order, -1.0, 1.0);
        let n_basis = knots.len() - order - 1;
        let mut basis = vec![0.0f32; n_basis];

        for step in 0..=20 {
            let x = (step as f32).mul_add(0.1, -1.0);
            bspline_basis(x, &knots, order, &mut basis);
            let sum: f32 = basis.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "x={x} sum={sum}");
            assert!(basis.iter().all(|&b| (-1e-6..=1.0 + 1e-6).contains(&b)));
        }
    }

    #[test]
    fn kan_layer_combines_silu_base_and_spline_term() {
        let mut layer = KanLayer::new(1, 1, 4, 3);
        layer.base_weights[0] = 0.5;
        layer.spline_scales[0] = 2.0;
        // Constant spline coeffs = 1.5 -> by partition of unity, spline_val == 1.5 everywhere in domain
        layer.coeffs.fill(1.5);

        let x = [0.25f32];
        let mut out = [0.0f32; 1];
        layer.forward(&x, &mut out);

        let expected = 0.5f32.mul_add(silu(0.25), 2.0 * 1.5);
        assert!(
            (out[0] - expected).abs() < 1e-4,
            "out={} expected={expected}",
            out[0]
        );
    }

    #[test]
    fn bspline_out_of_bounds_clamps_safely() {
        let grid_size = 5usize;
        let order = 3usize;
        let knots = uniform_knots(grid_size, order, 0.0, 1.0);
        let n_basis = grid_size + order;
        let mut basis = vec![0.0f32; n_basis];
        for x in [-10.0f32, -0.001, 0.0, 0.25, 0.5, 0.75, 1.0, 1.001, 10.0] {
            bspline_basis(x, &knots, order, &mut basis);
            assert!(basis.iter().all(|v| v.is_finite() && *v >= -1e-6));
            let sum: f32 = basis.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "x={x} sum={sum}");
        }
    }
}
