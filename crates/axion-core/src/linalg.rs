//! Pillar 1.3 & 1.4: Pure-Rust vectors, distances, and row-major matrices.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

use std::fmt;

/// Error returned on dimension mismatches or singular matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinalgError {
    /// Vector or matrix dimensions do not match the operation.
    ShapeMismatch(String),
    /// Matrix is singular (determinant is zero) and cannot be solved uniquely.
    Singular,
    /// Vector has zero norm where a unit/non-zero vector is required.
    ZeroVector,
}

impl fmt::Display for LinalgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Self::Singular => write!(f, "matrix is singular"),
            Self::ZeroVector => write!(f, "zero-norm vector"),
        }
    }
}

impl std::error::Error for LinalgError {}

/// Dot product of two equal-length vectors.
///
/// # Errors
/// Returns [`LinalgError::ShapeMismatch`] if lengths differ.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64, LinalgError> {
    if a.len() != b.len() {
        return Err(LinalgError::ShapeMismatch(format!(
            "dot: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

/// Euclidean (`L2`) norm of a vector.
#[must_use]
pub fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Euclidean (`L2`) distance between two equal-length vectors.
///
/// # Errors
/// Returns [`LinalgError::ShapeMismatch`] if lengths differ.
pub fn l2_distance(a: &[f64], b: &[f64]) -> Result<f64, LinalgError> {
    if a.len() != b.len() {
        return Err(LinalgError::ShapeMismatch(format!(
            "l2_distance: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum();
    Ok(sum_sq.sqrt())
}

/// Manhattan (`L1`) distance between two equal-length vectors.
///
/// # Errors
/// Returns [`LinalgError::ShapeMismatch`] if lengths differ.
pub fn manhattan_distance(a: &[f64], b: &[f64]) -> Result<f64, LinalgError> {
    if a.len() != b.len() {
        return Err(LinalgError::ShapeMismatch(format!(
            "manhattan_distance: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    Ok(a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum())
}

/// Cosine similarity between two equal-length non-zero vectors.
///
/// # Errors
/// Returns [`LinalgError::ShapeMismatch`] if lengths differ or [`LinalgError::ZeroVector`]
/// if either vector has zero norm.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> Result<f64, LinalgError> {
    let d = dot(a, b)?;
    let na = l2_norm(a);
    let nb = l2_norm(b);
    if na <= 1e-15 || nb <= 1e-15 {
        return Err(LinalgError::ZeroVector);
    }
    Ok(d / (na * nb))
}

/// Row-major dense matrix stored in contiguous memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Construct a matrix from row-major data.
    ///
    /// # Errors
    /// Returns [`LinalgError::ShapeMismatch`] if `data.len() != rows * cols`.
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, LinalgError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| LinalgError::ShapeMismatch("matrix dimensions overflow".to_string()))?;
        if data.len() != expected {
            return Err(LinalgError::ShapeMismatch(format!(
                "expected {expected} elements for {rows}x{cols}, got {}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Option<f64> {
        if r >= self.rows || c >= self.cols {
            return None;
        }
        self.data.get(r * self.cols + c).copied()
    }

    /// Return the transposed matrix (`cols x rows`).
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = vec![0.0; self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                if let (Some(&val), Some(dst)) = (
                    self.data.get(r * self.cols + c),
                    out.get_mut(c * self.rows + r),
                ) {
                    *dst = val;
                }
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }

    /// Matrix multiplication `self * other`.
    ///
    /// # Errors
    /// Returns [`LinalgError::ShapeMismatch`] if `self.cols != other.rows`.
    pub fn matmul(&self, other: &Self) -> Result<Self, LinalgError> {
        if self.cols != other.rows {
            return Err(LinalgError::ShapeMismatch(format!(
                "matmul: {}x{} vs {}x{}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }
        let mut out = vec![0.0; self.rows * other.cols];
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data.get(i * self.cols + k).copied().unwrap_or(0.0);
                for j in 0..other.cols {
                    let b = other.data.get(k * other.cols + j).copied().unwrap_or(0.0);
                    if let Some(dst) = out.get_mut(i * other.cols + j) {
                        *dst = f64::mul_add(a, b, *dst);
                    }
                }
            }
        }
        Ok(Self {
            rows: self.rows,
            cols: other.cols,
            data: out,
        })
    }

    /// Exact determinant for a `2x2` matrix.
    ///
    /// # Errors
    /// Returns [`LinalgError::ShapeMismatch`] if the matrix is not `2x2`.
    pub fn det_2x2(&self) -> Result<f64, LinalgError> {
        if self.rows != 2 || self.cols != 2 {
            return Err(LinalgError::ShapeMismatch(format!(
                "det_2x2 requires 2x2, got {}x{}",
                self.rows, self.cols
            )));
        }
        let a = self.get(0, 0).unwrap_or(0.0);
        let b = self.get(0, 1).unwrap_or(0.0);
        let c = self.get(1, 0).unwrap_or(0.0);
        let d = self.get(1, 1).unwrap_or(0.0);
        Ok(b.mul_add(-c, a * d))
    }

    /// Exact determinant for a `3x3` matrix (cofactor expansion).
    ///
    /// # Errors
    /// Returns [`LinalgError::ShapeMismatch`] if the matrix is not `3x3`.
    pub fn det_3x3(&self) -> Result<f64, LinalgError> {
        if self.rows != 3 || self.cols != 3 {
            return Err(LinalgError::ShapeMismatch(format!(
                "det_3x3 requires 3x3, got {}x{}",
                self.rows, self.cols
            )));
        }
        let g = |r, c| self.get(r, c).unwrap_or(0.0);
        let c0 = g(0, 0) * f64::mul_add(g(1, 2), -g(2, 1), g(1, 1) * g(2, 2));
        let c1 = g(0, 1) * f64::mul_add(g(1, 2), -g(2, 0), g(1, 0) * g(2, 2));
        let c2 = g(0, 2) * f64::mul_add(g(1, 1), -g(2, 0), g(1, 0) * g(2, 1));
        Ok(c0 - c1 + c2)
    }

    /// Solve a `2x2` linear system `Ax = rhs` via Cramer's rule.
    ///
    /// # Errors
    /// Returns [`LinalgError::ShapeMismatch`] if not `2x2` or [`LinalgError::Singular`] if `det == 0`.
    pub fn solve_2x2(&self, rhs: [f64; 2]) -> Result<[f64; 2], LinalgError> {
        let det = self.det_2x2()?;
        if det.abs() <= 1e-12 {
            return Err(LinalgError::Singular);
        }
        let a00 = self.get(0, 0).unwrap_or(0.0);
        let a01 = self.get(0, 1).unwrap_or(0.0);
        let a10 = self.get(1, 0).unwrap_or(0.0);
        let a11 = self.get(1, 1).unwrap_or(0.0);
        let sol_x = a01.mul_add(-rhs[1], rhs[0] * a11) / det;
        let sol_y = rhs[0].mul_add(-a10, a00 * rhs[1]) / det;
        Ok([sol_x, sol_y])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn vector_ops_and_distances() {
        assert_close(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap_or(0.0), 32.0);
        assert_close(l2_norm(&[3.0, 4.0]), 5.0);
        assert_close(l2_distance(&[1.0, 2.0], &[4.0, 6.0]).unwrap_or(0.0), 5.0);
        assert_close(
            manhattan_distance(&[1.0, 2.0], &[4.0, 6.0]).unwrap_or(0.0),
            7.0,
        );
        assert_close(
            cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap_or(1.0),
            0.0,
        );
        assert_close(
            cosine_similarity(&[2.0, 0.0], &[5.0, 0.0]).unwrap_or(0.0),
            1.0,
        );
        assert_eq!(
            cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]),
            Err(LinalgError::ZeroVector)
        );
    }

    #[test]
    fn matrix_ops_det_and_solve() {
        let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Matrix::new(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        if let (Ok(a), Ok(b)) = (a, b) {
            let at = a.transpose();
            assert_eq!((at.rows(), at.cols()), (3, 2));
            assert_close(at.get(2, 1).unwrap_or(0.0), 6.0);
            let c = a.matmul(&b);
            assert!(matches!(
                c,
                Ok(m) if (m.get(0, 0).unwrap_or(0.0) - 58.0).abs() < 1e-9
                    && (m.get(1, 1).unwrap_or(0.0) - 154.0).abs() < 1e-9
            ));
        } else {
            panic!("failed to build valid matrices");
        }

        let m2 = Matrix::new(2, 2, vec![2.0, 1.0, 1.0, 3.0]);
        if let Ok(m2) = m2 {
            assert_close(m2.det_2x2().unwrap_or(0.0), 5.0);
            let sol = m2.solve_2x2([5.0, 10.0]);
            assert!(matches!(
                sol,
                Ok([x, y]) if (x - 1.0).abs() < 1e-9 && (y - 3.0).abs() < 1e-9
            ));
        }

        let m3 = Matrix::new(
            3,
            3,
            vec![6.0, 1.0, 1.0, 4.0, -2.0, 5.0, 2.0, 8.0, 7.0],
        );
        if let Ok(m3) = m3 {
            assert_close(m3.det_3x3().unwrap_or(0.0), -306.0);
        }
    }
}
