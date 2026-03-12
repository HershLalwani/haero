//! Core math types and utilities for CFD computations.

use nalgebra::{Matrix3, Vector3};

/// A 3D vector alias using f64 precision.
pub type Vec3 = Vector3<f64>;
/// A 3x3 matrix alias.
pub type Mat3 = Matrix3<f64>;

/// Compute the cross product of two vectors.
#[inline]
pub fn cross(a: &Vec3, b: &Vec3) -> Vec3 {
    a.cross(b)
}

/// Compute the dot product of two vectors.
#[inline]
pub fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a.dot(b)
}

/// Linear interpolation between two values.
#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + t * (b - a)
}

/// Linear interpolation between two Vec3 values.
#[inline]
pub fn lerp_vec3(a: &Vec3, b: &Vec3, t: f64) -> Vec3 {
    a + t * (b - a)
}

/// Clamp a value to a range.
#[inline]
pub fn clamp(val: f64, min: f64, max: f64) -> f64 {
    val.max(min).min(max)
}

/// Sparse matrix in CSR format for pressure Poisson equation.
#[derive(Debug, Clone)]
pub struct SparseMatrix {
    pub nrows: usize,
    pub ncols: usize,
    /// Row pointers (length nrows + 1).
    pub row_ptr: Vec<usize>,
    /// Column indices.
    pub col_idx: Vec<usize>,
    /// Values.
    pub values: Vec<f64>,
}

impl SparseMatrix {
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            row_ptr: vec![0; nrows + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Build from triplets (row, col, value). Assumes sorted by row, then col.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &mut Vec<(usize, usize, f64)>,
    ) -> Self {
        triplets.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut row_ptr = vec![0usize; nrows + 1];
        let mut col_idx = Vec::with_capacity(triplets.len());
        let mut values = Vec::with_capacity(triplets.len());

        for &(r, c, v) in triplets.iter() {
            row_ptr[r + 1] += 1;
            col_idx.push(c);
            values.push(v);
        }
        for i in 0..nrows {
            row_ptr[i + 1] += row_ptr[i];
        }

        Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Sparse matrix-vector multiply: y = A * x.
    pub fn mul_vec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols);
        assert_eq!(y.len(), self.nrows);
        for i in 0..self.nrows {
            let mut sum = 0.0;
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += self.values[idx] * x[self.col_idx[idx]];
            }
            y[i] = sum;
        }
    }
}

/// Conjugate Gradient solver for symmetric positive-definite systems.
pub fn conjugate_gradient(
    a: &SparseMatrix,
    b: &[f64],
    x: &mut [f64],
    max_iter: usize,
    tol: f64,
) -> (usize, f64) {
    let n = b.len();
    let mut r = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut ap = vec![0.0; n];

    // r = b - A*x
    a.mul_vec(x, &mut r);
    for i in 0..n {
        r[i] = b[i] - r[i];
    }
    p.copy_from_slice(&r);

    let mut rs_old: f64 = r.iter().map(|&ri| ri * ri).sum();

    for iter in 0..max_iter {
        if rs_old.sqrt() < tol {
            return (iter, rs_old.sqrt());
        }

        a.mul_vec(&p, &mut ap);
        let p_ap: f64 = p.iter().zip(ap.iter()).map(|(&pi, &api)| pi * api).sum();
        if p_ap.abs() < 1e-30 {
            return (iter, rs_old.sqrt());
        }
        let alpha = rs_old / p_ap;

        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        let rs_new: f64 = r.iter().map(|&ri| ri * ri).sum();
        let beta = rs_new / rs_old;

        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }

    (max_iter, rs_old.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lerp() {
        assert!((lerp(0.0, 1.0, 0.5) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_cg_simple() {
        // Solve 2x2 system: [[4,1],[1,3]] * x = [1, 2]
        // Solution: x = [1/11, 7/11]
        let mut triplets = vec![(0, 0, 4.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)];
        let a = SparseMatrix::from_triplets(2, 2, &mut triplets);
        let b = vec![1.0, 2.0];
        let mut x = vec![0.0, 0.0];
        conjugate_gradient(&a, &b, &mut x, 100, 1e-10);
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-8);
        assert!((x[1] - 7.0 / 11.0).abs() < 1e-8);
    }
}
