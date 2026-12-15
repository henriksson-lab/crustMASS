//! The interface between the algorithms and the data.
//!
//! NIPALS-type algorithms touch X only through a few operations on the scaled
//! and progressively deflated matrix `E`: `E w`, `E'u`, deflation `E -= t p'`
//! and sums of squares. [`Kernel`] is that interface. Two implementations:
//!
//! - [`DenseKernel`]: an explicit dense copy of the scaled matrix, deflated in
//!   place, with missing values (`NaN`) handled per element. The default for
//!   [`Mat`].
//! - [`ImplicitKernel`]: never forms `E`. It keeps the raw matrix behind a
//!   [`LinOp`] (sparse CSR, a GPU matrix, ...) and applies centring, scaling
//!   and deflation as rank-one corrections, so sparsity is preserved and the
//!   matrix can live on a device. No missing values.
//!
//! Models accept any [`Data`], which says how to build its kernel.

use std::sync::Arc;

use rayon::prelude::*;

use crate::mat::{self, dot, Mat, MissingScores};
use crate::preprocess::ColumnScaler;
use crate::Result;

/// Operations on the scaled, deflated data matrix `E` (`n x p`).
pub trait Kernel: Clone + Send + Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    /// `E w`. With missing values, per [`MissingScores`].
    fn mul(&self, w: &[f64]) -> Vec<f64>;
    /// `E'u`, missing entries counting as zero.
    fn tmul(&self, u: &[f64]) -> Vec<f64>;
    /// `E'u / u'u`; with missing values each column uses the sum of `u_i^2`
    /// over its observed rows.
    fn tmul_scaled(&self, u: &[f64]) -> Vec<f64> {
        let uu = dot(u, u);
        self.tmul(u).into_iter().map(|v| if uu > 0.0 { v / uu } else { 0.0 }).collect()
    }
    /// `E -= t p'`.
    fn deflate(&mut self, t: &[f64], p: &[f64]);
    /// Sum of squares of `t p'` over the observed entries.
    fn outer_ss(&self, t: &[f64], p: &[f64]) -> f64 {
        dot(t, t) * dot(p, p)
    }
    /// Sum of squares of `E` (observed entries).
    fn sum_sq(&self) -> f64;
    /// Sum of squares of each row of `E`.
    fn row_sum_sq(&self) -> Vec<f64>;
    /// Sum of squares of each column of `E`.
    fn col_sum_sq(&self) -> Vec<f64>;
    /// Number of observed entries in each row.
    fn row_observed(&self) -> Vec<usize> {
        vec![self.ncols(); self.nrows()]
    }
    /// Number of observed entries in each column.
    fn col_observed(&self) -> Vec<usize> {
        vec![self.nrows(); self.ncols()]
    }
    /// Whether `E` has missing values (only dense kernels can).
    fn has_missing(&self) -> bool {
        false
    }
    /// Leading unit eigenvector of `E'E` (or of `EE'` with `row_space`) by
    /// Lanczos from `v0`, with the number of operator applications, when
    /// the kernel can compute it on its own device; `None` otherwise.
    #[doc(hidden)]
    fn top_eigvec(&self, _row_space: bool, _v0: &[f64], _tol: f64, _max_ops: usize) -> Option<(Vec<f64>, usize)> {
        None
    }
    /// The kernel restricted to the given rows (deflations included).
    fn select_rows(&self, idx: &[usize]) -> Self;
    /// The given rows of `E` as a dense matrix.
    fn dense_rows(&self, idx: &[usize]) -> Mat;
}

/// Something a model can be fitted on or applied to.
pub trait Data: Sync {
    type Kernel: Kernel;
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    /// Column means and sample variances (`n - 1`), skipping missing values.
    fn column_mean_var(&self) -> (Vec<f64>, Vec<f64>);
    /// The kernel of the scaled matrix.
    fn kernel(&self, scaler: &ColumnScaler, missing: MissingScores) -> Result<Self::Kernel>;
    /// The given rows as a dense, unscaled matrix.
    fn rows_dense(&self, idx: &[usize]) -> Mat;
}

// ---------------------------------------------------------------- dense

/// Explicit dense kernel, missing-value aware.
#[derive(Clone, Debug)]
pub struct DenseKernel {
    x: Mat,
    mode: MissingScores,
    missing: bool,
}

impl DenseKernel {
    pub fn new(x: Mat, mode: MissingScores) -> Self {
        let missing = x.has_missing();
        DenseKernel { x, mode, missing }
    }

    pub fn matrix(&self) -> &Mat {
        &self.x
    }
}

impl Kernel for DenseKernel {
    fn nrows(&self) -> usize {
        self.x.nrows()
    }
    fn ncols(&self) -> usize {
        self.x.ncols()
    }
    fn mul(&self, w: &[f64]) -> Vec<f64> {
        if self.missing {
            mat::x_w(&self.x, w, self.mode)
        } else {
            mat::x_w_complete(&self.x, w)
        }
    }
    fn tmul(&self, u: &[f64]) -> Vec<f64> {
        if !self.missing {
            return mat::xt_u_complete(&self.x, u);
        }
        (0..self.x.ncols())
            .into_par_iter()
            .with_min_len(64)
            .map(|j| self.x.col(j).iter().zip(u).filter(|(x, _)| !x.is_nan()).map(|(x, u)| x * u).sum())
            .collect()
    }
    fn tmul_scaled(&self, u: &[f64]) -> Vec<f64> {
        if self.missing {
            mat::xt_u_scaled(&self.x, u)
        } else {
            let uu = dot(u, u);
            mat::xt_u_complete(&self.x, u).into_iter().map(|v| if uu > 0.0 { v / uu } else { 0.0 }).collect()
        }
    }
    fn has_missing(&self) -> bool {
        self.missing
    }
    fn deflate(&mut self, t: &[f64], p: &[f64]) {
        mat::deflate(&mut self.x, t, p);
        // Deflation keeps NaN as NaN, so the missing flag is unchanged.
    }
    fn outer_ss(&self, t: &[f64], p: &[f64]) -> f64 {
        if self.missing {
            mat::outer_sum_sq(&self.x, t, p)
        } else {
            dot(t, t) * dot(p, p)
        }
    }
    fn sum_sq(&self) -> f64 {
        self.col_sum_sq().iter().sum()
    }
    fn row_sum_sq(&self) -> Vec<f64> {
        let n = self.x.nrows();
        (0..self.x.ncols())
            .into_par_iter()
            .with_min_len(64)
            .fold(
                || vec![0.0; n],
                |mut r, j| {
                    for (ri, &v) in r.iter_mut().zip(self.x.col(j)) {
                        if !v.is_nan() {
                            *ri += v * v;
                        }
                    }
                    r
                },
            )
            .reduce(|| vec![0.0; n], add_vecs)
    }
    fn col_sum_sq(&self) -> Vec<f64> {
        (0..self.x.ncols())
            .into_par_iter()
            .with_min_len(64)
            .map(|j| self.x.col(j).iter().filter(|v| !v.is_nan()).map(|v| v * v).sum())
            .collect()
    }
    fn row_observed(&self) -> Vec<usize> {
        if !self.missing {
            return vec![self.x.ncols(); self.x.nrows()];
        }
        let mut r = vec![0; self.x.nrows()];
        for j in 0..self.x.ncols() {
            for (ri, v) in r.iter_mut().zip(self.x.col(j)) {
                if !v.is_nan() {
                    *ri += 1;
                }
            }
        }
        r
    }
    fn col_observed(&self) -> Vec<usize> {
        (0..self.x.ncols()).map(|j| self.x.col(j).iter().filter(|v| !v.is_nan()).count()).collect()
    }
    fn select_rows(&self, idx: &[usize]) -> Self {
        DenseKernel::new(self.x.select_rows(idx), self.mode)
    }
    fn dense_rows(&self, idx: &[usize]) -> Mat {
        self.x.select_rows(idx)
    }
}

impl Data for Mat {
    type Kernel = DenseKernel;
    fn nrows(&self) -> usize {
        Mat::nrows(self)
    }
    fn ncols(&self) -> usize {
        Mat::ncols(self)
    }
    fn column_mean_var(&self) -> (Vec<f64>, Vec<f64>) {
        (0..Mat::ncols(self)).map(|j| crate::preprocess::mean_var(self.col(j))).unzip()
    }
    fn kernel(&self, scaler: &ColumnScaler, missing: MissingScores) -> Result<DenseKernel> {
        if self.as_slice().iter().any(|v| v.is_infinite()) {
            return Err(crate::ChemoError::Domain("X has infinite values (use NaN for missing values)".into()));
        }
        Ok(DenseKernel::new(scaler.transform(self)?, missing))
    }
    fn rows_dense(&self, idx: &[usize]) -> Mat {
        self.select_rows(idx)
    }
}

// ---------------------------------------------------------------- implicit

/// Raw (unscaled) matrix products, for matrices that should not be densified
/// or copied: sparse matrices, matrices on a GPU. No missing values.
pub trait LinOp: Clone + Send + Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    /// `X v`.
    fn mul(&self, v: &[f64]) -> Vec<f64>;
    /// `X'u`.
    fn tmul(&self, u: &[f64]) -> Vec<f64>;
    /// For each row, `sum_j wts_j x_ij^2`.
    fn row_sum_sq_weighted(&self, wts: &[f64]) -> Vec<f64>;
    /// Column sums and column sums of squares over `rows` (all rows if
    /// `None`).
    fn col_stats(&self, rows: Option<&[usize]>) -> (Vec<f64>, Vec<f64>);
    /// The given rows, dense.
    fn rows_dense(&self, rows: &[usize]) -> Mat;
    /// [`Kernel::top_eigvec`] of the implicit kernel described by `parts`,
    /// for operators that keep the whole Lanczos iteration on a device.
    #[doc(hidden)]
    fn gram_top_eigvec(
        &self,
        _parts: &ImplicitParts,
        _row_space: bool,
        _v0: &[f64],
        _tol: f64,
        _max_ops: usize,
    ) -> Option<(Vec<f64>, usize)> {
        None
    }
}

/// `E = (X - 1 m') diag(inv_scale) - sum_k t_k p_k'` restricted to `rows`
/// (all rows if `None`); `t_k` has one entry per selected row.
#[doc(hidden)]
pub struct ImplicitParts<'a> {
    pub rows: Option<&'a [usize]>,
    pub mean: &'a [f64],
    pub inv_scale: &'a [f64],
    pub t: &'a [Vec<f64>],
    pub p: &'a [Vec<f64>],
}

/// A kernel that applies centring, scaling and deflation implicitly:
/// `E = (X - 1 m') S^-1 - sum_k t_k p_k'`, restricted to a subset of rows.
#[derive(Clone)]
pub struct ImplicitKernel<L: LinOp> {
    op: L,
    rows: Option<Arc<Vec<usize>>>,
    mean: Arc<Vec<f64>>,
    inv_scale: Arc<Vec<f64>>,
    t: Vec<Vec<f64>>,
    p: Vec<Vec<f64>>,
    ss: f64,
}

impl<L: LinOp> ImplicitKernel<L> {
    pub fn new(op: L, scaler: &ColumnScaler) -> Self {
        let mut k = ImplicitKernel {
            op,
            rows: None,
            mean: Arc::new(scaler.mean.clone()),
            inv_scale: Arc::new(scaler.scale.iter().map(|s| 1.0 / s).collect()),
            t: vec![],
            p: vec![],
            ss: 0.0,
        };
        k.ss = k.base_col_ss().iter().sum();
        k
    }

    fn n(&self) -> usize {
        self.rows.as_ref().map_or(self.op.nrows(), |r| r.len())
    }

    /// Scaled, centred but undeflated `X_s w`.
    fn base_mul(&self, w: &[f64]) -> Vec<f64> {
        let v: Vec<f64> = w.iter().zip(self.inv_scale.iter()).map(|(a, b)| a * b).collect();
        let c = dot(&self.mean, &v);
        let full = self.op.mul(&v);
        match &self.rows {
            Some(r) => r.iter().map(|&i| full[i] - c).collect(),
            None => full.into_iter().map(|y| y - c).collect(),
        }
    }

    /// Scaled, centred but undeflated `X_s'u`.
    fn base_tmul(&self, u: &[f64]) -> Vec<f64> {
        let su: f64 = u.iter().sum();
        let g = match &self.rows {
            Some(r) => {
                let mut full = vec![0.0; self.op.nrows()];
                for (&i, &ui) in r.iter().zip(u) {
                    full[i] = ui;
                }
                self.op.tmul(&full)
            }
            None => self.op.tmul(u),
        };
        g.iter().zip(self.mean.iter()).zip(self.inv_scale.iter()).map(|((g, m), s)| (g - m * su) * s).collect()
    }

    fn base_col_ss(&self) -> Vec<f64> {
        let (s1, s2) = self.op.col_stats(self.rows.as_ref().map(|r| r.as_slice()));
        let n = self.n() as f64;
        (0..s1.len())
            .map(|j| {
                let (m, s) = (self.mean[j], self.inv_scale[j]);
                (s2[j] - 2.0 * m * s1[j] + n * m * m).max(0.0) * s * s
            })
            .collect()
    }
}

impl<L: LinOp> Kernel for ImplicitKernel<L> {
    fn nrows(&self) -> usize {
        self.n()
    }
    fn ncols(&self) -> usize {
        self.op.ncols()
    }
    fn mul(&self, w: &[f64]) -> Vec<f64> {
        let mut y = self.base_mul(w);
        for (t, p) in self.t.iter().zip(&self.p) {
            let c = dot(p, w);
            y.iter_mut().zip(t).for_each(|(a, b)| *a -= c * b);
        }
        y
    }
    fn tmul(&self, u: &[f64]) -> Vec<f64> {
        let mut r = self.base_tmul(u);
        for (t, p) in self.t.iter().zip(&self.p) {
            let c = dot(t, u);
            r.iter_mut().zip(p).for_each(|(a, b)| *a -= c * b);
        }
        r
    }
    fn top_eigvec(&self, row_space: bool, v0: &[f64], tol: f64, max_ops: usize) -> Option<(Vec<f64>, usize)> {
        let parts = ImplicitParts {
            rows: self.rows.as_ref().map(|r| r.as_slice()),
            mean: &self.mean,
            inv_scale: &self.inv_scale,
            t: &self.t,
            p: &self.p,
        };
        self.op.gram_top_eigvec(&parts, row_space, v0, tol, max_ops)
    }
    fn deflate(&mut self, t: &[f64], p: &[f64]) {
        // ||E - t p'||^2 = ||E||^2 - 2 p'E't + (t't)(p'p)
        let etp = dot(&self.tmul(t), p);
        self.ss += -2.0 * etp + dot(t, t) * dot(p, p);
        self.ss = self.ss.max(0.0);
        self.t.push(t.to_vec());
        self.p.push(p.to_vec());
    }
    fn sum_sq(&self) -> f64 {
        self.ss
    }
    fn row_sum_sq(&self) -> Vec<f64> {
        // ||x_si||^2 = sum_j s_j^2 x_ij^2 - 2 sum_j s_j^2 m_j x_ij + sum_j s_j^2 m_j^2
        let s2: Vec<f64> = self.inv_scale.iter().map(|s| s * s).collect();
        let ms2: Vec<f64> = self.mean.iter().zip(&s2).map(|(m, s)| m * s).collect();
        let c: f64 = self.mean.iter().zip(&ms2).map(|(m, ms)| m * ms).sum();
        let a = self.op.row_sum_sq_weighted(&s2);
        let b = self.op.mul(&ms2);
        let idx: Vec<usize> = match &self.rows {
            Some(r) => r.to_vec(),
            None => (0..self.op.nrows()).collect(),
        };
        let mut out: Vec<f64> = idx.iter().map(|&i| a[i] - 2.0 * b[i] + c).collect();
        let k = self.t.len();
        if k > 0 {
            let xp: Vec<Vec<f64>> = self.p.iter().map(|p| self.base_mul(p)).collect();
            let pp: Vec<Vec<f64>> = (0..k).map(|a| (0..k).map(|b| dot(&self.p[a], &self.p[b])).collect()).collect();
            for (i, o) in out.iter_mut().enumerate() {
                let mut s = 0.0;
                for a in 0..k {
                    s -= 2.0 * self.t[a][i] * xp[a][i];
                    for b in 0..k {
                        s += self.t[a][i] * self.t[b][i] * pp[a][b];
                    }
                }
                *o += s;
            }
        }
        out.into_iter().map(|v| v.max(0.0)).collect()
    }
    fn col_sum_sq(&self) -> Vec<f64> {
        let mut out = self.base_col_ss();
        let k = self.t.len();
        if k > 0 {
            let xt: Vec<Vec<f64>> = self.t.iter().map(|t| self.base_tmul(t)).collect();
            let tt: Vec<Vec<f64>> = (0..k).map(|a| (0..k).map(|b| dot(&self.t[a], &self.t[b])).collect()).collect();
            for (j, o) in out.iter_mut().enumerate() {
                let mut s = 0.0;
                for a in 0..k {
                    s -= 2.0 * self.p[a][j] * xt[a][j];
                    for b in 0..k {
                        s += self.p[a][j] * self.p[b][j] * tt[a][b];
                    }
                }
                *o = (*o + s).max(0.0);
            }
        }
        out
    }
    fn select_rows(&self, idx: &[usize]) -> Self {
        let global: Vec<usize> = match &self.rows {
            Some(r) => idx.iter().map(|&i| r[i]).collect(),
            None => idx.to_vec(),
        };
        let mut k = ImplicitKernel {
            op: self.op.clone(),
            rows: Some(Arc::new(global)),
            mean: self.mean.clone(),
            inv_scale: self.inv_scale.clone(),
            t: vec![],
            p: vec![],
            ss: 0.0,
        };
        k.ss = k.base_col_ss().iter().sum();
        for (t, p) in self.t.iter().zip(&self.p) {
            let ts: Vec<f64> = idx.iter().map(|&i| t[i]).collect();
            k.deflate(&ts, p);
        }
        k
    }
    fn dense_rows(&self, idx: &[usize]) -> Mat {
        let global: Vec<usize> = match &self.rows {
            Some(r) => idx.iter().map(|&i| r[i]).collect(),
            None => idx.to_vec(),
        };
        let mut m = self.op.rows_dense(&global);
        for j in 0..m.ncols() {
            let (mu, s) = (self.mean[j], self.inv_scale[j]);
            for (r, v) in m.col_mut(j).iter_mut().enumerate() {
                let mut e = (*v - mu) * s;
                for (t, p) in self.t.iter().zip(&self.p) {
                    e -= t[idx[r]] * p[j];
                }
                *v = e;
            }
        }
        m
    }
}

fn add_vecs(mut a: Vec<f64>, b: Vec<f64>) -> Vec<f64> {
    a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
    a
}

/// Column means and variances from column sums and sums of squares.
pub(crate) fn mean_var_from_sums(s1: &[f64], s2: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let nf = n as f64;
    s1.iter()
        .zip(s2)
        .map(|(&a, &b)| {
            let m = a / nf;
            let v = if n > 1 { ((b - nf * m * m) / (nf - 1.0)).max(0.0) } else { f64::NAN };
            (m, v)
        })
        .unzip()
}
