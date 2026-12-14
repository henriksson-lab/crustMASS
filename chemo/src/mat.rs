//! Dense column-major matrix with `NaN` as the missing-value marker.
//!
//! Rows are observations and columns are variables. Columns are stored
//! contiguously because most chemometric operations (scaling, `X'u`,
//! deflation) run per variable.

use crate::{ChemoError, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Mat {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Mat { nrows, ncols, data: vec![0.0; nrows * ncols] }
    }

    /// Build from column-major data.
    pub fn from_col_major(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != nrows * ncols {
            return Err(ChemoError::Shape(format!("data length {} != {nrows} x {ncols}", data.len())));
        }
        Ok(Mat { nrows, ncols, data })
    }

    /// Build from row-major data.
    pub fn from_row_major(nrows: usize, ncols: usize, data: &[f64]) -> Result<Self> {
        if data.len() != nrows * ncols {
            return Err(ChemoError::Shape(format!("data length {} != {nrows} x {ncols}", data.len())));
        }
        let mut m = Mat::zeros(nrows, ncols);
        for i in 0..nrows {
            for j in 0..ncols {
                m.data[j * nrows + i] = data[i * ncols + j];
            }
        }
        Ok(m)
    }

    /// Build from a slice of rows.
    pub fn from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Result<Self> {
        let nrows = rows.len();
        let ncols = rows.first().map_or(0, |r| r.as_ref().len());
        let mut m = Mat::zeros(nrows, ncols);
        for (i, r) in rows.iter().enumerate() {
            let r = r.as_ref();
            if r.len() != ncols {
                return Err(ChemoError::Shape(format!("row {i} has {} values, expected {ncols}", r.len())));
            }
            for (j, &v) in r.iter().enumerate() {
                m.data[j * nrows + i] = v;
            }
        }
        Ok(m)
    }

    /// A single-column matrix.
    pub fn from_column(v: &[f64]) -> Self {
        Mat { nrows: v.len(), ncols: 1, data: v.to_vec() }
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[j * self.nrows + i]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[j * self.nrows + i] = v;
    }

    #[inline]
    pub fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.nrows..(j + 1) * self.nrows]
    }

    #[inline]
    pub fn col_mut(&mut self, j: usize) -> &mut [f64] {
        let n = self.nrows;
        &mut self.data[j * n..(j + 1) * n]
    }

    pub fn row(&self, i: usize) -> Vec<f64> {
        (0..self.ncols).map(|j| self.get(i, j)).collect()
    }

    /// Append a column.
    pub fn push_col(&mut self, v: &[f64]) {
        if self.ncols == 0 && self.data.is_empty() {
            self.nrows = v.len();
        }
        assert_eq!(v.len(), self.nrows, "column length mismatch");
        self.data.extend_from_slice(v);
        self.ncols += 1;
    }

    /// An `nrows x 0` matrix to which columns can be pushed.
    pub fn empty(nrows: usize) -> Self {
        Mat { nrows, ncols: 0, data: Vec::new() }
    }

    /// The rows listed in `idx`, in that order.
    pub fn select_rows(&self, idx: &[usize]) -> Mat {
        let mut m = Mat::zeros(idx.len(), self.ncols);
        for j in 0..self.ncols {
            let src = self.col(j);
            let dst = m.col_mut(j);
            for (k, &i) in idx.iter().enumerate() {
                dst[k] = src[i];
            }
        }
        m
    }

    pub fn has_missing(&self) -> bool {
        self.data.iter().any(|v| v.is_nan())
    }

    pub fn count_missing(&self) -> usize {
        self.data.iter().filter(|v| v.is_nan()).count()
    }

    pub fn transpose(&self) -> Mat {
        let mut t = Mat::zeros(self.ncols, self.nrows);
        for j in 0..self.ncols {
            for i in 0..self.nrows {
                t.data[i * self.ncols + j] = self.get(i, j);
            }
        }
        t
    }

    /// Matrix product `self * other` (no missing values expected).
    pub fn matmul(&self, other: &Mat) -> Mat {
        assert_eq!(self.ncols, other.nrows, "matmul shape mismatch");
        let mut out = Mat::zeros(self.nrows, other.ncols);
        for k in 0..other.ncols {
            let o = out.col_mut(k);
            for j in 0..self.ncols {
                let b = other.get(j, k);
                if b != 0.0 {
                    for (oi, &a) in o.iter_mut().zip(self.col(j)) {
                        *oi += a * b;
                    }
                }
            }
        }
        out
    }

    /// Sum of squares of the non-missing entries.
    pub fn sum_sq(&self) -> f64 {
        self.data.iter().filter(|v| !v.is_nan()).map(|v| v * v).sum()
    }
}

/// `X'u` with missing values: for each column `j`,
/// `sum_i x_ij u_i / sum_{i observed} u_i^2`.
/// Without missing values this is `X'u / (u'u)`.
pub(crate) fn xt_u_scaled(x: &Mat, u: &[f64]) -> Vec<f64> {
    let uu: f64 = u.iter().map(|v| v * v).sum();
    (0..x.ncols())
        .map(|j| {
            let mut num = 0.0;
            let mut den = 0.0;
            let mut miss = false;
            for (&xi, &ui) in x.col(j).iter().zip(u) {
                if xi.is_nan() {
                    miss = true;
                } else {
                    num += xi * ui;
                    den += ui * ui;
                }
            }
            let d = if miss { den } else { uu };
            if d > 0.0 {
                num / d
            } else {
                0.0
            }
        })
        .collect()
}

/// How scores `t = Xw` are computed for rows with missing values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MissingScores {
    /// Project on the observed part of the direction and rescale:
    /// `t_i = sum_j x_ij w_j * (w'w) / sum_{j observed} w_j^2`
    /// (NIPALS with missing data, Nelson, Taylor and MacGregor 1996).
    #[default]
    Rescale,
    /// Treat missing entries as zero, `t_i = sum_{j observed} x_ij w_j`,
    /// as R ropls does.
    Zero,
}

/// `Xw`, with missing values handled as `mode` says. Without missing values
/// both modes give exactly `Xw`.
pub(crate) fn x_w(x: &Mat, w: &[f64], mode: MissingScores) -> Vec<f64> {
    let n = x.nrows();
    let mut num = vec![0.0; n];
    if mode == MissingScores::Zero || !x.has_missing() {
        for (j, &wj) in w.iter().enumerate() {
            for (t, &xi) in num.iter_mut().zip(x.col(j)) {
                if !xi.is_nan() {
                    *t += xi * wj;
                }
            }
        }
        return num;
    }
    let ww: f64 = w.iter().map(|v| v * v).sum();
    let mut den = vec![0.0; n];
    for (j, &wj) in w.iter().enumerate() {
        for (i, &xi) in x.col(j).iter().enumerate() {
            if !xi.is_nan() {
                num[i] += xi * wj;
                den[i] += wj * wj;
            }
        }
    }
    num.iter().zip(&den).map(|(&a, &d)| if d > 0.0 { a / d * ww } else { 0.0 }).collect()
}

/// `X -= t p'`, leaving missing entries missing.
pub(crate) fn deflate(x: &mut Mat, t: &[f64], p: &[f64]) {
    for (j, &pj) in p.iter().enumerate() {
        for (xi, &ti) in x.col_mut(j).iter_mut().zip(t) {
            *xi -= ti * pj;
        }
    }
}

/// Sum of squares of `t p'` over the entries where `x` is observed.
pub(crate) fn outer_sum_sq(x: &Mat, t: &[f64], p: &[f64]) -> f64 {
    let mut s = 0.0;
    for (j, &pj) in p.iter().enumerate() {
        for (&xi, &ti) in x.col(j).iter().zip(t) {
            if !xi.is_nan() {
                let v = ti * pj;
                s += v * v;
            }
        }
    }
    s
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn normalize(a: &mut [f64]) {
    let n = norm(a);
    if n > 0.0 {
        a.iter_mut().for_each(|v| *v /= n);
    }
}

/// Solve the square system `A x = b` for every column of `b` by Gaussian
/// elimination with partial pivoting. Returns `None` if `A` is singular.
pub(crate) fn solve(a: &Mat, b: &Mat) -> Option<Mat> {
    let n = a.nrows();
    assert_eq!(n, a.ncols());
    assert_eq!(n, b.nrows());
    let mut m = a.clone();
    let mut r = b.clone();
    for k in 0..n {
        let piv = (k..n).max_by(|&i, &j| m.get(i, k).abs().total_cmp(&m.get(j, k).abs()))?;
        if m.get(piv, k).abs() < 1e-300 {
            return None;
        }
        if piv != k {
            for j in 0..n {
                let (x, y) = (m.get(k, j), m.get(piv, j));
                m.set(k, j, y);
                m.set(piv, j, x);
            }
            for j in 0..r.ncols() {
                let (x, y) = (r.get(k, j), r.get(piv, j));
                r.set(k, j, y);
                r.set(piv, j, x);
            }
        }
        for i in k + 1..n {
            let f = m.get(i, k) / m.get(k, k);
            if f != 0.0 {
                for j in k..n {
                    m.set(i, j, m.get(i, j) - f * m.get(k, j));
                }
                for j in 0..r.ncols() {
                    r.set(i, j, r.get(i, j) - f * r.get(k, j));
                }
            }
        }
    }
    for j in 0..r.ncols() {
        for k in (0..n).rev() {
            let mut s = r.get(k, j);
            for i in k + 1..n {
                s -= m.get(k, i) * r.get(i, j);
            }
            r.set(k, j, s / m.get(k, k));
        }
    }
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_major_roundtrip() {
        let m = Mat::from_row_major(2, 3, &[1., 2., 3., 4., 5., 6.]).unwrap();
        assert_eq!(m.get(1, 2), 6.0);
        assert_eq!(m.col(1), &[2.0, 5.0]);
        assert_eq!(m.transpose().get(2, 1), 6.0);
    }

    #[test]
    fn solve_small() {
        let a = Mat::from_rows(&[[2.0, 1.0], [1.0, 3.0]]).unwrap();
        let b = Mat::from_column(&[3.0, 5.0]);
        let x = solve(&a, &b).unwrap();
        assert!((x.get(0, 0) - 0.8).abs() < 1e-12);
        assert!((x.get(1, 0) - 1.4).abs() < 1e-12);
    }
}
