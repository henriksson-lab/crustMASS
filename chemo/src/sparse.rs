//! Compressed sparse row matrix. Models fitted on it never densify X:
//! centring, scaling and deflation are applied implicitly (see
//! [`ImplicitKernel`]). Zeros are values, not missing.

use std::sync::Arc;

use rayon::prelude::*;

use crate::kernel::{mean_var_from_sums, Data, ImplicitKernel, LinOp};
use crate::mat::{Mat, MissingScores};
use crate::preprocess::ColumnScaler;
use crate::{ChemoError, Result};

#[derive(Debug)]
struct Inner {
    nrows: usize,
    ncols: usize,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
}

/// CSR matrix, cheap to clone (shared storage).
#[derive(Clone, Debug)]
pub struct CsrMat {
    inner: Arc<Inner>,
}

impl CsrMat {
    /// Build from CSR arrays. Column indices within a row need not be sorted
    /// but must be unique.
    pub fn new(nrows: usize, ncols: usize, indptr: Vec<usize>, indices: Vec<u32>, values: Vec<f64>) -> Result<Self> {
        if indptr.len() != nrows + 1 || indptr[0] != 0 || *indptr.last().unwrap() != indices.len() {
            return Err(ChemoError::Shape("invalid CSR row pointer".into()));
        }
        if indices.len() != values.len() {
            return Err(ChemoError::Shape("CSR indices and values differ in length".into()));
        }
        if indptr.windows(2).any(|w| w[0] > w[1]) {
            return Err(ChemoError::Shape("CSR row pointer is not monotone".into()));
        }
        if indices.iter().any(|&j| j as usize >= ncols) {
            return Err(ChemoError::Shape("CSR column index out of range".into()));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(ChemoError::Param("sparse matrices cannot hold missing or infinite values".into()));
        }
        Ok(CsrMat { inner: Arc::new(Inner { nrows, ncols, indptr, indices, values }) })
    }

    /// Build from `(row, col, value)` triplets; duplicates are summed and
    /// explicit zeros dropped.
    pub fn from_triplets(nrows: usize, ncols: usize, triplets: &[(usize, usize, f64)]) -> Result<Self> {
        let mut t: Vec<(usize, usize, f64)> = triplets.to_vec();
        t.sort_by_key(|&(i, j, _)| (i, j));
        let mut indptr = vec![0usize; nrows + 1];
        let mut indices = vec![];
        let mut values: Vec<f64> = vec![];
        let mut last: Option<(usize, usize)> = None;
        for &(i, j, v) in &t {
            if i >= nrows || j >= ncols {
                return Err(ChemoError::Shape(format!("triplet ({i}, {j}) out of range")));
            }
            if last == Some((i, j)) {
                *values.last_mut().unwrap() += v;
            } else {
                indices.push(j as u32);
                values.push(v);
                indptr[i + 1] += 1;
                last = Some((i, j));
            }
        }
        for i in 0..nrows {
            indptr[i + 1] += indptr[i];
        }
        let m = CsrMat::new(nrows, ncols, indptr, indices, values)?;
        Ok(m.drop_zeros())
    }

    /// Sparse copy of a dense matrix (zeros dropped). Missing values are an
    /// error.
    pub fn from_dense(x: &Mat) -> Result<Self> {
        let mut trip = vec![];
        for j in 0..x.ncols() {
            for (i, &v) in x.col(j).iter().enumerate() {
                if v != 0.0 {
                    trip.push((i, j, v));
                }
            }
        }
        Self::from_triplets(x.nrows(), x.ncols(), &trip)
    }

    fn drop_zeros(self) -> Self {
        let a = &self.inner;
        if !a.values.contains(&0.0) {
            return self;
        }
        let mut indptr = vec![0];
        let (mut indices, mut values) = (vec![], vec![]);
        for i in 0..a.nrows {
            for k in a.indptr[i]..a.indptr[i + 1] {
                if a.values[k] != 0.0 {
                    indices.push(a.indices[k]);
                    values.push(a.values[k]);
                }
            }
            indptr.push(indices.len());
        }
        CsrMat { inner: Arc::new(Inner { nrows: a.nrows, ncols: a.ncols, indptr, indices, values }) }
    }

    pub fn nnz(&self) -> usize {
        self.inner.values.len()
    }

    pub fn indptr(&self) -> &[usize] {
        &self.inner.indptr
    }

    pub fn indices(&self) -> &[u32] {
        &self.inner.indices
    }

    pub fn values(&self) -> &[f64] {
        &self.inner.values
    }

    /// The transpose, as a CSR matrix (`ncols x nrows`).
    pub fn transpose(&self) -> CsrMat {
        let a = &self.inner;
        let mut indptr = vec![0usize; a.ncols + 1];
        for &j in &a.indices {
            indptr[j as usize + 1] += 1;
        }
        for j in 0..a.ncols {
            indptr[j + 1] += indptr[j];
        }
        let mut next = indptr.clone();
        let mut indices = vec![0u32; a.indices.len()];
        let mut values = vec![0.0; a.values.len()];
        for i in 0..a.nrows {
            for k in a.indptr[i]..a.indptr[i + 1] {
                let j = a.indices[k] as usize;
                indices[next[j]] = i as u32;
                values[next[j]] = a.values[k];
                next[j] += 1;
            }
        }
        CsrMat { inner: Arc::new(Inner { nrows: a.ncols, ncols: a.nrows, indptr, indices, values }) }
    }

    pub fn to_dense(&self) -> Mat {
        LinOp::rows_dense(self, &(0..self.inner.nrows).collect::<Vec<_>>())
    }

    /// A new matrix with each stored value mapped by `f` (which should map 0
    /// to 0 for the result to mean the same as the dense transform).
    pub fn map_values(&self, f: impl Fn(usize, f64) -> f64 + Sync) -> Self {
        let a = &self.inner;
        let values = a.indices.par_iter().zip(&a.values).map(|(&j, &v)| f(j as usize, v)).collect();
        CsrMat {
            inner: Arc::new(Inner {
                nrows: a.nrows,
                ncols: a.ncols,
                indptr: a.indptr.clone(),
                indices: a.indices.clone(),
                values,
            }),
        }
        .drop_zeros()
    }

    /// A new matrix with each row multiplied by `factors[i]`.
    pub fn scale_rows(&self, factors: &[f64]) -> Self {
        let a = &self.inner;
        let mut values = a.values.clone();
        for i in 0..a.nrows {
            for v in &mut values[a.indptr[i]..a.indptr[i + 1]] {
                *v *= factors[i];
            }
        }
        CsrMat {
            inner: Arc::new(Inner {
                nrows: a.nrows,
                ncols: a.ncols,
                indptr: a.indptr.clone(),
                indices: a.indices.clone(),
                values,
            }),
        }
    }

    /// Row sums.
    pub fn row_sums(&self) -> Vec<f64> {
        let a = &self.inner;
        (0..a.nrows).map(|i| a.values[a.indptr[i]..a.indptr[i + 1]].iter().sum()).collect()
    }

    /// The rows listed in `idx`, as a new sparse matrix.
    pub fn select_rows(&self, idx: &[usize]) -> Self {
        let a = &self.inner;
        let mut indptr = vec![0];
        let (mut indices, mut values) = (vec![], vec![]);
        for &i in idx {
            indices.extend_from_slice(&a.indices[a.indptr[i]..a.indptr[i + 1]]);
            values.extend_from_slice(&a.values[a.indptr[i]..a.indptr[i + 1]]);
            indptr.push(indices.len());
        }
        CsrMat { inner: Arc::new(Inner { nrows: idx.len(), ncols: a.ncols, indptr, indices, values }) }
    }
}

impl LinOp for CsrMat {
    fn nrows(&self) -> usize {
        self.inner.nrows
    }
    fn ncols(&self) -> usize {
        self.inner.ncols
    }
    fn mul(&self, v: &[f64]) -> Vec<f64> {
        let a = &self.inner;
        (0..a.nrows)
            .into_par_iter()
            .with_min_len(256)
            .map(|i| {
                let r = a.indptr[i]..a.indptr[i + 1];
                a.indices[r.clone()].iter().zip(&a.values[r]).map(|(&j, &x)| x * v[j as usize]).sum()
            })
            .collect()
    }
    fn tmul(&self, u: &[f64]) -> Vec<f64> {
        let a = &self.inner;
        let p = a.ncols;
        let chunk = (a.nrows / (rayon::current_num_threads() * 4)).max(256);
        (0..a.nrows)
            .into_par_iter()
            .with_min_len(chunk)
            .fold(
                || vec![0.0; p],
                |mut acc, i| {
                    let ui = u[i];
                    if ui != 0.0 {
                        for k in a.indptr[i]..a.indptr[i + 1] {
                            acc[a.indices[k] as usize] += a.values[k] * ui;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0; p],
                |mut x, y| {
                    x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                    x
                },
            )
    }
    fn row_sum_sq_weighted(&self, wts: &[f64]) -> Vec<f64> {
        let a = &self.inner;
        (0..a.nrows)
            .map(|i| (a.indptr[i]..a.indptr[i + 1]).map(|k| wts[a.indices[k] as usize] * a.values[k].powi(2)).sum())
            .collect()
    }
    fn col_stats(&self, rows: Option<&[usize]>) -> (Vec<f64>, Vec<f64>) {
        let a = &self.inner;
        let mut s1 = vec![0.0; a.ncols];
        let mut s2 = vec![0.0; a.ncols];
        let mut add = |i: usize| {
            for k in a.indptr[i]..a.indptr[i + 1] {
                let j = a.indices[k] as usize;
                s1[j] += a.values[k];
                s2[j] += a.values[k] * a.values[k];
            }
        };
        match rows {
            Some(r) => r.iter().for_each(|&i| add(i)),
            None => (0..a.nrows).for_each(add),
        }
        (s1, s2)
    }
    fn rows_dense(&self, rows: &[usize]) -> Mat {
        let a = &self.inner;
        let mut m = Mat::zeros(rows.len(), a.ncols);
        for (r, &i) in rows.iter().enumerate() {
            for k in a.indptr[i]..a.indptr[i + 1] {
                m.set(r, a.indices[k] as usize, a.values[k]);
            }
        }
        m
    }
}

impl Data for CsrMat {
    type Kernel = ImplicitKernel<CsrMat>;
    fn nrows(&self) -> usize {
        self.inner.nrows
    }
    fn ncols(&self) -> usize {
        self.inner.ncols
    }
    fn column_mean_var(&self) -> (Vec<f64>, Vec<f64>) {
        let (s1, s2) = self.col_stats(None);
        mean_var_from_sums(&s1, &s2, self.inner.nrows)
    }
    fn kernel(&self, scaler: &ColumnScaler, _missing: MissingScores) -> Result<Self::Kernel> {
        if scaler.mean.len() != self.inner.ncols {
            return Err(ChemoError::Shape(format!(
                "matrix has {} columns, scaler was fitted on {}",
                self.inner.ncols,
                scaler.mean.len()
            )));
        }
        Ok(ImplicitKernel::new(self.clone(), scaler))
    }
    fn rows_dense(&self, idx: &[usize]) -> Mat {
        LinOp::rows_dense(self, idx)
    }
}
