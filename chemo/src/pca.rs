//! Principal component analysis by NIPALS, with missing values, sparse or GPU
//! data, and cross-validation.

use rayon::prelude::*;

use crate::cv::Folds;
use crate::diagnostics::{LatentModel, Residuals};
use crate::kernel::{Data, Kernel};
use crate::mat::{dot, normalize, Mat, MissingScores};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::{ChemoError, Result};

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PcaOptions {
    /// Number of components; `None` selects them automatically (see
    /// [`Pca::fit`]).
    pub n_components: Option<usize>,
    pub scaling: Scaling,
    /// Row segments for cross-validation; `None` skips it.
    pub folds: Option<Folds>,
    /// Number of interleaved variable groups left out together when
    /// predicting held-out elements in cross-validation.
    pub column_groups: usize,
    /// Smallest Q2 for a component to count as significant in automatic
    /// selection with cross-validation.
    pub min_q2: f64,
    /// Convergence tolerance on the relative change of the scores.
    pub tol: f64,
    pub max_iter: usize,
    /// Score computation for rows with missing values.
    pub missing: MissingScores,
}

impl Default for PcaOptions {
    fn default() -> Self {
        PcaOptions {
            n_components: None,
            scaling: Scaling::UnitVariance,
            folds: Some(Folds::default()),
            column_groups: 7,
            min_q2: 0.0,
            tol: 1e-12,
            max_iter: 10_000,
            missing: MissingScores::default(),
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pca {
    pub scaler: ColumnScaler,
    /// Scores `T` (`n x A`).
    pub scores: Mat,
    /// Loadings `P` (`p x A`), unit norm.
    pub loadings: Mat,
    /// Score variances, `t't / (n - 1)` (eigenvalues of the covariance).
    pub variance: Vec<f64>,
    /// Fraction of the (scaled) sum of squares explained per component.
    pub r2x: Vec<f64>,
    pub r2x_cum: Vec<f64>,
    /// Cross-validated fraction per component, `1 - PRESS_a / RSS_{a-1}`;
    /// empty without cross-validation.
    pub q2: Vec<f64>,
    /// `1 - prod_a (1 - Q2_a)`.
    pub q2_cum: Vec<f64>,
    /// NIPALS iterations per component.
    pub iterations: Vec<usize>,
    /// Sum of squares of the scaled training data.
    pub ss_x: f64,
    pub residuals: Residuals,
    pub missing: MissingScores,
    /// The options the model was fitted with (`n_components` as given).
    /// Models saved before this field existed load with defaults.
    #[cfg_attr(feature = "serde", serde(default))]
    pub options: PcaOptions,
}

/// Maximum number of components tried by automatic selection.
pub const PCA_AUTO_MAX: usize = 10;

impl Pca {
    /// Fit a PCA model. `x` is unscaled (dense with optional missing values,
    /// sparse, or on a GPU); scaling follows `opts.scaling`.
    ///
    /// With `n_components = None` (at most [`PCA_AUTO_MAX`] components):
    /// with cross-validation, components are added while their Q2 exceeds
    /// `opts.min_q2`; without, while each explains more variance than the
    /// average variable (score variance above total variance / number of
    /// variables).
    ///
    /// Cross-validation follows SIMCA: for each component, the full-model
    /// residual matrix is split into row segments; a one-component model is
    /// fitted without each segment, and each held-out element is predicted
    /// from the other variables of its row (variables are left out in
    /// `column_groups` interleaved groups).
    pub fn fit<D: Data>(x: &D, opts: &PcaOptions) -> Result<Pca> {
        Self::fit_with_scaler(x, ColumnScaler::fit_data(x, opts.scaling), opts)
    }

    /// Fit with a given column scaler instead of `opts.scaling` (used for
    /// block-scaled multiblock models).
    pub fn fit_with_scaler<D: Data>(x: &D, scaler: ColumnScaler, opts: &PcaOptions) -> Result<Pca> {
        let (n, p) = (x.nrows(), x.ncols());
        if n < 2 || p < 1 {
            return Err(ChemoError::Shape(format!("PCA needs at least 2 rows and 1 column, got {n} x {p}")));
        }
        let k0 = x.kernel(&scaler, opts.missing)?;
        let ss_x = k0.sum_sq();
        let max_rank = (n - 1).min(p);
        let (target, auto) = match opts.n_components {
            Some(a) if a == 0 || a > max_rank => {
                return Err(ChemoError::Param(format!("n_components must be in 1..={max_rank}")))
            }
            Some(a) => (a, false),
            None => (PCA_AUTO_MAX.min(max_rank), true),
        };
        let splits = match &opts.folds {
            Some(f) => Some(f.splits(n)?),
            None => None,
        };
        let groups = opts.column_groups.clamp(2, p.max(2));
        let mean_var = ss_x / (n - 1) as f64 / p as f64;

        let mut e = k0.clone();
        let mut scores = Mat::empty(n);
        let mut loadings = Mat::empty(p);
        let (mut variance, mut r2x, mut q2, mut iterations) = (vec![], vec![], vec![], vec![]);
        for _ in 0..target {
            let q = splits.as_ref().map(|s| 1.0 - pca_press(&e, s, groups, opts) / e.sum_sq());
            let (t, pl, iter) = nipals_component(&e, opts.tol, opts.max_iter);
            let var = dot(&t, &t) / (n - 1) as f64;
            if auto {
                let keep = match q {
                    Some(q) => q > opts.min_q2,
                    None => var > mean_var,
                };
                if !keep {
                    break;
                }
            }
            r2x.push(e.outer_ss(&t, &pl) / ss_x);
            e.deflate(&t, &pl);
            if let Some(q) = q {
                q2.push(q);
            }
            variance.push(var);
            iterations.push(iter);
            scores.push_col(&t);
            loadings.push_col(&pl);
        }
        if r2x.is_empty() {
            return Err(ChemoError::NoSignificantComponent);
        }
        Ok(Pca {
            residuals: Residuals::from_kernels(&k0, &e),
            scaler,
            scores,
            loadings,
            variance,
            r2x_cum: crate::pls::cumsum(&r2x),
            r2x,
            q2_cum: crate::pls::q2_cumulative(&q2),
            q2,
            iterations,
            ss_x,
            missing: opts.missing,
            options: opts.clone(),
        })
    }

    pub fn n_components(&self) -> usize {
        self.r2x.len()
    }

    /// Scores of new (unscaled) observations. Missing values are allowed.
    pub fn transform<D: Data>(&self, x: &D) -> Result<Mat> {
        Ok(self.project(x)?.scores)
    }
}

impl LatentModel for Pca {
    fn x_scaler(&self) -> &ColumnScaler {
        &self.scaler
    }
    fn all_scores(&self) -> Mat {
        self.scores.clone()
    }
    fn projection_weights(&self) -> Mat {
        // With deflation by t p' and unit, orthogonal p, T = X P.
        self.loadings.clone()
    }
    fn residuals(&self) -> &Residuals {
        &self.residuals
    }
    fn missing(&self) -> MissingScores {
        self.missing
    }
    fn project_kernel<K: Kernel>(&self, mut k: K) -> (Mat, K) {
        let mut t = Mat::empty(k.nrows());
        for a in 0..self.n_components() {
            let p = self.loadings.col(a);
            let ta = k.mul(p);
            k.deflate(&ta, p);
            t.push_col(&ta);
        }
        (t, k)
    }
}

/// One NIPALS principal component of `e`: scores, unit loadings, iterations.
pub(crate) fn nipals_component<K: Kernel>(e: &K, tol: f64, max_iter: usize) -> (Vec<f64>, Vec<f64>, usize) {
    // Start from the column with the largest sum of squares.
    let css = e.col_sum_sq();
    let j0 = (0..css.len()).max_by(|&a, &b| css[a].total_cmp(&css[b])).unwrap_or(0);
    let mut unit = vec![0.0; e.ncols()];
    unit[j0] = 1.0;
    let mut t = e.mul(&unit);
    let mut p = vec![0.0; e.ncols()];
    let mut iter = 0;
    // Without missing values NIPALS is the power method on E'E; a Lanczos
    // start puts it at its fixed point, so it stops after an iteration or two
    // with the same result, also when leading eigenvalues are close. Work in
    // the smaller of the row and column spaces. Each operator application
    // counts as one iteration.
    let (n, m) = (e.nrows(), e.ncols());
    if !e.has_missing() && n.min(m) >= 3 {
        let (dir, ops) = if n <= m {
            let (u, ops) = e
                .top_eigvec(true, &t, tol, max_iter)
                .unwrap_or_else(|| crate::linalg::lanczos_top(|u| e.mul(&e.tmul(u)), &t, tol, max_iter));
            let mut d = e.tmul(&u);
            normalize(&mut d);
            (d, ops)
        } else {
            let v0 = e.tmul(&t);
            e.top_eigvec(false, &v0, tol, max_iter)
                .unwrap_or_else(|| crate::linalg::lanczos_top(|v| e.tmul(&e.mul(v)), &v0, tol, max_iter))
        };
        if dir.iter().all(|v| v.is_finite()) && dot(&dir, &dir) > 0.0 {
            t = e.mul(&dir);
            iter = ops;
        }
    }
    let max_iter = max_iter.max(iter + 2);
    while iter < max_iter {
        iter += 1;
        p = e.tmul_scaled(&t);
        normalize(&mut p);
        let t_new = e.mul(&p);
        let diff: f64 = t_new.iter().zip(&t).map(|(a, b)| (a - b) * (a - b)).sum();
        let tt: f64 = dot(&t_new, &t_new);
        t = t_new;
        if diff <= tol * tol * tt.max(f64::MIN_POSITIVE) {
            break;
        }
    }
    // Sign convention: the largest-magnitude loading is positive.
    if crate::linalg::sign_flip(&p) {
        p.iter_mut().for_each(|v| *v = -*v);
        t.iter_mut().for_each(|v| *v = -*v);
    }
    (t, p, iter)
}

/// PRESS of one new component of `e` (see [`Pca::fit`]).
fn pca_press<K: Kernel>(e: &K, splits: &[(Vec<usize>, Vec<usize>)], groups: usize, opts: &PcaOptions) -> f64 {
    let p = e.ncols();
    let group_of: Vec<usize> = (0..p).map(|j| j % groups).collect();
    splits
        .par_iter()
        .map(|(train, test)| {
            let (_, pl, _) = nipals_component(&e.select_rows(train), opts.tol, opts.max_iter);
            // Held-out rows in chunks of about 32 MB, so sparse or GPU data are
            // never densified whole.
            let chunk = (4_000_000 / p.max(1)).max(1);
            let mut press = 0.0;
            for rows in test.chunks(chunk) {
                let xt = e.dense_rows(rows);
                for i in 0..xt.nrows() {
                    // Per group: sums over observed j of p_j x_j and p_j^2.
                    let mut px = vec![0.0; groups];
                    let mut pp = vec![0.0; groups];
                    for j in 0..p {
                        let v = xt.get(i, j);
                        if !v.is_nan() {
                            px[group_of[j]] += pl[j] * v;
                            pp[group_of[j]] += pl[j] * pl[j];
                        }
                    }
                    let (spx, spp): (f64, f64) = (px.iter().sum(), pp.iter().sum());
                    for j in 0..p {
                        let v = xt.get(i, j);
                        if v.is_nan() {
                            continue;
                        }
                        let g = group_of[j];
                        let den = spp - pp[g];
                        let t = if den > 1e-12 { (spx - px[g]) / den } else { 0.0 };
                        press += (v - t * pl[j]).powi(2);
                    }
                }
            }
            press
        })
        .sum()
}
