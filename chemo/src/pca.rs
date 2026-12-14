//! Principal component analysis by NIPALS, with missing values.

use crate::mat::{deflate, normalize, outer_sum_sq, x_w, xt_u_scaled, Mat, MissingScores};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::{ChemoError, Result};

#[derive(Clone, Debug)]
pub struct PcaOptions {
    /// Number of components; `None` selects them automatically (see
    /// [`Pca::fit`]).
    pub n_components: Option<usize>,
    pub scaling: Scaling,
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
            tol: 1e-12,
            max_iter: 10_000,
            missing: MissingScores::default(),
        }
    }
}

#[derive(Clone, Debug)]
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
    /// NIPALS iterations per component.
    pub iterations: Vec<usize>,
    /// Sum of squares of the scaled training data.
    pub ss_x: f64,
    pub missing: MissingScores,
}

/// Maximum number of components tried by automatic selection.
pub const PCA_AUTO_MAX: usize = 10;

impl Pca {
    /// Fit a PCA model. `x` is unscaled; scaling follows `opts.scaling`.
    ///
    /// With `n_components = None`, components are extracted (at most
    /// [`PCA_AUTO_MAX`]) while each explains more variance than the average
    /// variable does (the Kaiser rule generalised to any scaling: score
    /// variance above total variance / number of variables).
    pub fn fit(x: &Mat, opts: &PcaOptions) -> Result<Pca> {
        let (n, p) = (x.nrows(), x.ncols());
        if n < 2 || p < 1 {
            return Err(ChemoError::Shape(format!("PCA needs at least 2 rows and 1 column, got {n} x {p}")));
        }
        let scaler = ColumnScaler::fit(x, opts.scaling);
        let xs = scaler.transform(x)?;
        let ss_x = xs.sum_sq();
        let max_rank = (n - 1).min(p);
        let (target, auto) = match opts.n_components {
            Some(a) if a == 0 || a > max_rank => {
                return Err(ChemoError::Param(format!("n_components must be in 1..={max_rank}")))
            }
            Some(a) => (a, false),
            None => (PCA_AUTO_MAX.min(max_rank), true),
        };
        let mean_var = ss_x / (n - 1) as f64 / p as f64;

        let mut e = xs;
        let mut model = Pca {
            scaler,
            scores: Mat::empty(n),
            loadings: Mat::empty(p),
            variance: vec![],
            r2x: vec![],
            r2x_cum: vec![],
            iterations: vec![],
            ss_x,
            missing: opts.missing,
        };
        for _ in 0..target {
            let (t, pl, iter) = nipals_component(&e, opts.tol, opts.max_iter, opts.missing);
            let var = t.iter().map(|v| v * v).sum::<f64>() / (n - 1) as f64;
            if auto && var <= mean_var {
                break;
            }
            let ss = outer_sum_sq(&e, &t, &pl);
            deflate(&mut e, &t, &pl);
            let r2 = ss / ss_x;
            model.r2x_cum.push(model.r2x_cum.last().copied().unwrap_or(0.0) + r2);
            model.r2x.push(r2);
            model.variance.push(var);
            model.iterations.push(iter);
            model.scores.push_col(&t);
            model.loadings.push_col(&pl);
        }
        if model.r2x.is_empty() {
            return Err(ChemoError::NoSignificantComponent);
        }
        Ok(model)
    }

    pub fn n_components(&self) -> usize {
        self.r2x.len()
    }

    /// Scores of new (unscaled) observations. Missing values are allowed.
    pub fn transform(&self, x: &Mat) -> Result<Mat> {
        let mut e = self.scaler.transform(x)?;
        let mut t = Mat::empty(x.nrows());
        for a in 0..self.n_components() {
            let p = self.loadings.col(a);
            let ta = x_w(&e, p, self.missing);
            deflate(&mut e, &ta, p);
            t.push_col(&ta);
        }
        Ok(t)
    }
}

/// One NIPALS principal component of `e`: scores, unit loadings, iterations.
pub(crate) fn nipals_component(e: &Mat, tol: f64, max_iter: usize, mode: MissingScores) -> (Vec<f64>, Vec<f64>, usize) {
    // Start from the column with the largest sum of squares.
    let j0 = (0..e.ncols()).max_by(|&a, &b| col_ss(e, a).total_cmp(&col_ss(e, b))).unwrap_or(0);
    let mut t: Vec<f64> = e.col(j0).iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
    let mut p = vec![0.0; e.ncols()];
    let mut iter = 0;
    while iter < max_iter {
        iter += 1;
        p = xt_u_scaled(e, &t);
        normalize(&mut p);
        let t_new = x_w(e, &p, mode);
        let diff: f64 = t_new.iter().zip(&t).map(|(a, b)| (a - b) * (a - b)).sum();
        let tt: f64 = t_new.iter().map(|v| v * v).sum();
        t = t_new;
        if diff <= tol * tol * tt.max(f64::MIN_POSITIVE) {
            break;
        }
    }
    (t, p, iter)
}

fn col_ss(e: &Mat, j: usize) -> f64 {
    e.col(j).iter().filter(|v| !v.is_nan()).map(|v| v * v).sum()
}
