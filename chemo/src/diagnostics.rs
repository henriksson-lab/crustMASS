//! Model diagnostics: Hotelling's T2 with its limit and confidence ellipse,
//! distance to the model (DModX), variable-wise R2, and contributions.
//!
//! Formulas follow Eriksson et al., *Multi- and Megavariate Data Analysis*
//! (Umetrics, 2006), appendices on T2 and DModX:
//!
//! - `T2_i = sum_a t_ia^2 / s_a^2` with `s_a^2` the variance of score `a`;
//!   limit `A (N^2 - 1) / (N (N - A)) F(1 - alpha; A, N - A)`.
//! - `s_i = sqrt(sum_k e_ik^2 / (K - A))`,
//!   `s0 = sqrt(sum_ik e_ik^2 / ((N - A - A0)(K - A)))` with `A0 = 1` for
//!   centred data; normalised `DModX_i = s_i / s0`, multiplied for training
//!   observations by `sqrt(N / (N - A - A0))`; limit
//!   `sqrt(F(1 - alpha; K - A, (N - A - A0)(K - A)))`.

use crate::kernel::{Data, Kernel};
use crate::mat::{Mat, MissingScores};
use crate::preprocess::ColumnScaler;
use crate::stats::f_quantile;
use crate::Result;

/// Residual statistics of a fitted model on its training data.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Residuals {
    /// Residual sum of squares per observation (scaled units).
    pub row_ss: Vec<f64>,
    /// Observed values per observation.
    pub row_observed: Vec<usize>,
    /// Residual sum of squares per variable.
    pub col_ss: Vec<f64>,
    /// Total sum of squares per variable before the model.
    pub col_ss_total: Vec<f64>,
}

impl Residuals {
    pub(crate) fn from_kernels<K: Kernel>(before: &K, after: &K) -> Self {
        Residuals {
            row_ss: after.row_sum_sq(),
            row_observed: after.row_observed(),
            col_ss: after.col_sum_sq(),
            col_ss_total: before.col_sum_sq(),
        }
    }
}

/// Scores and residuals of observations projected on a model.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Projection {
    /// All scores (predictive first, then orthogonal for OPLS), `n x A`.
    pub scores: Mat,
    /// Residual sum of squares per observation.
    pub residual_ss: Vec<f64>,
    /// Observed values per observation.
    pub observed: Vec<usize>,
}

/// Interface shared by the latent-variable models (PCA, PLS, OPLS), giving
/// them the same diagnostics.
pub trait LatentModel {
    /// The X scaler.
    fn x_scaler(&self) -> &ColumnScaler;
    /// All training scores (predictive, then orthogonal), `n x A`.
    fn all_scores(&self) -> Mat;
    /// Weights `R` with `T = X_s R` for the undeflated scaled X, `p x A`,
    /// matching [`LatentModel::all_scores`].
    fn projection_weights(&self) -> Mat;
    /// Training residuals.
    fn residuals(&self) -> &Residuals;
    /// Missing-value handling used by the model.
    fn missing(&self) -> MissingScores;
    /// Project new observations: scores and the deflated kernel.
    fn project_kernel<K: Kernel>(&self, k: K) -> (Mat, K);

    fn n_obs(&self) -> usize {
        self.residuals().row_ss.len()
    }
    fn n_vars(&self) -> usize {
        self.residuals().col_ss.len()
    }
    fn n_components_total(&self) -> usize {
        self.all_scores().ncols()
    }

    /// Variance of each training score column (`n - 1`).
    fn score_variance(&self) -> Vec<f64> {
        let t = self.all_scores();
        let n = t.nrows() as f64;
        (0..t.ncols()).map(|a| t.col(a).iter().map(|v| v * v).sum::<f64>() / (n - 1.0)).collect()
    }

    /// Project new (unscaled) observations.
    fn project<D: Data>(&self, x: &D) -> Result<Projection> {
        let k = x.kernel(self.x_scaler(), self.missing())?;
        let (scores, k) = self.project_kernel(k);
        Ok(Projection { scores, residual_ss: k.row_sum_sq(), observed: k.row_observed() })
    }

    /// Hotelling's T2 of the training observations over all components.
    fn hotelling_t2(&self) -> Vec<f64> {
        t2_of(&self.all_scores(), &self.score_variance())
    }

    /// Hotelling's T2 of projected observations.
    fn hotelling_t2_of(&self, p: &Projection) -> Vec<f64> {
        t2_of(&p.scores, &self.score_variance())
    }

    /// T2 limit at significance `alpha` (e.g. 0.05 for the 95% limit).
    fn t2_limit(&self, alpha: f64) -> f64 {
        t2_limit(self.n_obs(), self.n_components_total(), alpha)
    }

    /// Pooled residual standard deviation `s0`.
    fn s0(&self) -> f64 {
        let r = self.residuals();
        let (n, a) = (self.n_obs() as f64, self.n_components_total() as f64);
        let a0 = if self.x_scaler().centred() { 1.0 } else { 0.0 };
        let k = r.row_observed.iter().sum::<usize>() as f64 / n;
        let ss: f64 = r.row_ss.iter().sum();
        (ss / ((n - a - a0) * (k - a))).sqrt()
    }

    /// Absolute DModX (residual standard deviation) of training observations.
    fn dmodx_abs(&self) -> Vec<f64> {
        let r = self.residuals();
        let a = self.n_components_total() as f64;
        r.row_ss.iter().zip(&r.row_observed).map(|(&ss, &k)| (ss / (k as f64 - a)).sqrt()).collect()
    }

    /// Normalised DModX of the training observations.
    fn dmodx(&self) -> Vec<f64> {
        let (n, a) = (self.n_obs() as f64, self.n_components_total() as f64);
        let a0 = if self.x_scaler().centred() { 1.0 } else { 0.0 };
        let v = (n / (n - a - a0)).sqrt();
        let s0 = self.s0();
        self.dmodx_abs().iter().map(|s| s / s0 * v).collect()
    }

    /// Normalised DModX of projected observations (DModX+ in SIMCA terms,
    /// without the training correction factor).
    fn dmodx_of(&self, p: &Projection) -> Vec<f64> {
        let a = self.n_components_total() as f64;
        let s0 = self.s0();
        p.residual_ss.iter().zip(&p.observed).map(|(&ss, &k)| (ss / (k as f64 - a)).sqrt() / s0).collect()
    }

    /// Critical normalised DModX at significance `alpha`.
    fn dmodx_limit(&self, alpha: f64) -> f64 {
        let (n, a) = (self.n_obs() as f64, self.n_components_total() as f64);
        let a0 = if self.x_scaler().centred() { 1.0 } else { 0.0 };
        let k = self.n_vars() as f64;
        f_quantile(1.0 - alpha, k - a, (n - a - a0) * (k - a)).sqrt()
    }

    /// Fraction of each variable's (scaled) sum of squares explained.
    fn r2_per_variable(&self) -> Vec<f64> {
        let r = self.residuals();
        r.col_ss.iter().zip(&r.col_ss_total).map(|(e, t)| if *t > 0.0 { 1.0 - e / t } else { 0.0 }).collect()
    }

    /// Contribution of each variable to each component score of the given
    /// observations: `x_s,ij * r_ja`, so that a row of component `a` sums to
    /// `t_ia`. Returns one `n x p` matrix per component.
    fn score_contributions<D: Data>(&self, x: &D, rows: &[usize]) -> Result<Vec<Mat>> {
        let xs = x.kernel(self.x_scaler(), self.missing())?.dense_rows(rows);
        let r = self.projection_weights();
        Ok((0..r.ncols())
            .map(|a| {
                let mut c = xs.clone();
                for j in 0..c.ncols() {
                    let w = r.get(j, a);
                    c.col_mut(j).iter_mut().for_each(|v| *v = if v.is_nan() { 0.0 } else { *v * w });
                }
                c
            })
            .collect())
    }

    /// Contribution of each variable to Hotelling's T2:
    /// `sum_a (t_ia / s_a^2) x_s,ij r_ja` (sums over `j` to T2).
    fn t2_contributions<D: Data>(&self, x: &D, rows: &[usize]) -> Result<Mat> {
        let per = self.score_contributions(x, rows)?;
        let var = self.score_variance();
        let mut out = Mat::zeros(rows.len(), self.n_vars());
        for (a, c) in per.iter().enumerate() {
            let t: Vec<f64> = (0..rows.len()).map(|i| c.row(i).iter().sum()).collect();
            for j in 0..out.ncols() {
                for i in 0..rows.len() {
                    out.set(i, j, out.get(i, j) + t[i] / var[a] * c.get(i, j));
                }
            }
        }
        Ok(out)
    }

    /// Residuals `e_ij` (scaled units) of the given observations after
    /// projection: the DModX contributions.
    fn residual_contributions<D: Data>(&self, x: &D, rows: &[usize]) -> Result<Mat> {
        let k = x.kernel(self.x_scaler(), self.missing())?;
        let (_, k) = self.project_kernel(k);
        Ok(k.dense_rows(rows))
    }
}

/// Hotelling's T2 from scores and score variances.
pub fn t2_of(scores: &Mat, var: &[f64]) -> Vec<f64> {
    (0..scores.nrows()).map(|i| (0..scores.ncols()).map(|a| scores.get(i, a).powi(2) / var[a]).sum()).collect()
}

/// Hotelling's T2 limit for `n` observations and `a` components.
pub fn t2_limit(n: usize, a: usize, alpha: f64) -> f64 {
    let (n, a) = (n as f64, a as f64);
    a * (n * n - 1.0) / (n * (n - a)) * f_quantile(1.0 - alpha, a, n - a)
}

/// Semi-axes of the Hotelling T2 confidence ellipse in a two-component
/// score plot, given the two score variances.
pub fn t2_ellipse(var_a: f64, var_b: f64, n: usize, alpha: f64) -> (f64, f64) {
    let c = t2_limit(n, 2, alpha);
    ((var_a * c).sqrt(), (var_b * c).sqrt())
}

/// Points on that ellipse (for plotting), `m` points.
pub fn t2_ellipse_points(var_a: f64, var_b: f64, n: usize, alpha: f64, m: usize) -> Vec<(f64, f64)> {
    let (ra, rb) = t2_ellipse(var_a, var_b, n, alpha);
    (0..=m)
        .map(|k| {
            let th = 2.0 * std::f64::consts::PI * k as f64 / m as f64;
            (ra * th.cos(), rb * th.sin())
        })
        .collect()
}
