//! Variable importance from the regression vector of a PLS or OPLS model:
//! the selectivity ratio and significance multivariate correlation.
//!
//! Both split each scaled X variable into a part explained by the model's
//! predictor and a residual, and differ in how the explained part is
//! formed. With `b` the regression vector for one response (scaled units):
//!
//! - **Selectivity ratio** (target projection; Kvalheim & Karstang 1989,
//!   Rajalahti et al. 2009): the target-projected score
//!   `t_TP = X b / |b|` and loading `p_TP = X't_TP / t_TP't_TP`, i.e. each
//!   variable regressed on `t_TP`. `SR_j = |t_TP p_TP,j|^2 / |e_j|^2`.
//!   Rajalahti et al. compare it with `F(1 - alpha; N - 1, N - 2)`.
//!   For an OPLS model `t_TP` is proportional to the predictive score.
//! - **sMC** (Tran et al. 2014): the explained part is `X b b' / |b|^2`, the
//!   projection of each observation onto `b`, so a variable's share is fixed
//!   by its own coefficient rather than refitted. `F_j = explained_j /
//!   (residual_j / (N - 2))`, tested with `F(1, N - 2)`.
//!
//! Sums of squares are over the training observations in scaled units.
//! With missing values the scores use the model's missing-value handling and
//! the sums run over observed entries.

use crate::diagnostics::LatentModel;
use crate::{ChemoError, Result};
use crate::kernel::{Data, Kernel};
use crate::mat::{dot, Mat};
use crate::stats::f_cdf;

/// Explained and residual sums of squares per variable with a ratio, an
/// F statistic and its p-value.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Importance {
    /// Explained sum of squares per variable.
    pub explained: Vec<f64>,
    /// Residual sum of squares per variable.
    pub residual: Vec<f64>,
    /// Selectivity ratio `explained / residual` (SR), or the sMC F statistic.
    pub statistic: Vec<f64>,
    /// Upper-tail p-value of `statistic` (see the module documentation for
    /// the reference distributions).
    pub p_value: Vec<f64>,
    /// Target-projected scores `X b / |b|` (`n`).
    pub scores: Vec<f64>,
}

/// Which explained part to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Selectivity,
    Smc,
}

fn importance<M: LatentModel, D: Data>(model: &M, b: &[f64], x: &D, kind: Kind) -> Result<Importance> {
    if x.ncols() != b.len() {
        return Err(ChemoError::Shape(format!("x has {} columns, the model {}", x.ncols(), b.len())));
    }
    let n = x.nrows();
    if n < 3 {
        return Err(ChemoError::Param("variable importance needs at least 3 observations".into()));
    }
    let bb = dot(b, b);
    if bb.is_nan() || bb <= 0.0 {
        return Err(ChemoError::Param("the regression vector is zero".into()));
    }
    let mut k = x.kernel(model.x_scaler(), model.missing())?;
    let total = k.col_sum_sq();
    let w: Vec<f64> = b.iter().map(|v| v / bb.sqrt()).collect();
    let t = k.mul(&w);
    let p = match kind {
        Kind::Selectivity => k.tmul_scaled(&t),
        Kind::Smc => w,
    };
    k.deflate(&t, &p);
    let residual = k.col_sum_sq();
    let explained: Vec<f64> = match kind {
        // Least squares: the parts add up.
        Kind::Selectivity => total.iter().zip(&residual).map(|(a, r)| (a - r).max(0.0)).collect(),
        Kind::Smc => {
            let tt = dot(&t, &t);
            p.iter().map(|pj| tt * pj * pj).collect()
        }
    };
    let nf = n as f64;
    let (statistic, p_value) = explained
        .iter()
        .zip(&residual)
        .map(|(&e, &r)| {
            let (s, d1, d2) = match kind {
                Kind::Selectivity => (ratio(e, r), nf - 1.0, nf - 2.0),
                Kind::Smc => (ratio(e, r / (nf - 2.0)), 1.0, nf - 2.0),
            };
            let pv = if s.is_finite() { 1.0 - f_cdf(s, d1, d2) } else { 0.0 };
            (s, pv)
        })
        .unzip();
    Ok(Importance { explained, residual, statistic, p_value, scores: t })
}

fn ratio(e: f64, r: f64) -> f64 {
    if r > 0.0 {
        e / r
    } else if e > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

fn response_column(b: &Mat, response: usize) -> Result<Vec<f64>> {
    if response >= b.ncols() {
        return Err(ChemoError::Param(format!("response {response} out of range ({} responses)", b.ncols())));
    }
    Ok(b.col(response).to_vec())
}

/// Selectivity ratio of each variable for one response of a model, given
/// the training data `x` (unscaled, as passed to `fit`).
pub fn selectivity_ratio<M: LatentModel, D: Data>(model: &M, b: &Mat, x: &D, response: usize) -> Result<Importance> {
    importance(model, &response_column(b, response)?, x, Kind::Selectivity)
}

/// Significance multivariate correlation (sMC) of each variable for one
/// response of a model, given the training data `x`.
pub fn smc<M: LatentModel, D: Data>(model: &M, b: &Mat, x: &D, response: usize) -> Result<Importance> {
    importance(model, &response_column(b, response)?, x, Kind::Smc)
}

impl crate::Pls {
    /// Selectivity ratio for response `response` (see [`crate::importance`]);
    /// `x` is the training data.
    pub fn selectivity_ratio<D: Data>(&self, x: &D, response: usize) -> Result<Importance> {
        selectivity_ratio(self, &self.coefficients, x, response)
    }
    /// sMC for response `response` (see [`crate::importance`]); `x` is the
    /// training data.
    pub fn smc<D: Data>(&self, x: &D, response: usize) -> Result<Importance> {
        smc(self, &self.coefficients, x, response)
    }
}

impl crate::Opls {
    /// Selectivity ratio for response `response` (see [`crate::importance`]);
    /// `x` is the training data. For a single predictive component the
    /// target-projected score is the predictive score.
    pub fn selectivity_ratio<D: Data>(&self, x: &D, response: usize) -> Result<Importance> {
        selectivity_ratio(self, &self.coefficients(), x, response)
    }
    /// sMC for response `response` (see [`crate::importance`]); `x` is the
    /// training data.
    pub fn smc<D: Data>(&self, x: &D, response: usize) -> Result<Importance> {
        smc(self, &self.coefficients(), x, response)
    }
}
