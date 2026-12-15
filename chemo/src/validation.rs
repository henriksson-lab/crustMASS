//! Model validation: permutation tests, CV-ANOVA and confusion matrices.

use rayon::prelude::*;

use crate::kernel::Data;
use crate::mat::Mat;
use crate::opls::{Opls, OplsOptions};
use crate::pls::{Pls, PlsOptions};
use crate::stats::{f_cdf, Rng};
use crate::{ChemoError, Result};

/// Result of a response permutation test.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PermutationTest {
    /// R2Y and Q2 (cumulative) of the model on the original response.
    pub r2y: f64,
    pub q2: f64,
    /// Per permutation: R2Y, Q2 and the correlation between the original and
    /// permuted response (mean absolute correlation over Y columns).
    pub perm_r2y: Vec<f64>,
    pub perm_q2: Vec<f64>,
    pub similarity: Vec<f64>,
    /// `(1 + #{perm >= observed}) / (1 + n_perm)`.
    pub p_r2y: f64,
    pub p_q2: f64,
    /// Intercepts of the least-squares lines through the permuted models
    /// and the original model at similarity 1 (SIMCA's validation plot);
    /// rules of thumb: R2Y intercept < 0.3-0.4, Q2 intercept < 0.05.
    pub intercept_r2y: f64,
    pub intercept_q2: f64,
}

fn summarise(r2y: f64, q2: f64, perm: Vec<(f64, f64, f64)>) -> PermutationTest {
    let n = perm.len() as f64;
    let perm_r2y: Vec<f64> = perm.iter().map(|p| p.0).collect();
    let perm_q2: Vec<f64> = perm.iter().map(|p| p.1).collect();
    let similarity: Vec<f64> = perm.iter().map(|p| p.2).collect();
    let p_r2y = (1.0 + perm_r2y.iter().filter(|&&v| v >= r2y).count() as f64) / (1.0 + n);
    let p_q2 = (1.0 + perm_q2.iter().filter(|&&v| v >= q2).count() as f64) / (1.0 + n);
    let mut xs = similarity.clone();
    xs.push(1.0);
    let intercept = |ys: &[f64], obs: f64| {
        let mut ys = ys.to_vec();
        ys.push(obs);
        line_intercept(&xs, &ys)
    };
    PermutationTest {
        intercept_r2y: intercept(&perm_r2y, r2y),
        intercept_q2: intercept(&perm_q2, q2),
        r2y,
        q2,
        perm_r2y,
        perm_q2,
        similarity,
        p_r2y,
        p_q2,
    }
}

fn line_intercept(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let sxx: f64 = x.iter().map(|v| (v - mx).powi(2)).sum();
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    if sxx <= 0.0 {
        return my;
    }
    my - sxy / sxx * mx
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let sab: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let saa: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let sbb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa * sbb).sqrt()
    }
}

/// Permutation orders, deterministic for a seed.
fn permutations(n: usize, n_perm: usize, seed: u64) -> Vec<Vec<usize>> {
    (0..n_perm)
        .map(|k| {
            let mut rng = Rng::new(seed.wrapping_add(k as u64).wrapping_mul(0x9e37_79b9));
            let mut idx: Vec<usize> = (0..n).collect();
            rng.shuffle(&mut idx);
            idx
        })
        .collect()
}

/// Permutation test for PLS: refits the model with the same number of
/// components (`opts.n_components`, or the autofitted number) on `n_perm`
/// random permutations of the rows of `y`.
pub fn permutation_test_pls<D: Data>(
    x: &D,
    y: &Mat,
    opts: &PlsOptions,
    n_perm: usize,
    seed: u64,
) -> Result<PermutationTest> {
    if opts.folds.is_none() {
        return Err(ChemoError::Param("a permutation test needs cross-validation for Q2".into()));
    }
    let model = Pls::fit(x, y, opts)?;
    let a = model.n_components();
    let fixed = PlsOptions { n_components: Some(a), ..opts.clone() };
    let perms = permutations(y.nrows(), n_perm, seed);
    let res: Result<Vec<(f64, f64, f64)>> = perms
        .par_iter()
        .map(|idx| {
            let yp = y.select_rows(idx);
            let m = Pls::fit(x, &yp, &fixed)?;
            let sim = (0..y.ncols()).map(|k| correlation(y.col(k), yp.col(k)).abs()).sum::<f64>() / y.ncols() as f64;
            Ok((m.r2y_cum[a - 1], m.q2_cum[a - 1], sim))
        })
        .collect();
    Ok(summarise(model.r2y_cum[a - 1], model.q2_cum[a - 1], res?))
}

/// Permutation test for OPLS with the same number of orthogonal components.
pub fn permutation_test_opls<D: Data>(
    x: &D,
    y: &[f64],
    opts: &OplsOptions,
    n_perm: usize,
    seed: u64,
) -> Result<PermutationTest> {
    if opts.folds.is_none() {
        return Err(ChemoError::Param("a permutation test needs cross-validation for Q2".into()));
    }
    let model = Opls::fit(x, y, opts)?;
    let fixed = OplsOptions { n_ortho: Some(model.n_ortho()), ..opts.clone() };
    let perms = permutations(y.len(), n_perm, seed);
    let res: Result<Vec<(f64, f64, f64)>> = perms
        .par_iter()
        .map(|idx| {
            let yp: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
            let m = Opls::fit(x, &yp, &fixed)?;
            Ok((m.r2y, m.q2.unwrap(), correlation(y, &yp).abs()))
        })
        .collect();
    Ok(summarise(model.r2y, model.q2.unwrap(), res?))
}

/// CV-ANOVA (Eriksson, Trygg and Wold 2008): an F test of the
/// cross-validated predictive residuals against the variation around the
/// mean.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CvAnova {
    pub ss_total: f64,
    pub df_total: f64,
    pub ss_regression: f64,
    pub df_regression: f64,
    pub ss_residual: f64,
    pub df_residual: f64,
    pub f: f64,
    pub p: f64,
}

/// CV-ANOVA for one response: `SS_tot = sum (y - mean)^2` with `N - 1`
/// degrees of freedom, `SS_res = sum (y - y_cv)^2` with `N - 2A - 1`,
/// regression = the difference with `2A`, where `A` is the total number of
/// components.
pub fn cv_anova(y: &[f64], y_cv: &[f64], a: usize) -> Result<CvAnova> {
    let n = y.len();
    if y_cv.len() != n {
        return Err(ChemoError::Shape("y and cross-validated predictions differ in length".into()));
    }
    let df_regression = 2.0 * a as f64;
    let df_residual = n as f64 - df_regression - 1.0;
    if df_residual < 1.0 {
        return Err(ChemoError::Param(format!("too few observations ({n}) for CV-ANOVA with {a} components")));
    }
    let m = y.iter().sum::<f64>() / n as f64;
    let ss_total: f64 = y.iter().map(|v| (v - m).powi(2)).sum();
    let ss_residual: f64 = y.iter().zip(y_cv).map(|(a, b)| (a - b).powi(2)).sum();
    let ss_regression = ss_total - ss_residual;
    let f = (ss_regression / df_regression) / (ss_residual / df_residual);
    let p = if f > 0.0 { 1.0 - f_cdf(f, df_regression, df_residual) } else { 1.0 };
    Ok(CvAnova { ss_total, df_total: n as f64 - 1.0, ss_regression, df_regression, ss_residual, df_residual, f, p })
}

impl Pls {
    /// CV-ANOVA per Y column; needs a model fitted with cross-validation.
    pub fn cv_anova(&self, y: &Mat) -> Result<Vec<CvAnova>> {
        let cv =
            self.cv_predictions.as_ref().ok_or_else(|| ChemoError::Param("model has no cross-validation".into()))?;
        (0..y.ncols()).map(|k| cv_anova(y.col(k), cv.col(k), self.n_components())).collect()
    }
}

impl Opls {
    /// CV-ANOVA per Y column (for OPLS-DA, per dummy column); needs a model
    /// fitted with cross-validation.
    pub fn cv_anova(&self, y: &Mat) -> Result<Vec<CvAnova>> {
        let cv =
            self.cv_predictions.as_ref().ok_or_else(|| ChemoError::Param("model has no cross-validation".into()))?;
        (0..y.ncols()).map(|k| cv_anova(y.col(k), cv.col(k), self.n_pred() + self.n_ortho())).collect()
    }
}

/// Confusion matrix: rows are true classes, columns predicted classes, both
/// in the order of `classes`.
pub fn confusion_matrix<S: AsRef<str>, T: AsRef<str>>(truth: &[S], predicted: &[T], classes: &[String]) -> Mat {
    let k = classes.len();
    let mut m = Mat::zeros(k, k);
    let idx = |s: &str| classes.iter().position(|c| c == s);
    for (t, p) in truth.iter().zip(predicted) {
        if let (Some(i), Some(j)) = (idx(t.as_ref()), idx(p.as_ref())) {
            m.set(i, j, m.get(i, j) + 1.0);
        }
    }
    m
}
