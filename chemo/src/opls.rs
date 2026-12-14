//! OPLS and OPLS-DA (Trygg and Wold 2002) for a single response, with one
//! predictive component and any number of orthogonal components.

use rayon::prelude::*;

use crate::cv::Folds;
use crate::diagnostics::{LatentModel, Residuals};
use crate::kernel::{Data, Kernel};
use crate::mat::{dot, normalize, Mat, MissingScores};
use crate::pls::{self, dummy_y, dummy_y_ordered};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::{ChemoError, Result};

/// Maximum number of orthogonal components chosen automatically.
pub const OPLS_AUTO_MAX_ORTHO: usize = 9;

#[derive(Clone, Debug)]
pub struct OplsOptions {
    /// Number of orthogonal components; `None` selects it automatically as
    /// R ropls does: the predictive component must pass the PLS rule (see
    /// [`crate::Pls::fit`]), then orthogonal components are added (at most
    /// [`OPLS_AUTO_MAX_ORTHO`]) while each raises the cross-validated Q2 and
    /// R2Y by at least 0.01. Without a significant orthogonal component the
    /// fit fails with [`ChemoError::NoSignificantComponent`].
    pub n_ortho: Option<usize>,
    pub scaling: Scaling,
    pub y_scaling: Scaling,
    /// Cross-validation segments; `None` skips cross-validation (not allowed
    /// with `n_ortho = None`).
    pub folds: Option<Folds>,
    pub tol: f64,
    pub max_iter: usize,
    /// Score computation for rows with missing values.
    pub missing: MissingScores,
}

impl Default for OplsOptions {
    fn default() -> Self {
        OplsOptions {
            n_ortho: None,
            scaling: Scaling::UnitVariance,
            y_scaling: Scaling::UnitVariance,
            folds: Some(Folds::default()),
            tol: 1e-12,
            max_iter: 10_000,
            missing: MissingScores::default(),
        }
    }
}

/// A fitted OPLS model. Vectors and matrices refer to the scaled data.
#[derive(Clone, Debug)]
pub struct Opls {
    pub x_scaler: ColumnScaler,
    pub y_scaler: ColumnScaler,
    /// Predictive score `t` (n).
    pub scores: Vec<f64>,
    /// Predictive loading `p` (p).
    pub loadings: Vec<f64>,
    /// Predictive weight `w` (p), unit norm.
    pub weights: Vec<f64>,
    /// Y weight `c`.
    pub y_weight: f64,
    /// Y score `u = y / c` (n).
    pub y_scores: Vec<f64>,
    /// Orthogonal scores `T_o` (`n x K`).
    pub ortho_scores: Mat,
    /// Orthogonal loadings `P_o` (`p x K`).
    pub ortho_loadings: Mat,
    /// Orthogonal weights `W_o` (`p x K`), unit norm.
    pub ortho_weights: Mat,
    /// Fraction of the X sum of squares in the predictive component.
    pub r2x_pred: f64,
    /// Fraction of the X sum of squares in each orthogonal component.
    pub r2x_ortho: Vec<f64>,
    /// R2Y of the model (scaled y).
    pub r2y: f64,
    /// Cross-validated Q2 of the model, `1 - PRESS / SS(y)`; `None` without
    /// cross-validation.
    pub q2: Option<f64>,
    /// Q2 of the models with `0..=K` orthogonal components (index = number of
    /// orthogonal components); empty without cross-validation.
    pub q2_by_ortho: Vec<f64>,
    /// Cross-validated predictions of y (original units); `None` without
    /// cross-validation.
    pub cv_predictions: Option<Vec<f64>>,
    /// Variable importance for the predictive component (VIP4,p of
    /// Galindo-Prieto, Eriksson and Trygg 2014).
    pub vip_pred: Vec<f64>,
    /// Variable importance for the orthogonal components (VIP4,o); empty
    /// without orthogonal components.
    pub vip_ortho: Vec<f64>,
    /// Class labels for OPLS-DA.
    pub classes: Option<Vec<String>>,
    pub residuals: Residuals,
    pub missing: MissingScores,
}

#[derive(Clone)]
pub(crate) struct Core<K> {
    pub t: Vec<f64>,
    pub p: Vec<f64>,
    pub w: Vec<f64>,
    pub c: f64,
    /// `(w_o, t_o, p_o)` per orthogonal component.
    pub ortho: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    pub r2x_pred_ss: f64,
    pub r2x_ortho_ss: Vec<f64>,
    /// `(w, c)` of the models with `0..=K` orthogonal components.
    pub stages: Vec<(Vec<f64>, f64)>,
    /// Residual kernel after the predictive component.
    pub e: K,
}

/// OPLS on a scaled kernel and scaled `y`.
pub(crate) fn opls_core<K: Kernel>(k0: &K, y: &[f64], n_ortho: usize) -> Core<K> {
    let mut e = k0.clone();
    let mut ortho = vec![];
    let mut r2x_ortho_ss = vec![];
    let mut stages = vec![];
    let predictive = |e: &K| {
        let mut w = e.tmul_scaled(y);
        normalize(&mut w);
        let t = e.mul(&w);
        let c = dot(y, &t) / dot(&t, &t);
        (w, t, c)
    };
    loop {
        let (w, t, c) = predictive(&e);
        stages.push((w.clone(), c));
        let p = e.tmul_scaled(&t);
        if ortho.len() == n_ortho {
            let r2x_pred_ss = e.outer_ss(&t, &p);
            e.deflate(&t, &p);
            return Core { t, p, w, c, ortho, r2x_pred_ss, r2x_ortho_ss, stages, e };
        }
        let wp = dot(&w, &p);
        let mut wo: Vec<f64> = p.iter().zip(&w).map(|(pj, wj)| pj - wp * wj).collect();
        normalize(&mut wo);
        let to = e.mul(&wo);
        let po = e.tmul_scaled(&to);
        r2x_ortho_ss.push(e.outer_ss(&to, &po));
        e.deflate(&to, &po);
        ortho.push((wo, to, po));
    }
}

impl Opls {
    /// Fit OPLS of a single response `y` on `x` (unscaled; dense with
    /// optional missing values, sparse, or on a GPU).
    pub fn fit<D: Data>(x: &D, y: &[f64], opts: &OplsOptions) -> Result<Opls> {
        let (n, p) = (x.nrows(), x.ncols());
        if y.len() != n {
            return Err(ChemoError::Shape(format!("X has {n} rows but y has {}", y.len())));
        }
        if y.iter().any(|v| v.is_nan()) {
            return Err(ChemoError::Param("y must not have missing values".into()));
        }
        if n < 3 || p < 1 {
            return Err(ChemoError::Shape(format!("OPLS needs at least 3 rows and 1 column, got {n} x {p}")));
        }
        let ym = Mat::from_column(y);
        let max_rank = (n - 1).min(p);
        let x_scaler = ColumnScaler::fit_data(x, opts.scaling);
        let y_scaler = ColumnScaler::fit(&ym, opts.y_scaling);
        let k0 = x.kernel(&x_scaler, opts.missing)?;
        let ys: Vec<f64> = y_scaler.transform(&ym)?.col(0).to_vec();
        let ss_x = k0.sum_sq();
        let ss_y = dot(&ys, &ys);

        let n_ortho = match opts.n_ortho {
            Some(k) => k,
            None => {
                let folds = opts
                    .folds
                    .as_ref()
                    .ok_or_else(|| ChemoError::Param("automatic component selection needs cross-validation".into()))?;
                auto_ortho(&k0, &ys, folds, max_rank.saturating_sub(1).min(OPLS_AUTO_MAX_ORTHO))?
            }
        };
        if n_ortho + 1 > max_rank {
            return Err(ChemoError::Param(format!("1 + n_ortho must be <= {max_rank}")));
        }

        let core = opls_core(&k0, &ys, n_ortho);
        let resid: f64 = ys.iter().zip(&core.t).map(|(yi, ti)| (yi - ti * core.c).powi(2)).sum();

        let (q2_by_ortho, cv_predictions) = match &opts.folds {
            Some(f) => {
                let (press, pred) = cv_press(&k0, &ys, n_ortho, f)?;
                let pred = y_scaler.inverse_transform(&Mat::from_column(&pred))?.col(0).to_vec();
                (press.iter().map(|pr| 1.0 - pr / ss_y).collect(), Some(pred))
            }
            None => (vec![], None),
        };

        let mut ortho_scores = Mat::empty(n);
        let mut ortho_loadings = Mat::empty(p);
        let mut ortho_weights = Mat::empty(p);
        for (wo, to, po) in &core.ortho {
            ortho_weights.push_col(wo);
            ortho_scores.push_col(to);
            ortho_loadings.push_col(po);
        }
        let (vip_pred, vip_ortho) = vip4(&core.p, &ortho_loadings, &core.r2x_ortho_ss);
        Ok(Opls {
            residuals: Residuals::from_kernels(&k0, &core.e),
            vip_pred,
            vip_ortho,
            x_scaler,
            y_scaler,
            y_scores: ys.iter().map(|v| v / core.c).collect(),
            scores: core.t,
            loadings: core.p,
            weights: core.w,
            y_weight: core.c,
            ortho_scores,
            ortho_loadings,
            ortho_weights,
            r2x_pred: core.r2x_pred_ss / ss_x,
            r2x_ortho: core.r2x_ortho_ss.iter().map(|s| s / ss_x).collect(),
            r2y: 1.0 - resid / ss_y,
            q2: q2_by_ortho.last().copied(),
            q2_by_ortho,
            cv_predictions,
            classes: None,
            missing: opts.missing,
        })
    }

    /// OPLS-DA for two classes; `labels` gives the class of each observation.
    /// Classes are sorted and y is 1 for the second class, 0 for the first.
    pub fn fit_da<D: Data, S: AsRef<str>>(x: &D, labels: &[S], opts: &OplsOptions) -> Result<Opls> {
        let (y, classes) = dummy_y(labels)?;
        Self::fit_dummy(x, y, classes, opts)
    }

    /// OPLS-DA with the two classes in the given order: y is 1 for
    /// `classes[1]` (as for the levels of an R factor).
    pub fn fit_da_ordered<D: Data, S: AsRef<str>, C: AsRef<str>>(
        x: &D,
        labels: &[S],
        classes: &[C],
        opts: &OplsOptions,
    ) -> Result<Opls> {
        let (y, classes) = dummy_y_ordered(labels, classes)?;
        Self::fit_dummy(x, y, classes, opts)
    }

    fn fit_dummy<D: Data>(x: &D, y: Mat, classes: Vec<String>, opts: &OplsOptions) -> Result<Opls> {
        if classes.len() != 2 {
            return Err(ChemoError::Param(format!("OPLS-DA needs exactly two classes, got {}", classes.len())));
        }
        let mut m = Self::fit(x, y.col(0), opts)?;
        m.classes = Some(classes);
        Ok(m)
    }

    pub fn n_ortho(&self) -> usize {
        self.ortho_scores.ncols()
    }

    /// Cumulative R2X of predictive and orthogonal components.
    pub fn r2x_total(&self) -> f64 {
        self.r2x_pred + self.r2x_ortho.iter().sum::<f64>()
    }

    /// Predictive and orthogonal scores of new (unscaled) observations.
    pub fn transform<D: Data>(&self, x: &D) -> Result<(Vec<f64>, Mat)> {
        let s = self.project(x)?.scores;
        let mut to = Mat::empty(s.nrows());
        for k in 0..self.n_ortho() {
            to.push_col(s.col(1 + k));
        }
        Ok((s.col(0).to_vec(), to))
    }

    /// Predicted y in original units.
    pub fn predict<D: Data>(&self, x: &D) -> Result<Vec<f64>> {
        let (t, _) = self.transform(x)?;
        let ys = Mat::from_column(&t.iter().map(|v| v * self.y_weight).collect::<Vec<_>>());
        Ok(self.y_scaler.inverse_transform(&ys)?.col(0).to_vec())
    }

    /// Fitted y for the training data, in original units.
    pub fn fitted(&self) -> Vec<f64> {
        let ys = Mat::from_column(&self.scores.iter().map(|v| v * self.y_weight).collect::<Vec<_>>());
        self.y_scaler.inverse_transform(&ys).expect("one column").col(0).to_vec()
    }

    /// Root mean square error of estimation, `sqrt(SS(y - y_fit) / (n - 1 - A))`
    /// with `A = 1 + n_ortho`.
    pub fn rmsee(&self, y: &[f64]) -> Result<f64> {
        let fit = Mat::from_column(&self.fitted());
        Ok(pls::rmsee(&Mat::from_column(y), &fit, 1 + self.n_ortho())?[0])
    }

    /// Root mean square error of cross-validation, `sqrt(PRESS / n)`.
    pub fn rmsecv(&self, y: &[f64]) -> Option<f64> {
        let cv = self.cv_predictions.as_ref()?;
        Some((y.iter().zip(cv).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y.len() as f64).sqrt())
    }

    /// Regression coefficients for unscaled data, `y = b0 + x'b`.
    pub fn coefficients_original(&self) -> (f64, Vec<f64>) {
        // y_s = t c = x_s' r_pred c, with r_pred the projection weight of t.
        let r = self.projection_weights();
        let b = Mat::from_column(&r.col(0).iter().map(|v| v * self.y_weight).collect::<Vec<_>>());
        let (b0, bo) = pls::original_coefficients(&b, &self.x_scaler, &self.y_scaler);
        (b0[0], bo.col(0).to_vec())
    }

    /// Predicted class (OPLS-DA only): the second class when the predicted y
    /// exceeds 0.5.
    pub fn predict_class<D: Data>(&self, x: &D) -> Result<Vec<String>> {
        let classes = self.classes.as_ref().ok_or_else(|| ChemoError::Param("not an OPLS-DA model".into()))?;
        let yp = Mat::from_column(&self.predict(x)?);
        Ok(pls::classify(&yp, classes))
    }

    /// Cross-validated class predictions (OPLS-DA with cross-validation).
    pub fn cv_classes(&self) -> Option<Vec<String>> {
        let cv = Mat::from_column(self.cv_predictions.as_ref()?);
        Some(pls::classify(&cv, self.classes.as_ref()?))
    }

    /// S-plot coordinates per variable: covariance `p(cov)` and correlation
    /// `p(corr)` of the predictive score with each scaled X variable
    /// (Wiklund et al. 2008). The predictive score is orthogonal to the
    /// orthogonal scores, so `X_s't = p t't`.
    pub fn s_plot(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.scores.len() as f64;
        let tt = dot(&self.scores, &self.scores);
        let sd_t = (tt / (n - 1.0)).sqrt();
        let cov: Vec<f64> = self.loadings.iter().map(|p| p * tt / (n - 1.0)).collect();
        let corr = cov
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let sd_x = (self.residuals.col_ss_total[j] / (n - 1.0)).sqrt();
                if sd_x > 0.0 {
                    c / (sd_t * sd_x)
                } else {
                    0.0
                }
            })
            .collect();
        (cov, corr)
    }
}

impl LatentModel for Opls {
    fn x_scaler(&self) -> &ColumnScaler {
        &self.x_scaler
    }
    fn all_scores(&self) -> Mat {
        let mut s = Mat::from_column(&self.scores);
        for k in 0..self.n_ortho() {
            s.push_col(self.ortho_scores.col(k));
        }
        s
    }
    fn projection_weights(&self) -> Mat {
        // t_ok = X M_{k-1} w_ok and t = X M_K w with
        // M_k = (I - w_o1 p_o1') ... (I - w_ok p_ok').
        let apply_m = |mut v: Vec<f64>, k: usize| {
            for i in (0..k).rev() {
                let c = dot(self.ortho_loadings.col(i), &v);
                v.iter_mut().zip(self.ortho_weights.col(i)).for_each(|(a, w)| *a -= c * w);
            }
            v
        };
        let mut r = Mat::from_column(&apply_m(self.weights.clone(), self.n_ortho()));
        for k in 0..self.n_ortho() {
            r.push_col(&apply_m(self.ortho_weights.col(k).to_vec(), k));
        }
        r
    }
    fn residuals(&self) -> &Residuals {
        &self.residuals
    }
    fn missing(&self) -> MissingScores {
        self.missing
    }
    fn project_kernel<K: Kernel>(&self, mut k: K) -> (Mat, K) {
        let mut to = vec![];
        for o in 0..self.n_ortho() {
            let tk = k.mul(self.ortho_weights.col(o));
            k.deflate(&tk, self.ortho_loadings.col(o));
            to.push(tk);
        }
        let t = k.mul(&self.weights);
        k.deflate(&t, &self.loadings);
        let mut s = Mat::from_column(&t);
        for c in &to {
            s.push_col(c);
        }
        (s, k)
    }
}

/// VIP4 (Galindo-Prieto et al. 2014) for one predictive component and the
/// orthogonal components. Each block's squared normalised loadings are
/// weighted by the X and Y sums of squares of its components; orthogonal
/// components explain no Y, and with a single predictive component the
/// weights cancel, so:
/// `VIP_pred = sqrt(K) |p| / |p|` and
/// `VIP_ortho = sqrt(K sum_o SSX_o (p_o / |p_o|)^2 / sum_o SSX_o)`.
fn vip4(p: &[f64], po: &Mat, ssx_ortho: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let k = p.len() as f64;
    let np = dot(p, p).sqrt();
    let pred = p.iter().map(|v| k.sqrt() * v.abs() / np).collect();
    let tot: f64 = ssx_ortho.iter().sum();
    let ortho = if po.ncols() == 0 || tot <= 0.0 {
        vec![]
    } else {
        let norms: Vec<f64> = (0..po.ncols()).map(|o| dot(po.col(o), po.col(o))).collect();
        (0..p.len())
            .map(|j| {
                let s: f64 = (0..po.ncols()).map(|o| ssx_ortho[o] * po.get(j, o).powi(2) / norms[o]).sum();
                (k * s / tot).sqrt()
            })
            .collect()
    };
    (pred, ortho)
}

/// Cross-validated PRESS (in scaled y units) of the OPLS models with
/// `0..=n_ortho` orthogonal components, and the held-out predictions of the
/// full model. Each segment's model is refitted on the other rows of the
/// already-scaled data.
/// R2Y of the models with `0..=k` orthogonal components of `core`.
fn r2y_by_ortho<K: Kernel>(k0: &K, ys: &[f64], core: &Core<K>) -> Vec<f64> {
    let ss_y = dot(ys, ys);
    let mut e = k0.clone();
    core.stages
        .iter()
        .enumerate()
        .map(|(k, (w, c))| {
            if k > 0 {
                let (_, to, po) = &core.ortho[k - 1];
                e.deflate(to, po);
            }
            let t = e.mul(w);
            1.0 - ys.iter().zip(&t).map(|(y, ti)| (y - ti * c).powi(2)).sum::<f64>() / ss_y
        })
        .collect()
}

/// ropls' automatic number of orthogonal components (at most `max_ortho`).
fn auto_ortho<K: Kernel>(k0: &K, ys: &[f64], folds: &Folds, max_ortho: usize) -> Result<usize> {
    let ss_y = dot(ys, ys);
    let core = opls_core(k0, ys, max_ortho);
    let r2y = r2y_by_ortho(k0, ys, &core);
    let (press, _) = cv_press(k0, ys, max_ortho, folds)?;
    let q2: Vec<f64> = press.iter().map(|pr| 1.0 - pr / ss_y).collect();
    // The predictive component: the PLS rule for the first component.
    let q2_limit = if ys.len() > 100 { 0.0 } else { 0.05 };
    if r2y[0] < 0.01 || q2[0] < q2_limit {
        return Err(ChemoError::NoSignificantComponent);
    }
    let k = (1..=max_ortho).take_while(|&k| q2[k] - q2[k - 1] >= 0.01 && r2y[k] - r2y[k - 1] >= 0.01).count();
    if k == 0 {
        return Err(ChemoError::NoSignificantComponent);
    }
    Ok(k)
}

pub(crate) fn cv_press<K: Kernel>(k0: &K, ys: &[f64], n_ortho: usize, folds: &Folds) -> Result<(Vec<f64>, Vec<f64>)> {
    let splits = folds.splits(k0.nrows())?;
    let parts: Vec<(Vec<f64>, Vec<usize>, Vec<f64>)> = splits
        .par_iter()
        .map(|(train, test)| {
            let ytr: Vec<f64> = train.iter().map(|&i| ys[i]).collect();
            let core = opls_core(&k0.select_rows(train), &ytr, n_ortho);
            let mut e = k0.select_rows(test);
            let mut press = vec![0.0; n_ortho + 1];
            let mut last = vec![];
            for (k, (w, c)) in core.stages.iter().enumerate() {
                if k > 0 {
                    let (wo, _, po) = &core.ortho[k - 1];
                    let to = e.mul(wo);
                    e.deflate(&to, po);
                }
                let t = e.mul(w);
                last = t.iter().map(|v| v * c).collect();
                press[k] = test.iter().zip(&last).map(|(&i, yp)| (ys[i] - yp).powi(2)).sum::<f64>();
            }
            (press, test.clone(), last)
        })
        .collect();
    let mut press = vec![0.0; n_ortho + 1];
    let mut pred = vec![0.0; ys.len()];
    for (pr, test, last) in parts {
        press.iter_mut().zip(&pr).for_each(|(a, b)| *a += b);
        for (&i, v) in test.iter().zip(&last) {
            pred[i] = *v;
        }
    }
    Ok((press, pred))
}
