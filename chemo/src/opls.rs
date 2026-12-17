//! OPLS and OPLS-DA (Trygg and Wold 2002): predictive components and
//! orthogonal components, for one or several responses and for two or more
//! classes.
//!
//! Each orthogonal component is found from a PLS component of the current
//! residual matrix `E`: its loading `p`, with the span of `E'Y` removed,
//! gives the orthogonal weight `w_o`, so the orthogonal scores are
//! uncorrelated with every response. With a single response this is the
//! usual `w_o = p - (w'p) w`. The predictive part is a PLS model with
//! `n_pred` components on the filtered matrix.

use rayon::prelude::*;

use crate::cv::Folds;
use crate::diagnostics::{LatentModel, Residuals};
use crate::jackknife::{align_signs, SegmentModels};
use crate::kernel::{Data, Kernel};
use crate::linalg::sym_eigen;
use crate::mat::{dot, normalize, Mat, MissingScores};
use crate::pls::{self, deflate_y, dummy_y, dummy_y_ordered, pls_component, Component};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::{ChemoError, Result};

/// Maximum number of orthogonal components chosen automatically.
pub const OPLS_AUTO_MAX_ORTHO: usize = 9;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OplsOptions {
    /// Number of orthogonal components; `None` selects it automatically as
    /// R ropls does: the predictive components must pass the PLS rule (see
    /// [`crate::Pls::fit`]), then orthogonal components are added (at most
    /// [`OPLS_AUTO_MAX_ORTHO`]) while each raises the cross-validated Q2 and
    /// R2Y by at least 0.01 (pooled over responses). Without a significant
    /// orthogonal component the fit fails with
    /// [`ChemoError::NoSignificantComponent`].
    pub n_ortho: Option<usize>,
    /// Number of predictive components; `None` takes the rank of Y: 1 for a
    /// single response or two classes, `G - 1` for `G` classes.
    pub n_pred: Option<usize>,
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
            n_pred: None,
            scaling: Scaling::UnitVariance,
            y_scaling: Scaling::UnitVariance,
            folds: Some(Folds::default()),
            tol: 1e-12,
            max_iter: 10_000,
            missing: MissingScores::default(),
        }
    }
}

/// A fitted OPLS model. Vectors and matrices refer to the scaled data; `A`
/// is the number of predictive components, `K` of orthogonal ones and `m`
/// of responses.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Opls {
    pub x_scaler: ColumnScaler,
    pub y_scaler: ColumnScaler,
    /// Predictive scores `T` (`n x A`).
    pub scores: Mat,
    /// Predictive loadings `P` (`p x A`).
    pub loadings: Mat,
    /// Predictive weights `W` (`p x A`), unit norm, for the filtered matrix.
    pub weights: Mat,
    /// Y weights `C` (`m x A`).
    pub y_weights: Mat,
    /// Y scores `U` (`n x A`); `u = y / c` for a single response.
    pub y_scores: Mat,
    /// Orthogonal scores `T_o` (`n x K`).
    pub ortho_scores: Mat,
    /// Orthogonal loadings `P_o` (`p x K`).
    pub ortho_loadings: Mat,
    /// Orthogonal weights `W_o` (`p x K`), unit norm.
    pub ortho_weights: Mat,
    /// Fraction of the X sum of squares in each predictive component.
    pub r2x_pred: Vec<f64>,
    /// Fraction of the X sum of squares in each orthogonal component.
    pub r2x_ortho: Vec<f64>,
    /// R2Y of the model (scaled Y, pooled over responses).
    pub r2y: f64,
    /// Cross-validated Q2 of the model, `1 - PRESS / SS(Y)` (scaled Y,
    /// pooled); `None` without cross-validation.
    pub q2: Option<f64>,
    /// Q2 of the models with `0..=K` orthogonal components (index = number of
    /// orthogonal components); empty without cross-validation.
    pub q2_by_ortho: Vec<f64>,
    /// Cross-validated predictions of Y (`n x m`, original units); `None`
    /// without cross-validation.
    pub cv_predictions: Option<Mat>,
    /// Parameters of the models refitted without each cross-validation
    /// segment, for jack-knife intervals; `None` without cross-validation.
    pub segment_models: Option<SegmentModels>,
    /// Variable importance for the predictive components (VIP4,p of
    /// Galindo-Prieto, Eriksson and Trygg 2014).
    pub vip_pred: Vec<f64>,
    /// Variable importance for the orthogonal components (VIP4,o); empty
    /// without orthogonal components.
    pub vip_ortho: Vec<f64>,
    /// Class labels for OPLS-DA.
    pub classes: Option<Vec<String>>,
    pub residuals: Residuals,
    pub missing: MissingScores,
    /// The options the model was fitted with (for OPLS-EP, as
    /// [`Opls::fit_ep`] sets them; counts as given, `None` if selected
    /// automatically), for refits such as permutation tests. Models saved
    /// before this field existed load with defaults.
    #[cfg_attr(feature = "serde", serde(default))]
    pub options: OplsOptions,
}

#[derive(Clone)]
pub(crate) struct Core<K> {
    /// `(w_o, t_o, p_o)` per orthogonal component.
    pub ortho: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    pub r2x_ortho_ss: Vec<f64>,
    /// Predictive components of the models with `0..=K` orthogonal
    /// components; the last is the model's.
    pub stages: Vec<Vec<Component>>,
    pub r2x_pred_ss: Vec<f64>,
    /// Residual kernel after all components.
    pub e: K,
}

/// `n_pred` PLS components of `e` and `y`; returns them, their X sums of
/// squares and the deflated kernel.
fn predictive<K: Kernel>(e: &K, y: &Mat, n_pred: usize, tol: f64, max_iter: usize) -> (Vec<Component>, Vec<f64>, K) {
    let mut e = e.clone();
    let mut f = y.clone();
    let mut comps = vec![];
    let mut ss = vec![];
    for _ in 0..n_pred {
        let c = pls_component(&e, &f, tol, max_iter);
        ss.push(e.outer_ss(&c.t, &c.p));
        e.deflate(&c.t, &c.p);
        deflate_y(&mut f, &c.t, &c.c);
        comps.push(c);
    }
    (comps, ss, e)
}

/// Orthonormal basis of the span of `E'y_k` over the columns of `y`.
fn response_basis<K: Kernel>(e: &K, y: &Mat) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = vec![];
    for k in 0..y.ncols() {
        let mut v = e.tmul_scaled(y.col(k));
        let n0 = dot(&v, &v).sqrt();
        for _pass in 0..2 {
            for b in &basis {
                let c = dot(b, &v);
                v.iter_mut().zip(b).for_each(|(a, bj)| *a -= c * bj);
            }
        }
        let nv = dot(&v, &v).sqrt();
        if nv > 1e-10 * n0.max(f64::MIN_POSITIVE) {
            v.iter_mut().for_each(|a| *a /= nv);
            basis.push(v);
        }
    }
    basis
}

/// OPLS on a scaled kernel and scaled, complete `y`.
pub(crate) fn opls_core<K: Kernel>(
    k0: &K,
    y: &Mat,
    n_pred: usize,
    n_ortho: usize,
    tol: f64,
    max_iter: usize,
) -> Core<K> {
    let mut e = k0.clone();
    let mut ortho = vec![];
    let mut r2x_ortho_ss = vec![];
    let mut stages = vec![];
    loop {
        let (comps, ss, e_pred) = predictive(&e, y, n_pred, tol, max_iter);
        if ortho.len() == n_ortho {
            stages.push(comps);
            return Core { ortho, r2x_ortho_ss, stages, r2x_pred_ss: ss, e: e_pred };
        }
        // The loading of the first PLS component, without the part along E'Y.
        let pls1 = if n_pred > 0 { comps[0].p.clone() } else { pls_component(&e, y, tol, max_iter).p };
        stages.push(comps);
        let mut wo = pls1;
        for b in response_basis(&e, y) {
            let c = dot(&b, &wo);
            wo.iter_mut().zip(&b).for_each(|(a, bj)| *a -= c * bj);
        }
        normalize(&mut wo);
        let to = e.mul(&wo);
        let po = e.tmul_scaled(&to);
        r2x_ortho_ss.push(e.outer_ss(&to, &po));
        e.deflate(&to, &po);
        ortho.push((wo, to, po));
    }
}

/// Predictions (scaled units) from predictive components applied to `e`.
fn predict_comps<K: Kernel>(e: &K, comps: &[Component], m: usize) -> Mat {
    let mut e = e.clone();
    let mut yp = Mat::zeros(e.nrows(), m);
    for c in comps {
        let t = e.mul(&c.w);
        for k in 0..m {
            yp.col_mut(k).iter_mut().zip(&t).for_each(|(v, ti)| *v += ti * c.c[k]);
        }
        e.deflate(&t, &c.p);
    }
    yp
}

/// Numerical rank of a (scaled, complete) Y.
fn y_rank(y: &Mat) -> usize {
    let (vals, _) = sym_eigen(&y.transpose().matmul(y));
    let top = vals.iter().cloned().fold(0.0, f64::max);
    vals.iter().filter(|&&v| v > 1e-10 * top).count()
}

fn ss(m: &Mat) -> f64 {
    m.as_slice().iter().map(|v| v * v).sum()
}

fn sub_ss(a: &Mat, b: &Mat) -> f64 {
    a.as_slice().iter().zip(b.as_slice()).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn fitted_scaled(comps: &[Component], n: usize, m: usize) -> Mat {
    let mut yp = Mat::zeros(n, m);
    for c in comps {
        for k in 0..m {
            yp.col_mut(k).iter_mut().zip(&c.t).for_each(|(v, ti)| *v += ti * c.c[k]);
        }
    }
    yp
}

/// The matrices of a fitted core.
struct Parts {
    scores: Mat,
    loadings: Mat,
    weights: Mat,
    y_weights: Mat,
    y_scores: Mat,
    ortho_scores: Mat,
    ortho_loadings: Mat,
    ortho_weights: Mat,
    vip_pred: Vec<f64>,
    vip_ortho: Vec<f64>,
}

impl Parts {
    fn new<K: Kernel>(core: &Core<K>) -> Parts {
        let comps = core.stages.last().expect("final stage");
        let n = comps.first().map_or(0, |c| c.t.len());
        let p = comps.first().map_or(0, |c| c.w.len());
        let m = comps.first().map_or(0, |c| c.c.len());
        let mut parts = Parts {
            scores: Mat::empty(n),
            loadings: Mat::empty(p),
            weights: Mat::empty(p),
            y_weights: Mat::empty(m),
            y_scores: Mat::empty(n),
            ortho_scores: Mat::empty(n),
            ortho_loadings: Mat::empty(p),
            ortho_weights: Mat::empty(p),
            vip_pred: vec![],
            vip_ortho: vec![],
        };
        for (wo, to, po) in &core.ortho {
            parts.ortho_weights.push_col(wo);
            parts.ortho_scores.push_col(to);
            parts.ortho_loadings.push_col(po);
        }
        let mut ssy_pred = vec![];
        for c in comps {
            parts.scores.push_col(&c.t);
            parts.loadings.push_col(&c.p);
            parts.weights.push_col(&c.w);
            parts.y_weights.push_col(&c.c);
            parts.y_scores.push_col(&c.u);
            ssy_pred.push(dot(&c.t, &c.t) * dot(&c.c, &c.c));
        }
        let (vp, vo) = vip4(&parts.loadings, &core.r2x_pred_ss, &ssy_pred, &parts.ortho_loadings, &core.r2x_ortho_ss);
        parts.vip_pred = vp;
        parts.vip_ortho = vo;
        parts
    }

    /// Coefficients for scaled data, `B = R_pred C'`.
    fn coefficients(&self) -> Mat {
        let r = projection_weights(&self.weights, &self.loadings, &self.ortho_weights, &self.ortho_loadings);
        let mut rp = Mat::empty(r.nrows());
        for a in 0..self.loadings.ncols() {
            rp.push_col(r.col(a));
        }
        rp.matmul(&self.y_weights.transpose())
    }
}

/// Weights `R` with `[T T_o] = X_s R`: `t_ok = X M_{k-1} w_ok` and
/// `T = X M_K W*`, with `M_k = (I - w_o1 p_o1') ... (I - w_ok p_ok')`.
fn projection_weights(w: &Mat, p: &Mat, wo: &Mat, po: &Mat) -> Mat {
    let apply_m = |mut v: Vec<f64>, k: usize| {
        for i in (0..k).rev() {
            let c = dot(po.col(i), &v);
            v.iter_mut().zip(wo.col(i)).for_each(|(a, w)| *a -= c * w);
        }
        v
    };
    let ws = pls::w_star(w, p);
    let mut r = Mat::empty(w.nrows());
    for a in 0..w.ncols() {
        r.push_col(&apply_m(ws.col(a).to_vec(), wo.ncols()));
    }
    for k in 0..wo.ncols() {
        r.push_col(&apply_m(wo.col(k).to_vec(), k));
    }
    r
}

impl Opls {
    /// Fit OPLS of a single response `y` on `x` (unscaled; dense with
    /// optional missing values, sparse, or on a GPU).
    pub fn fit<D: Data>(x: &D, y: &[f64], opts: &OplsOptions) -> Result<Opls> {
        Self::fit_multi(x, &Mat::from_column(y), opts)
    }

    /// Fit OPLS of several responses (the columns of `y`).
    pub fn fit_multi<D: Data>(x: &D, y: &Mat, opts: &OplsOptions) -> Result<Opls> {
        Self::fit_multi_with_scaler(x, y, ColumnScaler::fit_data(x, opts.scaling), opts)
    }

    /// Fit with a given X scaler instead of `opts.scaling` (used for
    /// block-weighted multiblock models). Cross-validation keeps it fixed.
    pub fn fit_multi_with_scaler<D: Data>(x: &D, y: &Mat, x_scaler: ColumnScaler, opts: &OplsOptions) -> Result<Opls> {
        let (n, p) = (x.nrows(), x.ncols());
        if x_scaler.mean.len() != p {
            return Err(ChemoError::Shape("scaler and matrix differ in columns".into()));
        }
        if y.nrows() != n {
            return Err(ChemoError::Shape(format!("X has {n} rows but Y has {}", y.nrows())));
        }
        if y.ncols() == 0 {
            return Err(ChemoError::Shape("Y has no columns".into()));
        }
        if y.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(ChemoError::Param("Y must have only finite values".into()));
        }
        if n < 3 || p < 1 {
            return Err(ChemoError::Shape(format!("OPLS needs at least 3 rows and 1 column, got {n} x {p}")));
        }
        let max_rank = (n - 1).min(p);
        let y_scaler = ColumnScaler::fit(y, opts.y_scaling);
        let k0 = x.kernel(&x_scaler, opts.missing)?;
        let ys = y_scaler.transform(y)?;
        let m = ys.ncols();
        let ss_x = k0.sum_sq();
        let ss_y = ss(&ys);
        if ss_y <= 0.0 {
            return Err(ChemoError::Param("Y has no variance".into()));
        }
        let n_pred = opts.n_pred.unwrap_or_else(|| y_rank(&ys));
        if n_pred == 0 || n_pred > max_rank {
            return Err(ChemoError::Param(format!("n_pred must be between 1 and {max_rank}")));
        }

        let n_ortho = match opts.n_ortho {
            Some(k) => k,
            None => {
                let folds = opts
                    .folds
                    .as_ref()
                    .ok_or_else(|| ChemoError::Param("automatic component selection needs cross-validation".into()))?;
                let max_ortho = (max_rank - n_pred).min(OPLS_AUTO_MAX_ORTHO);
                auto_ortho(&k0, &ys, n_pred, folds, max_ortho, opts)?
            }
        };
        if n_ortho + n_pred > max_rank {
            return Err(ChemoError::Param(format!("n_pred + n_ortho must be <= {max_rank}")));
        }

        let core = opls_core(&k0, &ys, n_pred, n_ortho, opts.tol, opts.max_iter);
        let comps = core.stages.last().expect("final stage");
        let fit = fitted_scaled(comps, n, m);

        let parts = Parts::new(&core);
        let (q2_by_ortho, cv_predictions, segment_models) = match &opts.folds {
            Some(f) => {
                let (press, pred, mut seg) = cv_press(&k0, &ys, n_pred, n_ortho, f, opts, true)?;
                seg.loadings.iter_mut().for_each(|l| align_signs(l, &parts.loadings));
                (press.iter().map(|pr| 1.0 - pr / ss_y).collect(), Some(y_scaler.inverse_transform(&pred)?), Some(seg))
            }
            None => (vec![], None, None),
        };
        Ok(Opls {
            residuals: Residuals::from_kernels(&k0, &core.e),
            vip_pred: parts.vip_pred,
            vip_ortho: parts.vip_ortho,
            x_scaler,
            y_scaler,
            scores: parts.scores,
            loadings: parts.loadings,
            weights: parts.weights,
            y_weights: parts.y_weights,
            y_scores: parts.y_scores,
            ortho_scores: parts.ortho_scores,
            ortho_loadings: parts.ortho_loadings,
            ortho_weights: parts.ortho_weights,
            r2x_pred: core.r2x_pred_ss.iter().map(|s| s / ss_x).collect(),
            r2x_ortho: core.r2x_ortho_ss.iter().map(|s| s / ss_x).collect(),
            r2y: 1.0 - sub_ss(&ys, &fit) / ss_y,
            q2: q2_by_ortho.last().copied(),
            q2_by_ortho,
            cv_predictions,
            segment_models,
            classes: None,
            missing: opts.missing,
            options: opts.clone(),
        })
    }

    /// OPLS-DA; `labels` gives the class of each observation. Classes are
    /// sorted. With two classes y is a single column, 1 for the second class
    /// (as R ropls); with `G > 2` classes Y has one indicator column per
    /// class and the model `G - 1` predictive components by default.
    pub fn fit_da<D: Data, S: AsRef<str>>(x: &D, labels: &[S], opts: &OplsOptions) -> Result<Opls> {
        let (y, classes) = dummy_y(labels)?;
        Self::fit_dummy(x, y, classes, opts)
    }

    /// OPLS-DA with the classes in the given order: with two classes, y is 1
    /// for `classes[1]` (as for the levels of an R factor).
    pub fn fit_da_ordered<D: Data, S: AsRef<str>, C: AsRef<str>>(
        x: &D,
        labels: &[S],
        classes: &[C],
        opts: &OplsOptions,
    ) -> Result<Opls> {
        let (y, classes) = dummy_y_ordered(labels, classes)?;
        Self::fit_dummy(x, y, classes, opts)
    }

    /// OPLS effect projections (OPLS-EP; Jonsson et al. 2015) for paired
    /// designs: `diff` holds one row per pair, the difference between the
    /// two conditions (see [`crate::multilevel::paired_differences`]). The
    /// model is fitted against `y = 1` with neither X nor y centred, so the
    /// predictive component describes the effect common to all pairs; X is
    /// scaled as `opts.scaling` without centring ([`Scaling::uncentred`]).
    /// Each pair is one observation, so cross-validation leaves out whole
    /// pairs. Test significance with
    /// [`crate::validation::permutation_test_ep`].
    pub fn fit_ep<D: Data>(diff: &D, opts: &OplsOptions) -> Result<Opls> {
        let o = OplsOptions {
            scaling: opts.scaling.uncentred(),
            y_scaling: Scaling::None,
            n_pred: Some(1),
            ..opts.clone()
        };
        Self::fit_multi(diff, &Mat::from_column(&vec![1.0; diff.nrows()]), &o)
    }

    fn fit_dummy<D: Data>(x: &D, y: Mat, classes: Vec<String>, opts: &OplsOptions) -> Result<Opls> {
        let mut m = Self::fit_multi(x, &y, opts)?;
        m.classes = Some(classes);
        Ok(m)
    }

    /// For OPLS-DA, the class of each response column (see
    /// [`crate::pls::response_classes`]); `None` for regression.
    pub fn response_classes(&self) -> Option<&[String]> {
        self.classes.as_deref().map(crate::pls::response_classes)
    }

    pub fn n_pred(&self) -> usize {
        self.scores.ncols()
    }

    pub fn n_ortho(&self) -> usize {
        self.ortho_scores.ncols()
    }

    /// Cumulative R2X of predictive and orthogonal components.
    pub fn r2x_total(&self) -> f64 {
        self.r2x_pred.iter().sum::<f64>() + self.r2x_ortho.iter().sum::<f64>()
    }

    /// Predictive and orthogonal scores of new (unscaled) observations.
    pub fn transform<D: Data>(&self, x: &D) -> Result<(Mat, Mat)> {
        let s = self.project(x)?.scores;
        let a = self.n_pred();
        let pick = |r: std::ops::Range<usize>| {
            let mut m = Mat::empty(s.nrows());
            for k in r {
                m.push_col(s.col(k));
            }
            m
        };
        Ok((pick(0..a), pick(a..a + self.n_ortho())))
    }

    fn unscale(&self, t: &Mat) -> Result<Mat> {
        let ys = t.matmul(&self.y_weights.transpose());
        self.y_scaler.inverse_transform(&ys)
    }

    /// Predicted Y in original units (`n x m`).
    pub fn predict<D: Data>(&self, x: &D) -> Result<Mat> {
        let (t, _) = self.transform(x)?;
        self.unscale(&t)
    }

    /// Fitted Y for the training data, in original units.
    pub fn fitted(&self) -> Mat {
        self.unscale(&self.scores).expect("consistent shapes")
    }

    /// Root mean square error of estimation per response,
    /// `sqrt(SS(y - y_fit) / (n - 1 - A))` with `A = n_pred + n_ortho`.
    pub fn rmsee(&self, y: &Mat) -> Result<Vec<f64>> {
        pls::rmsee(y, &self.fitted(), self.n_pred() + self.n_ortho())
    }

    /// Root mean square error of cross-validation per response,
    /// `sqrt(PRESS / n)`.
    pub fn rmsecv(&self, y: &Mat) -> Option<Vec<f64>> {
        let cv = self.cv_predictions.as_ref()?;
        let n = y.nrows() as f64;
        Some(
            (0..y.ncols())
                .map(|k| (y.col(k).iter().zip(cv.col(k)).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / n).sqrt())
                .collect(),
        )
    }

    /// Regression coefficients for scaled data, `Y_s = X_s B` (`p x m`):
    /// `B = R_pred C'`, with `R_pred` the projection weights of `T`.
    pub fn coefficients(&self) -> Mat {
        let r = self.projection_weights();
        let mut rp = Mat::empty(r.nrows());
        for a in 0..self.n_pred() {
            rp.push_col(r.col(a));
        }
        rp.matmul(&self.y_weights.transpose())
    }

    /// Regression coefficients for unscaled data, `y_k = b0_k + x'b_k`.
    pub fn coefficients_original(&self) -> (Vec<f64>, Mat) {
        pls::original_coefficients(&self.coefficients(), &self.x_scaler, &self.y_scaler)
    }

    /// Predicted class (OPLS-DA only): with two classes, the second when the
    /// predicted y exceeds 0.5; otherwise the class with the largest
    /// predicted indicator.
    pub fn predict_class<D: Data>(&self, x: &D) -> Result<Vec<String>> {
        let classes = self.classes.as_ref().ok_or_else(|| ChemoError::Param("not an OPLS-DA model".into()))?;
        Ok(pls::classify(&self.predict(x)?, classes))
    }

    /// Cross-validated class predictions (OPLS-DA with cross-validation).
    pub fn cv_classes(&self) -> Option<Vec<String>> {
        Some(pls::classify(self.cv_predictions.as_ref()?, self.classes.as_ref()?))
    }

    /// S-plot coordinates per variable and predictive component (`p x A`):
    /// covariance `p(cov)` and correlation `p(corr)` of each predictive score
    /// with each scaled X variable (Wiklund et al. 2008). All scores are
    /// mutually orthogonal, so `X_s't_a = p_a t_a't_a`.
    pub fn s_plot(&self) -> (Mat, Mat) {
        let (n, p) = (self.scores.nrows() as f64, self.loadings.nrows());
        let mut cov = Mat::zeros(p, self.n_pred());
        let mut corr = Mat::zeros(p, self.n_pred());
        for a in 0..self.n_pred() {
            let t = self.scores.col(a);
            let tt = dot(t, t);
            let sd_t = (tt / (n - 1.0)).sqrt();
            for j in 0..p {
                let c = self.loadings.get(j, a) * tt / (n - 1.0);
                let sd_x = (self.residuals.col_ss_total[j] / (n - 1.0)).sqrt();
                cov.set(j, a, c);
                corr.set(j, a, if sd_x > 0.0 { c / (sd_t * sd_x) } else { 0.0 });
            }
        }
        (cov, corr)
    }
}

impl LatentModel for Opls {
    fn x_scaler(&self) -> &ColumnScaler {
        &self.x_scaler
    }
    fn all_scores(&self) -> Mat {
        let mut s = self.scores.clone();
        for k in 0..self.n_ortho() {
            s.push_col(self.ortho_scores.col(k));
        }
        s
    }
    fn projection_weights(&self) -> Mat {
        projection_weights(&self.weights, &self.loadings, &self.ortho_weights, &self.ortho_loadings)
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
        let mut s = Mat::empty(k.nrows());
        for a in 0..self.n_pred() {
            let t = k.mul(self.weights.col(a));
            k.deflate(&t, self.loadings.col(a));
            s.push_col(&t);
        }
        for c in &to {
            s.push_col(c);
        }
        (s, k)
    }
}

/// VIP4 (Galindo-Prieto et al. 2014). Each block's squared normalised
/// loadings are weighted by the sums of squares its components explain:
/// predictive components by `SSX_a SSY_a`, orthogonal ones (which explain no
/// Y) by `SSX_o`:
/// `VIP_pred = sqrt(K sum_a SSX_a SSY_a (p_a / |p_a|)^2 / sum_a SSX_a SSY_a)`
/// (`sqrt(K) |p| / |p|` for one predictive component) and
/// `VIP_ortho = sqrt(K sum_o SSX_o (p_o / |p_o|)^2 / sum_o SSX_o)`.
fn vip4(p: &Mat, ssx_pred: &[f64], ssy_pred: &[f64], po: &Mat, ssx_ortho: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let k = p.nrows();
    let block = |l: &Mat, wts: &[f64]| -> Vec<f64> {
        let tot: f64 = wts.iter().sum();
        if l.ncols() == 0 || tot <= 0.0 {
            return vec![];
        }
        let norms: Vec<f64> = (0..l.ncols()).map(|a| dot(l.col(a), l.col(a))).collect();
        (0..k)
            .map(|j| {
                let s: f64 = (0..l.ncols()).map(|a| wts[a] * l.get(j, a).powi(2) / norms[a]).sum();
                (k as f64 * s / tot).sqrt()
            })
            .collect()
    };
    let wp: Vec<f64> = ssx_pred.iter().zip(ssy_pred).map(|(a, b)| a * b).collect();
    (block(p, &wp), block(po, ssx_ortho))
}

/// ropls' automatic number of orthogonal components (at most `max_ortho`).
fn auto_ortho<K: Kernel>(
    k0: &K,
    ys: &Mat,
    n_pred: usize,
    folds: &Folds,
    max_ortho: usize,
    opts: &OplsOptions,
) -> Result<usize> {
    let ss_y = ss(ys);
    let core = opls_core(k0, ys, n_pred, max_ortho, opts.tol, opts.max_iter);
    let r2y: Vec<f64> =
        core.stages.iter().map(|c| 1.0 - sub_ss(ys, &fitted_scaled(c, ys.nrows(), ys.ncols())) / ss_y).collect();
    let (press, _, _) = cv_press(k0, ys, n_pred, max_ortho, folds, opts, false)?;
    let q2: Vec<f64> = press.iter().map(|pr| 1.0 - pr / ss_y).collect();
    // The predictive components: the PLS rule.
    let q2_limit = if ys.nrows() > 100 { 0.0 } else { 0.05 };
    if r2y[0] < 0.01 || q2[0] < q2_limit {
        return Err(ChemoError::NoSignificantComponent);
    }
    let k = (1..=max_ortho).take_while(|&k| q2[k] - q2[k - 1] >= 0.01 && r2y[k] - r2y[k - 1] >= 0.01).count();
    if k == 0 {
        return Err(ChemoError::NoSignificantComponent);
    }
    Ok(k)
}

/// Cross-validated PRESS (scaled Y, pooled) of the OPLS models with
/// `0..=n_ortho` orthogonal components, and the held-out predictions (scaled)
/// of the full model. Each segment's model is refitted on the other rows of
/// the already-scaled data. With `keep`, also the segment models'
/// coefficients, loadings and predictive VIP.
pub(crate) fn cv_press<K: Kernel>(
    k0: &K,
    ys: &Mat,
    n_pred: usize,
    n_ortho: usize,
    folds: &Folds,
    opts: &OplsOptions,
    keep: bool,
) -> Result<(Vec<f64>, Mat, SegmentModels)> {
    let splits = folds.splits(k0.nrows())?;
    let m = ys.ncols();
    type Fold = (Vec<f64>, Vec<usize>, Mat, Option<(Mat, Mat, Vec<f64>)>);
    let parts: Vec<Fold> = splits
        .par_iter()
        .map(|(train, test)| {
            let core =
                opls_core(&k0.select_rows(train), &ys.select_rows(train), n_pred, n_ortho, opts.tol, opts.max_iter);
            let ytest = ys.select_rows(test);
            let mut e = k0.select_rows(test);
            let mut press = vec![0.0; n_ortho + 1];
            let mut last = Mat::zeros(test.len(), m);
            for (k, comps) in core.stages.iter().enumerate() {
                if k > 0 {
                    let (wo, _, po) = &core.ortho[k - 1];
                    let to = e.mul(wo);
                    e.deflate(&to, po);
                }
                last = predict_comps(&e, comps, m);
                press[k] = sub_ss(&ytest, &last);
            }
            let params = keep.then(|| {
                let pt = Parts::new(&core);
                (pt.coefficients(), pt.loadings, pt.vip_pred)
            });
            (press, test.clone(), last, params)
        })
        .collect();
    let mut press = vec![0.0; n_ortho + 1];
    let mut pred = Mat::zeros(ys.nrows(), m);
    let mut seg = SegmentModels::default();
    for (pr, test, last, params) in parts {
        if let Some((b, l, v)) = params {
            seg.coefficients.push(b);
            seg.loadings.push(l);
            seg.vip.push(v);
        }
        press.iter_mut().zip(&pr).for_each(|(a, b)| *a += b);
        for k in 0..m {
            for (r, &i) in test.iter().enumerate() {
                pred.set(i, k, last.get(r, k));
            }
        }
    }
    Ok((press, pred, seg))
}
