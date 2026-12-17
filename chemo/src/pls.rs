//! PLS regression and PLS-DA by NIPALS, with cross-validation.

use rayon::prelude::*;

use crate::cv::Folds;
use crate::diagnostics::{LatentModel, Residuals};
use crate::jackknife::{align_signs, SegmentModels};
use crate::kernel::{Data, Kernel};
use crate::mat::{dot, normalize, solve, Mat, MissingScores};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::{ChemoError, Result};

/// Maximum number of components tried by automatic selection.
pub const PLS_AUTO_MAX: usize = 10;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlsOptions {
    /// Number of components; `None` selects them by cross-validation (see
    /// [`Pls::fit`]).
    pub n_components: Option<usize>,
    /// Scaling of X.
    pub scaling: Scaling,
    /// Scaling of Y. ropls scales Y like X.
    pub y_scaling: Scaling,
    /// Cross-validation segments; `None` skips cross-validation (and is not
    /// allowed with automatic component selection).
    pub folds: Option<Folds>,
    pub tol: f64,
    pub max_iter: usize,
    /// Score computation for rows with missing values.
    pub missing: MissingScores,
}

impl Default for PlsOptions {
    fn default() -> Self {
        PlsOptions {
            n_components: None,
            scaling: Scaling::UnitVariance,
            y_scaling: Scaling::UnitVariance,
            folds: Some(Folds::default()),
            tol: 1e-12,
            max_iter: 10_000,
            missing: MissingScores::default(),
        }
    }
}

/// A fitted PLS (or PLS-DA) model. All matrices refer to the scaled data.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pls {
    pub x_scaler: ColumnScaler,
    pub y_scaler: ColumnScaler,
    /// X scores `T` (`n x A`).
    pub scores: Mat,
    /// X loadings `P` (`p x A`).
    pub loadings: Mat,
    /// X weights `W` (`p x A`), unit norm, for the deflated X.
    pub weights: Mat,
    /// `W* = W (P'W)^-1`: weights for the undeflated X, `T = X W*`.
    pub weights_star: Mat,
    /// Y weights `C` (`m x A`).
    pub y_weights: Mat,
    /// Y scores `U` (`n x A`).
    pub y_scores: Mat,
    /// Regression coefficients for scaled data, `B = W* C'` (`p x m`).
    pub coefficients: Mat,
    pub r2x: Vec<f64>,
    pub r2x_cum: Vec<f64>,
    pub r2y: Vec<f64>,
    pub r2y_cum: Vec<f64>,
    /// Per-component Q2, `1 - PRESS_a / SS_{a-1}`; empty without
    /// cross-validation.
    pub q2: Vec<f64>,
    pub q2_cum: Vec<f64>,
    /// Cross-validated predictions of Y (original units) from models refitted
    /// without each segment, with all components; `None` without
    /// cross-validation.
    pub cv_predictions: Option<Mat>,
    /// Parameters of the models refitted without each cross-validation
    /// segment, for jack-knife intervals; `None` without cross-validation.
    pub segment_models: Option<SegmentModels>,
    /// Variable importance in projection, one per X variable.
    pub vip: Vec<f64>,
    pub iterations: Vec<usize>,
    /// Class labels when the model is a PLS-DA (see [`Pls::fit_da`]).
    pub classes: Option<Vec<String>>,
    pub residuals: Residuals,
    pub missing: MissingScores,
    /// The options the model was fitted with (`n_components` as given:
    /// `None` if selected automatically), for refits such as permutation
    /// tests. Models saved before this field existed load with defaults.
    #[cfg_attr(feature = "serde", serde(default))]
    pub options: PlsOptions,
}

#[derive(Clone)]
pub(crate) struct Component {
    pub t: Vec<f64>,
    pub u: Vec<f64>,
    pub w: Vec<f64>,
    pub p: Vec<f64>,
    pub c: Vec<f64>,
    pub iter: usize,
}

/// One NIPALS PLS component of the (deflated, scaled) `e` and `f`. `f` must
/// be complete.
pub(crate) fn pls_component<K: Kernel>(e: &K, f: &Mat, tol: f64, max_iter: usize) -> Component {
    let m = f.ncols();
    let j0 = (0..m).max_by(|&a, &b| dot(f.col(a), f.col(a)).total_cmp(&dot(f.col(b), f.col(b)))).unwrap_or(0);
    let mut u = f.col(j0).to_vec();
    let mut t = vec![0.0; e.nrows()];
    let mut w = vec![];
    let mut c = vec![];
    let mut iter = 0;
    while iter < max_iter {
        iter += 1;
        w = e.tmul_scaled(&u);
        normalize(&mut w);
        let t_new = e.mul(&w);
        let tt = dot(&t_new, &t_new);
        c = (0..m).map(|k| dot(f.col(k), &t_new) / tt).collect();
        let cc = dot(&c, &c);
        u = (0..e.nrows()).map(|i| (0..m).map(|k| f.get(i, k) * c[k]).sum::<f64>() / cc).collect();
        let diff: f64 = t_new.iter().zip(&t).map(|(a, b)| (a - b) * (a - b)).sum();
        t = t_new;
        if m == 1 || diff <= tol * tol * tt.max(f64::MIN_POSITIVE) {
            break;
        }
    }
    let p = e.tmul_scaled(&t);
    Component { t, u, w, p, c, iter }
}

pub(crate) fn deflate_y(f: &mut Mat, t: &[f64], c: &[f64]) {
    for (k, &ck) in c.iter().enumerate() {
        for (fi, &ti) in f.col_mut(k).iter_mut().zip(t) {
            *fi -= ti * ck;
        }
    }
}

pub(crate) struct CoreFit<K> {
    pub comps: Vec<Component>,
    pub r2x: Vec<f64>,
    pub r2y: Vec<f64>,
    pub q2: Vec<f64>,
    pub e: K,
}

/// NIPALS PLS on a scaled kernel and scaled Y. With `splits`, each component
/// is cross-validated on the deflated matrices (SIMCA's scheme). With `auto`,
/// stops at the first component failing the N4/R1 rules.
pub(crate) fn fit_core<K: Kernel>(
    k0: &K,
    ys: &Mat,
    target: usize,
    auto: bool,
    splits: Option<&[(Vec<usize>, Vec<usize>)]>,
    tol: f64,
    max_iter: usize,
) -> CoreFit<K> {
    let n = k0.nrows();
    let q2_limit = if n > 100 { 0.0 } else { 0.05 };
    let ss_x = k0.sum_sq();
    let ss_y = ys.sum_sq();
    let mut e = k0.clone();
    let mut f = ys.clone();
    let mut out = CoreFit { comps: vec![], r2x: vec![], r2y: vec![], q2: vec![], e: k0.clone() };
    for _ in 0..target {
        let press = splits.map(|s| press_one_component(&e, &f, s, tol, max_iter));
        let comp = pls_component(&e, &f, tol, max_iter);
        let ss_f = f.sum_sq();
        let r2y_a = dot(&comp.t, &comp.t) * dot(&comp.c, &comp.c) / ss_y;
        let q2_a = press.map(|pr| 1.0 - pr / ss_f);
        if auto && (r2y_a < 0.01 || q2_a.unwrap_or(1.0) < q2_limit) {
            break;
        }
        out.r2x.push(e.outer_ss(&comp.t, &comp.p) / ss_x);
        out.r2y.push(r2y_a);
        if let Some(q) = q2_a {
            out.q2.push(q);
        }
        e.deflate(&comp.t, &comp.p);
        deflate_y(&mut f, &comp.t, &comp.c);
        out.comps.push(comp);
    }
    out.e = e;
    out
}

/// Scaled predictions of a kernel (rows to predict) from components.
pub(crate) fn predict_scaled<K: Kernel>(mut k: K, comps: &[Component], m: usize) -> Mat {
    let mut y = Mat::zeros(k.nrows(), m);
    for c in comps {
        let t = k.mul(&c.w);
        k.deflate(&t, &c.p);
        deflate_y(&mut y, &t, &c.c.iter().map(|v| -v).collect::<Vec<_>>());
    }
    y
}

impl Pls {
    /// Fit a PLS regression of `y` (`n x m`, complete) on `x` (`n x p`; dense
    /// with optional missing values, sparse, or on a GPU).
    ///
    /// With `n_components = None`, components are added (at most
    /// [`PLS_AUTO_MAX`]) while the new component has R2Y >= 0.01 and
    /// Q2 >= 0.05 (Q2 >= 0 with more than 100 observations): the N4 and R1
    /// rules of SIMCA and ropls.
    pub fn fit<D: Data>(x: &D, y: &Mat, opts: &PlsOptions) -> Result<Pls> {
        Self::fit_with_scaler(x, y, ColumnScaler::fit_data(x, opts.scaling), opts)
    }

    /// Fit with a given X scaler instead of `opts.scaling` (used for
    /// block-scaled multiblock models).
    pub fn fit_with_scaler<D: Data>(x: &D, y: &Mat, x_scaler: ColumnScaler, opts: &PlsOptions) -> Result<Pls> {
        let (n, p) = (x.nrows(), x.ncols());
        if y.nrows() != n {
            return Err(ChemoError::Shape(format!("X has {n} rows but Y has {}", y.nrows())));
        }
        if y.ncols() == 0 || y.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(ChemoError::Param("Y must have at least one column and only finite values".into()));
        }
        if n < 3 || p < 1 {
            return Err(ChemoError::Shape(format!("PLS needs at least 3 rows and 1 column, got {n} x {p}")));
        }
        let y_scaler = ColumnScaler::fit(y, opts.y_scaling);
        let k0 = x.kernel(&x_scaler, opts.missing)?;
        let ys = y_scaler.transform(y)?;
        if ys.sum_sq() <= 0.0 {
            return Err(ChemoError::Param("Y has no variance".into()));
        }
        let max_rank = (n - 1).min(p);
        let (target, auto) = match opts.n_components {
            Some(a) if a == 0 || a > max_rank => {
                return Err(ChemoError::Param(format!("n_components must be in 1..={max_rank}")))
            }
            Some(a) => (a, false),
            None => {
                if opts.folds.is_none() {
                    return Err(ChemoError::Param("automatic component selection needs cross-validation".into()));
                }
                (PLS_AUTO_MAX.min(max_rank), true)
            }
        };
        let splits = match &opts.folds {
            Some(f) => Some(f.splits(n)?),
            None => None,
        };
        let core = fit_core(&k0, &ys, target, auto, splits.as_deref(), opts.tol, opts.max_iter);
        if core.comps.is_empty() {
            return Err(ChemoError::NoSignificantComponent);
        }
        let a = core.comps.len();
        let (cv_predictions, segment_models) = match &splits {
            Some(s) => {
                let (yp, seg) = cv_predict(&k0, &ys, s, a, opts);
                (Some(y_scaler.inverse_transform(&yp)?), Some(seg))
            }
            None => (None, None),
        };
        let residuals = Residuals::from_kernels(&k0, &core.e);
        let mut m = Self::assemble(x_scaler, y_scaler, core.comps, core.r2x, core.r2y, core.q2, residuals);
        m.cv_predictions = cv_predictions;
        m.segment_models = segment_models.map(|mut s| {
            s.loadings.iter_mut().for_each(|l| align_signs(l, &m.loadings));
            s
        });
        m.missing = opts.missing;
        m.options = opts.clone();
        Ok(m)
    }

    /// PLS-DA: `labels` are class names, one per observation. Classes are
    /// sorted; with two classes Y is a single 0/1 column (1 for the second
    /// class), otherwise one indicator column per class.
    pub fn fit_da<D: Data, S: AsRef<str>>(x: &D, labels: &[S], opts: &PlsOptions) -> Result<Pls> {
        let (y, classes) = dummy_y(labels)?;
        let mut m = Self::fit(x, &y, opts)?;
        m.classes = Some(classes);
        Ok(m)
    }

    /// PLS-DA with the classes in the given order (see [`dummy_y_ordered`]).
    pub fn fit_da_ordered<D: Data, S: AsRef<str>, C: AsRef<str>>(
        x: &D,
        labels: &[S],
        classes: &[C],
        opts: &PlsOptions,
    ) -> Result<Pls> {
        let (y, classes) = dummy_y_ordered(labels, classes)?;
        let mut m = Self::fit(x, &y, opts)?;
        m.classes = Some(classes);
        Ok(m)
    }

    fn assemble(
        x_scaler: ColumnScaler,
        y_scaler: ColumnScaler,
        comps: Vec<Component>,
        r2x: Vec<f64>,
        r2y: Vec<f64>,
        q2: Vec<f64>,
        residuals: Residuals,
    ) -> Pls {
        let n = comps[0].t.len();
        let p = comps[0].w.len();
        let m = comps[0].c.len();
        let mut scores = Mat::empty(n);
        let mut y_scores = Mat::empty(n);
        let mut weights = Mat::empty(p);
        let mut loadings = Mat::empty(p);
        let mut y_weights = Mat::empty(m);
        let mut iterations = vec![];
        for c in &comps {
            scores.push_col(&c.t);
            y_scores.push_col(&c.u);
            weights.push_col(&c.w);
            loadings.push_col(&c.p);
            y_weights.push_col(&c.c);
            iterations.push(c.iter);
        }
        let weights_star = w_star(&weights, &loadings);
        let coefficients = weights_star.matmul(&y_weights.transpose());
        let vip = vip_pls(&weights, &r2y);
        Pls {
            x_scaler,
            y_scaler,
            scores,
            loadings,
            weights,
            weights_star,
            y_weights,
            y_scores,
            coefficients,
            r2x_cum: cumsum(&r2x),
            r2x,
            r2y_cum: cumsum(&r2y),
            r2y,
            q2_cum: q2_cumulative(&q2),
            q2,
            cv_predictions: None,
            segment_models: None,
            vip,
            iterations,
            classes: None,
            residuals,
            missing: MissingScores::default(),
            options: PlsOptions::default(),
        }
    }

    pub fn n_components(&self) -> usize {
        self.r2x.len()
    }

    /// X scores of new (unscaled) observations; missing values are allowed.
    pub fn transform<D: Data>(&self, x: &D) -> Result<Mat> {
        Ok(self.project(x)?.scores)
    }

    /// Predicted Y in original units, using all components.
    pub fn predict<D: Data>(&self, x: &D) -> Result<Mat> {
        self.predict_with(x, self.n_components())
    }

    /// Predicted Y in original units, using the first `a` components.
    pub fn predict_with<D: Data>(&self, x: &D, a: usize) -> Result<Mat> {
        let t = self.transform(x)?;
        let mut ys = Mat::zeros(x.nrows(), self.y_weights.nrows());
        for k in 0..ys.ncols() {
            for c in 0..a.min(self.n_components()) {
                let ck = self.y_weights.get(k, c);
                for (yi, &ti) in ys.col_mut(k).iter_mut().zip(t.col(c)) {
                    *yi += ti * ck;
                }
            }
        }
        self.y_scaler.inverse_transform(&ys)
    }

    /// Fitted Y for the training data, in original units.
    pub fn fitted(&self) -> Mat {
        let ys = self.scores.matmul(&self.y_weights.transpose());
        self.y_scaler.inverse_transform(&ys).expect("consistent shapes")
    }

    /// Regression coefficients for unscaled X and Y:
    /// `y = b0 + X B` (returns `(b0, B)` with `B` of size `p x m`).
    pub fn coefficients_original(&self) -> (Vec<f64>, Mat) {
        original_coefficients(&self.coefficients, &self.x_scaler, &self.y_scaler)
    }

    /// Root mean square error of estimation per Y column:
    /// `sqrt(SS(y - y_fit) / (n - 1 - A))`.
    pub fn rmsee(&self, y: &Mat) -> Result<Vec<f64>> {
        rmsee(y, &self.fitted(), self.n_components())
    }

    /// Root mean square error of cross-validation per Y column:
    /// `sqrt(PRESS / n)` from [`Pls::cv_predictions`].
    pub fn rmsecv(&self, y: &Mat) -> Option<Vec<f64>> {
        let cv = self.cv_predictions.as_ref()?;
        Some(
            (0..y.ncols())
                .map(|k| {
                    let ss: f64 = y.col(k).iter().zip(cv.col(k)).map(|(a, b)| (a - b).powi(2)).sum();
                    (ss / y.nrows() as f64).sqrt()
                })
                .collect(),
        )
    }

    /// Predicted class for each observation (PLS-DA only): the class with the
    /// largest predicted indicator, or for two classes the second class when
    /// the prediction exceeds 0.5.
    pub fn predict_class<D: Data>(&self, x: &D) -> Result<Vec<String>> {
        let classes = self.classes.as_ref().ok_or_else(|| ChemoError::Param("not a PLS-DA model".into()))?;
        Ok(classify(&self.predict(x)?, classes))
    }

    /// Cross-validated class predictions (PLS-DA with cross-validation).
    pub fn cv_classes(&self) -> Option<Vec<String>> {
        Some(classify(self.cv_predictions.as_ref()?, self.classes.as_ref()?))
    }

    /// For PLS-DA, the class of each response column (see
    /// [`response_classes`]); `None` for regression.
    pub fn response_classes(&self) -> Option<&[String]> {
        self.classes.as_deref().map(response_classes)
    }
}

/// The class each column of a dummy response stands for: with two classes
/// the single column is the indicator of the second class, otherwise there
/// is one column per class.
pub fn response_classes(classes: &[String]) -> &[String] {
    if classes.len() == 2 {
        &classes[1..]
    } else {
        classes
    }
}

impl LatentModel for Pls {
    fn x_scaler(&self) -> &ColumnScaler {
        &self.x_scaler
    }
    fn all_scores(&self) -> Mat {
        self.scores.clone()
    }
    fn projection_weights(&self) -> Mat {
        self.weights_star.clone()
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
            let ta = k.mul(self.weights.col(a));
            k.deflate(&ta, self.loadings.col(a));
            t.push_col(&ta);
        }
        (t, k)
    }
}

/// `W* = W (P'W)^-1`.
pub(crate) fn w_star(weights: &Mat, loadings: &Mat) -> Mat {
    let ptw = loadings.transpose().matmul(weights);
    solve(&ptw.transpose(), &weights.transpose()).map(|m| m.transpose()).unwrap_or_else(|| weights.clone())
}

/// Coefficients for unscaled data from coefficients `B` for scaled data.
pub(crate) fn original_coefficients(b: &Mat, xs: &ColumnScaler, ys: &ColumnScaler) -> (Vec<f64>, Mat) {
    let mut bo = Mat::zeros(b.nrows(), b.ncols());
    let mut b0 = vec![0.0; b.ncols()];
    for k in 0..b.ncols() {
        let mut c = ys.mean[k];
        for j in 0..b.nrows() {
            let v = b.get(j, k) * ys.scale[k] / xs.scale[j];
            bo.set(j, k, v);
            c -= v * xs.mean[j];
        }
        b0[k] = c;
    }
    (b0, bo)
}

/// Coefficients (scaled data), loadings and VIP of a set of components.
fn component_params(comps: &[Component], r2y: &[f64]) -> (Mat, Mat, Vec<f64>) {
    let p = comps[0].w.len();
    let m = comps[0].c.len();
    let (mut w, mut l, mut c) = (Mat::empty(p), Mat::empty(p), Mat::empty(m));
    for comp in comps {
        w.push_col(&comp.w);
        l.push_col(&comp.p);
        c.push_col(&comp.c);
    }
    (w_star(&w, &l).matmul(&c.transpose()), l, vip_pls(&w, r2y))
}

/// Cross-validated predictions (scaled units) from models with `a`
/// components refitted without each segment on the globally scaled data,
/// and the parameters of those models.
fn cv_predict<K: Kernel>(
    k0: &K,
    ys: &Mat,
    splits: &[(Vec<usize>, Vec<usize>)],
    a: usize,
    opts: &PlsOptions,
) -> (Mat, SegmentModels) {
    type Fold = (Vec<usize>, Mat, (Mat, Mat, Vec<f64>));
    let parts: Vec<Fold> = splits
        .par_iter()
        .map(|(train, test)| {
            let core =
                fit_core(&k0.select_rows(train), &ys.select_rows(train), a, false, None, opts.tol, opts.max_iter);
            let params = component_params(&core.comps, &core.r2y);
            (test.clone(), predict_scaled(k0.select_rows(test), &core.comps, ys.ncols()), params)
        })
        .collect();
    let mut out = Mat::zeros(ys.nrows(), ys.ncols());
    let mut seg = SegmentModels::default();
    for (test, yp, (b, l, v)) in parts {
        seg.coefficients.push(b);
        seg.loadings.push(l);
        seg.vip.push(v);
        for k in 0..ys.ncols() {
            for (r, &i) in test.iter().enumerate() {
                out.set(i, k, yp.get(r, k));
            }
        }
    }
    (out, seg)
}

pub(crate) fn classify(yp: &Mat, classes: &[String]) -> Vec<String> {
    (0..yp.nrows())
        .map(|i| {
            if classes.len() == 2 {
                classes[(yp.get(i, 0) > 0.5) as usize].clone()
            } else {
                let k = (0..yp.ncols()).max_by(|&a, &b| yp.get(i, a).total_cmp(&yp.get(i, b))).unwrap();
                classes[k].clone()
            }
        })
        .collect()
}

pub(crate) fn rmsee(y: &Mat, fit: &Mat, a: usize) -> Result<Vec<f64>> {
    let n = y.nrows();
    if n <= a + 1 {
        return Err(ChemoError::Param("too few observations for RMSEE".into()));
    }
    Ok((0..y.ncols())
        .map(|k| {
            let ss: f64 = y.col(k).iter().zip(fit.col(k)).map(|(a, b)| (a - b) * (a - b)).sum();
            (ss / (n - 1 - a) as f64).sqrt()
        })
        .collect())
}

/// Dummy Y for discriminant analysis: sorted class names, and a single 0/1
/// column (second class = 1) for two classes, else one column per class.
pub fn dummy_y<S: AsRef<str>>(labels: &[S]) -> Result<(Mat, Vec<String>)> {
    let mut classes: Vec<String> = labels.iter().map(|s| s.as_ref().to_string()).collect();
    classes.sort();
    classes.dedup();
    dummy_y_ordered(labels, &classes)
}

/// Dummy Y with the classes in the given order (as the levels of an R
/// factor): with two classes, y is 1 for `classes[1]`. Every label must be
/// one of `classes`, and every class must occur.
pub fn dummy_y_ordered<S: AsRef<str>, C: AsRef<str>>(labels: &[S], classes: &[C]) -> Result<(Mat, Vec<String>)> {
    let classes: Vec<String> = classes.iter().map(|c| c.as_ref().to_string()).collect();
    if classes.len() < 2 {
        return Err(ChemoError::Param("discriminant analysis needs at least two classes".into()));
    }
    for (k, c) in classes.iter().enumerate() {
        if classes[..k].contains(c) {
            return Err(ChemoError::Param(format!("class {c} given twice")));
        }
    }
    let idx: Vec<usize> = labels
        .iter()
        .map(|s| {
            classes
                .iter()
                .position(|c| c == s.as_ref())
                .ok_or_else(|| ChemoError::Param(format!("label {} is not among the classes", s.as_ref())))
        })
        .collect::<Result<_>>()?;
    if let Some(c) = (0..classes.len()).find(|k| !idx.contains(k)) {
        return Err(ChemoError::Param(format!("class {} has no observations", classes[c])));
    }
    let y = if classes.len() == 2 {
        Mat::from_column(&idx.iter().map(|&k| k as f64).collect::<Vec<_>>())
    } else {
        let mut y = Mat::zeros(labels.len(), classes.len());
        for (i, &k) in idx.iter().enumerate() {
            y.set(i, k, 1.0);
        }
        y
    };
    Ok((y, classes))
}

/// PRESS of one new component, cross-validated on the current deflated
/// matrices (SIMCA's scheme): for each segment, fit the component on the
/// other rows and predict the held-out rows of `f`.
fn press_one_component<K: Kernel>(
    e: &K,
    f: &Mat,
    splits: &[(Vec<usize>, Vec<usize>)],
    tol: f64,
    max_iter: usize,
) -> f64 {
    splits
        .par_iter()
        .map(|(train, test)| {
            let comp = pls_component(&e.select_rows(train), &f.select_rows(train), tol, max_iter);
            let t = e.select_rows(test).mul(&comp.w);
            let mut press = 0.0;
            for k in 0..f.ncols() {
                for (ii, &i) in test.iter().enumerate() {
                    let r = f.get(i, k) - t[ii] * comp.c[k];
                    press += r * r;
                }
            }
            press
        })
        .sum()
}

/// VIP for PLS: `sqrt(p * sum_a SSY_a (w_ja / |w_a|)^2 / sum_a SSY_a)`.
pub(crate) fn vip_pls(w: &Mat, ssy: &[f64]) -> Vec<f64> {
    let p = w.nrows();
    let tot: f64 = ssy.iter().sum();
    (0..p)
        .map(|j| {
            let s: f64 = (0..w.ncols())
                .map(|a| {
                    let wa = w.col(a);
                    ssy[a] * wa[j] * wa[j] / dot(wa, wa)
                })
                .sum();
            (p as f64 * s / tot).sqrt()
        })
        .collect()
}

pub(crate) fn cumsum(v: &[f64]) -> Vec<f64> {
    v.iter()
        .scan(0.0, |s, x| {
            *s += x;
            Some(*s)
        })
        .collect()
}

/// `Q2cum_a = 1 - prod_{b <= a} (1 - Q2_b)`.
pub(crate) fn q2_cumulative(q2: &[f64]) -> Vec<f64> {
    q2.iter()
        .scan(1.0, |s, q| {
            *s *= 1.0 - q;
            Some(1.0 - *s)
        })
        .collect()
}
