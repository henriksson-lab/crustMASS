//! PLS regression and PLS-DA by NIPALS, with cross-validation.

use crate::cv::Folds;
use crate::mat::{deflate, dot, normalize, outer_sum_sq, solve, x_w, xt_u_scaled, Mat, MissingScores};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::{ChemoError, Result};

/// Maximum number of components tried by automatic selection.
pub const PLS_AUTO_MAX: usize = 10;

#[derive(Clone, Debug)]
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
    /// Variable importance in projection, one per X variable.
    pub vip: Vec<f64>,
    pub iterations: Vec<usize>,
    /// Class labels when the model is a PLS-DA (see [`Pls::fit_da`]).
    pub classes: Option<Vec<String>>,
    pub missing: MissingScores,
}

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
pub(crate) fn pls_component(e: &Mat, f: &Mat, tol: f64, max_iter: usize, mode: MissingScores) -> Component {
    let m = f.ncols();
    let j0 = (0..m).max_by(|&a, &b| dot(f.col(a), f.col(a)).total_cmp(&dot(f.col(b), f.col(b)))).unwrap_or(0);
    let mut u = f.col(j0).to_vec();
    let mut t = vec![0.0; e.nrows()];
    let mut w = vec![];
    let mut c = vec![];
    let mut iter = 0;
    while iter < max_iter {
        iter += 1;
        w = xt_u_scaled(e, &u);
        normalize(&mut w);
        let t_new = x_w(e, &w, mode);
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
    let p = xt_u_scaled(e, &t);
    Component { t, u, w, p, c, iter }
}

impl Pls {
    /// Fit a PLS regression of `y` (`n x m`, complete) on `x` (`n x p`,
    /// missing values allowed).
    ///
    /// With `n_components = None`, components are added (at most
    /// [`PLS_AUTO_MAX`]) while the new component has R2Y >= 0.01 and
    /// Q2 >= 0.05 (Q2 >= 0 with more than 100 observations): the N4 and R1
    /// rules of SIMCA and ropls.
    pub fn fit(x: &Mat, y: &Mat, opts: &PlsOptions) -> Result<Pls> {
        let (n, p) = (x.nrows(), x.ncols());
        if y.nrows() != n {
            return Err(ChemoError::Shape(format!("X has {n} rows but Y has {}", y.nrows())));
        }
        if y.ncols() == 0 || y.has_missing() {
            return Err(ChemoError::Param("Y must have at least one column and no missing values".into()));
        }
        if n < 2 || p < 1 {
            return Err(ChemoError::Shape(format!("PLS needs at least 2 rows and 1 column, got {n} x {p}")));
        }
        let x_scaler = ColumnScaler::fit(x, opts.scaling);
        let y_scaler = ColumnScaler::fit(y, opts.y_scaling);
        let xs = x_scaler.transform(x)?;
        let ys = y_scaler.transform(y)?;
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
        let q2_limit = if n > 100 { 0.0 } else { 0.05 };

        let ss_x = xs.sum_sq();
        let ss_y = ys.sum_sq();
        let mut e = xs.clone();
        let mut f = ys.clone();
        let mut comps: Vec<Component> = vec![];
        let (mut r2x, mut r2y, mut q2) = (vec![], vec![], vec![]);
        for _ in 0..target {
            let press = splits.as_ref().map(|s| press_one_component(&e, &f, s, opts.tol, opts.max_iter, opts.missing));
            let comp = pls_component(&e, &f, opts.tol, opts.max_iter, opts.missing);
            let ss_f = f.sum_sq();
            let r2y_a = outer_sum_sq(&f, &comp.t, &comp.c) / ss_y;
            let q2_a = press.map(|pr| 1.0 - pr / ss_f);
            if auto && (r2y_a < 0.01 || q2_a.unwrap() < q2_limit) {
                break;
            }
            r2x.push(outer_sum_sq(&e, &comp.t, &comp.p) / ss_x);
            r2y.push(r2y_a);
            if let Some(q) = q2_a {
                q2.push(q);
            }
            deflate(&mut e, &comp.t, &comp.p);
            for k in 0..f.ncols() {
                let ck = comp.c[k];
                for (fi, &ti) in f.col_mut(k).iter_mut().zip(&comp.t) {
                    *fi -= ti * ck;
                }
            }
            comps.push(comp);
        }
        if comps.is_empty() {
            return Err(ChemoError::NoSignificantComponent);
        }
        let mut m = Self::assemble(x_scaler, y_scaler, comps, r2x, r2y, q2);
        m.missing = opts.missing;
        Ok(m)
    }

    /// PLS-DA: `labels` are class names, one per observation. Classes are
    /// sorted; with two classes Y is a single 0/1 column (1 for the second
    /// class), otherwise one indicator column per class.
    pub fn fit_da<S: AsRef<str>>(x: &Mat, labels: &[S], opts: &PlsOptions) -> Result<Pls> {
        let (y, classes) = dummy_y(labels)?;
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
    ) -> Pls {
        let n = comps[0].t.len();
        let p = comps[0].w.len();
        let m = comps[0].c.len();
        let a = comps.len();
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
        // W* = W (P'W)^-1, computed as ((P'W)' \ W')'.
        let ptw = loadings.transpose().matmul(&weights);
        let weights_star =
            solve(&ptw.transpose(), &weights.transpose()).map(|m| m.transpose()).unwrap_or_else(|| weights.clone());
        let coefficients = weights_star.matmul(&y_weights.transpose());
        let vip = vip_pls(&weights, &r2y);
        let r2x_cum = cumsum(&r2x);
        let r2y_cum = cumsum(&r2y);
        let q2_cum = q2_cumulative(&q2);
        debug_assert_eq!(r2x.len(), a);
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
            r2x,
            r2x_cum,
            r2y,
            r2y_cum,
            q2,
            q2_cum,
            vip,
            iterations,
            classes: None,
            missing: MissingScores::default(),
        }
    }

    pub fn n_components(&self) -> usize {
        self.r2x.len()
    }

    /// X scores of new (unscaled) observations; missing values are allowed.
    pub fn transform(&self, x: &Mat) -> Result<Mat> {
        let mut e = self.x_scaler.transform(x)?;
        let mut t = Mat::empty(x.nrows());
        for a in 0..self.n_components() {
            let ta = x_w(&e, self.weights.col(a), self.missing);
            deflate(&mut e, &ta, self.loadings.col(a));
            t.push_col(&ta);
        }
        Ok(t)
    }

    /// Predicted Y in original units, using all components.
    pub fn predict(&self, x: &Mat) -> Result<Mat> {
        self.predict_with(x, self.n_components())
    }

    /// Predicted Y in original units, using the first `a` components.
    pub fn predict_with(&self, x: &Mat, a: usize) -> Result<Mat> {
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
    pub fn fitted(&self) -> Result<Mat> {
        let mut ys = self.scores.matmul(&self.y_weights.transpose());
        ys = self.y_scaler.inverse_transform(&ys)?;
        Ok(ys)
    }

    /// Root mean square error of estimation per Y column:
    /// `sqrt(SS(y - y_fit) / (n - 1 - A))`.
    pub fn rmsee(&self, y: &Mat) -> Result<Vec<f64>> {
        rmsee(y, &self.fitted()?, self.n_components())
    }

    /// Predicted class for each observation (PLS-DA only): the class with the
    /// largest predicted indicator, or for two classes the second class when
    /// the prediction exceeds 0.5.
    pub fn predict_class(&self, x: &Mat) -> Result<Vec<String>> {
        let classes = self.classes.as_ref().ok_or_else(|| ChemoError::Param("not a PLS-DA model".into()))?;
        let yp = self.predict(x)?;
        Ok(classify(&yp, classes))
    }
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
pub(crate) fn dummy_y<S: AsRef<str>>(labels: &[S]) -> Result<(Mat, Vec<String>)> {
    let mut classes: Vec<String> = labels.iter().map(|s| s.as_ref().to_string()).collect();
    classes.sort();
    classes.dedup();
    if classes.len() < 2 {
        return Err(ChemoError::Param("discriminant analysis needs at least two classes".into()));
    }
    let idx: Vec<usize> = labels.iter().map(|s| classes.binary_search(&s.as_ref().to_string()).unwrap()).collect();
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
fn press_one_component(
    e: &Mat,
    f: &Mat,
    splits: &[(Vec<usize>, Vec<usize>)],
    tol: f64,
    max_iter: usize,
    mode: MissingScores,
) -> f64 {
    let mut press = 0.0;
    for (train, test) in splits {
        let comp = pls_component(&e.select_rows(train), &f.select_rows(train), tol, max_iter, mode);
        let et = e.select_rows(test);
        let t = x_w(&et, &comp.w, mode);
        for k in 0..f.ncols() {
            for (ii, &i) in test.iter().enumerate() {
                let r = f.get(i, k) - t[ii] * comp.c[k];
                press += r * r;
            }
        }
    }
    press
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
                    let nn = dot(wa, wa);
                    ssy[a] * wa[j] * wa[j] / nn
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
