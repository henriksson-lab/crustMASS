//! OPLS and OPLS-DA (Trygg and Wold 2002) for a single response, with one
//! predictive component and any number of orthogonal components.

use crate::cv::Folds;
use crate::mat::{deflate, dot, normalize, outer_sum_sq, x_w, xt_u_scaled, Mat, MissingScores};
use crate::pls::{self, dummy_y, Pls, PlsOptions};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::{ChemoError, Result};

/// Maximum number of orthogonal components chosen automatically.
pub const OPLS_AUTO_MAX_ORTHO: usize = 9;

#[derive(Clone, Debug)]
pub struct OplsOptions {
    /// Number of orthogonal components; `None` selects it automatically:
    /// a PLS model is autofitted (see [`Pls::fit`]) and OPLS gets one
    /// predictive and `A - 1` orthogonal components, as R ropls does.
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
    /// Variable importance for the predictive component (VIP4,p of
    /// Galindo-Prieto, Eriksson and Trygg 2014).
    pub vip_pred: Vec<f64>,
    /// Variable importance for the orthogonal components (VIP4,o); empty
    /// without orthogonal components.
    pub vip_ortho: Vec<f64>,
    /// Class labels for OPLS-DA.
    pub classes: Option<Vec<String>>,
    pub missing: MissingScores,
}

/// Called with `(k, w, c)` for the model with `k` orthogonal components.
type StageFn<'a> = &'a mut dyn FnMut(usize, &[f64], f64);

struct Core {
    t: Vec<f64>,
    p: Vec<f64>,
    w: Vec<f64>,
    c: f64,
    ortho: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>, // (w_o, t_o, p_o)
    r2x_pred_ss: f64,
    r2x_ortho_ss: Vec<f64>,
}

/// OPLS on scaled `xs` and `y`. When `on_stage` is given, it is called with
/// the predictive weight and y weight of the model with `k` orthogonal
/// components, for `k = 0..=n_ortho`, so callers can evaluate all of them.
fn opls_core(xs: &Mat, y: &[f64], n_ortho: usize, mode: MissingScores, mut on_stage: Option<StageFn>) -> Core {
    let mut e = xs.clone();
    let mut ortho = vec![];
    let mut r2x_ortho_ss = vec![];
    let predictive = |e: &Mat| {
        let mut w = xt_u_scaled(e, y);
        normalize(&mut w);
        let t = x_w(e, &w, mode);
        let c = dot(y, &t) / dot(&t, &t);
        (w, t, c)
    };
    for k in 0..=n_ortho {
        let (w, t, c) = predictive(&e);
        if let Some(cb) = on_stage.as_mut() {
            cb(k, &w, c);
        }
        if k == n_ortho {
            let p = xt_u_scaled(&e, &t);
            let r2x_pred_ss = outer_sum_sq(&e, &t, &p);
            return Core { t, p, w, c, ortho, r2x_pred_ss, r2x_ortho_ss };
        }
        let p = xt_u_scaled(&e, &t);
        let wp = dot(&w, &p);
        let mut wo: Vec<f64> = p.iter().zip(&w).map(|(pj, wj)| pj - wp * wj).collect();
        normalize(&mut wo);
        let to = x_w(&e, &wo, mode);
        let po = xt_u_scaled(&e, &to);
        r2x_ortho_ss.push(outer_sum_sq(&e, &to, &po));
        deflate(&mut e, &to, &po);
        ortho.push((wo, to, po));
    }
    unreachable!()
}

impl Opls {
    /// Fit OPLS of a single response `y` on `x` (unscaled; missing values in
    /// `x` allowed).
    pub fn fit(x: &Mat, y: &[f64], opts: &OplsOptions) -> Result<Opls> {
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
        let n_ortho = match opts.n_ortho {
            Some(k) => k,
            None => {
                if opts.folds.is_none() {
                    return Err(ChemoError::Param("automatic component selection needs cross-validation".into()));
                }
                let pls_opts = PlsOptions {
                    n_components: None,
                    scaling: opts.scaling,
                    y_scaling: opts.y_scaling,
                    folds: opts.folds.clone(),
                    tol: opts.tol,
                    max_iter: opts.max_iter,
                    missing: opts.missing,
                };
                let a = Pls::fit(x, &ym, &pls_opts)?.n_components();
                (a - 1).min(OPLS_AUTO_MAX_ORTHO)
            }
        };
        let max_rank = (n - 1).min(p);
        if n_ortho + 1 > max_rank {
            return Err(ChemoError::Param(format!("1 + n_ortho must be <= {max_rank}")));
        }

        let x_scaler = ColumnScaler::fit(x, opts.scaling);
        let y_scaler = ColumnScaler::fit(&ym, opts.y_scaling);
        let xs = x_scaler.transform(x)?;
        let ys: Vec<f64> = y_scaler.transform(&ym)?.col(0).to_vec();
        let ss_x = xs.sum_sq();
        let ss_y = dot(&ys, &ys);

        let core = opls_core(&xs, &ys, n_ortho, opts.missing, None);
        let resid: f64 = ys.iter().zip(&core.t).map(|(yi, ti)| (yi - ti * core.c).powi(2)).sum();

        let q2_by_ortho = match &opts.folds {
            Some(f) => cv_press(&xs, &ys, n_ortho, f, opts.missing)?.iter().map(|pr| 1.0 - pr / ss_y).collect(),
            None => vec![],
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
            classes: None,
            missing: opts.missing,
        })
    }

    /// OPLS-DA for two classes; `labels` gives the class of each observation.
    /// Classes are sorted and y is 1 for the second class, 0 for the first.
    pub fn fit_da<S: AsRef<str>>(x: &Mat, labels: &[S], opts: &OplsOptions) -> Result<Opls> {
        let (y, classes) = dummy_y(labels)?;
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
    pub fn transform(&self, x: &Mat) -> Result<(Vec<f64>, Mat)> {
        let mut e = self.x_scaler.transform(x)?;
        let mut to = Mat::empty(x.nrows());
        for k in 0..self.n_ortho() {
            let tk = x_w(&e, self.ortho_weights.col(k), self.missing);
            deflate(&mut e, &tk, self.ortho_loadings.col(k));
            to.push_col(&tk);
        }
        Ok((x_w(&e, &self.weights, self.missing), to))
    }

    /// Predicted y in original units.
    pub fn predict(&self, x: &Mat) -> Result<Vec<f64>> {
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

    /// Predicted class (OPLS-DA only): the second class when the predicted y
    /// exceeds 0.5.
    pub fn predict_class(&self, x: &Mat) -> Result<Vec<String>> {
        let classes = self.classes.as_ref().ok_or_else(|| ChemoError::Param("not an OPLS-DA model".into()))?;
        let yp = Mat::from_column(&self.predict(x)?);
        Ok(pls::classify(&yp, classes))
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
/// `0..=n_ortho` orthogonal components. Each segment's model is refitted on
/// the other rows of the already-scaled data.
fn cv_press(xs: &Mat, ys: &[f64], n_ortho: usize, folds: &Folds, mode: MissingScores) -> Result<Vec<f64>> {
    let mut press = vec![0.0; n_ortho + 1];
    for (train, test) in folds.splits(xs.nrows())? {
        let xtr = xs.select_rows(&train);
        let ytr: Vec<f64> = train.iter().map(|&i| ys[i]).collect();
        let mut stages: Vec<(Vec<f64>, f64)> = vec![];
        let core = opls_core(&xtr, &ytr, n_ortho, mode, Some(&mut |_, w: &[f64], c| stages.push((w.to_vec(), c))));
        let mut e = xs.select_rows(&test);
        for (k, (w, c)) in stages.iter().enumerate() {
            if k > 0 {
                let (wo, _, po) = &core.ortho[k - 1];
                let to = x_w(&e, wo, mode);
                deflate(&mut e, &to, po);
            }
            let t = x_w(&e, w, mode);
            press[k] += test.iter().zip(&t).map(|(&i, ti)| (ys[i] - ti * c).powi(2)).sum::<f64>();
        }
    }
    Ok(press)
}
