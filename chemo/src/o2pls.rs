//! O2PLS (Trygg and Wold 2003): two-way orthogonal PLS between two data
//! blocks X and Y. Each block is split into a joint part, a part orthogonal
//! to the other block, and noise:
//!
//! `X = T W' + T_yo P_yo' + E`, `Y = U C' + U_xo P_xo' + F`,
//! with inner relations `U ~ T B_T` and `T ~ U B_U`.
//!
//! Two algorithms ([`O2plsAlgorithm`]):
//!
//! - `Simultaneous` (default; el Bouhaddani et al., BMC Bioinformatics 2018,
//!   and their OmicsPLS package): one SVD of `X'Y` with `n + max(nx, ny)`
//!   components gives `W`, `C`; the `nx` X-orthogonal weights are the
//!   leading left singular vectors of `(X - T W')' T` with `T = X W`, and all
//!   of them are removed at once, `X -= T_o (T_o'T_o)^-1 T_o' X`; the same
//!   for Y. The joint part is then the `n`-component SVD of the filtered
//!   blocks.
//! - `Sequential` (Trygg and Wold 2003): one orthogonal component per
//!   iteration, each from an `n`-component SVD of the current blocks.
//!
//! The leading singular vectors of `X'Y` are found without forming it when
//! both blocks are wide.
//!
//! ```
//! use chemo::stats::Rng;
//! use chemo::{Mat, O2pls, O2plsOptions};
//!
//! // Two blocks on the same 30 samples sharing one latent factor.
//! let mut r = Rng::new(3);
//! let t: Vec<f64> = (0..30).map(|_| r.normal()).collect();
//! let block = |p: usize, r: &mut Rng| {
//!     Mat::from_rows(&(0..30).map(|i| (0..p).map(|j| t[i] * (j as f64 + 1.0) + 0.3 * r.normal()).collect::<Vec<_>>()).collect::<Vec<_>>())
//! };
//! let (x, y) = (block(8, &mut r)?, block(5, &mut r)?);
//! let opts = O2plsOptions { n_joint: 1, n_x_ortho: 1, n_y_ortho: 0, ..Default::default() };
//! let m = O2pls::fit(&x, &y, &opts)?;
//! let y_hat = m.predict_y(&x)?; // 30 x 5
//! # assert!(m.r2y > 0.8 && y_hat.ncols() == 5);
//! # Ok::<(), chemo::ChemoError>(())
//! ```

use rayon::prelude::*;

use crate::cv::Folds;
use crate::kernel::{Data, Kernel};
use crate::linalg::{orthonormalize, svd};
use crate::mat::{dot, solve, Mat, MissingScores};
use crate::preprocess::{ColumnScaler, Scaling};
use crate::stats::Rng;
use crate::{ChemoError, Result};

/// O2PLS algorithm (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum O2plsAlgorithm {
    #[default]
    Simultaneous,
    Sequential,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct O2plsOptions {
    pub algorithm: O2plsAlgorithm,
    /// Number of joint components.
    pub n_joint: usize,
    /// Number of X components orthogonal to Y.
    pub n_x_ortho: usize,
    /// Number of Y components orthogonal to X.
    pub n_y_ortho: usize,
    pub x_scaling: Scaling,
    pub y_scaling: Scaling,
    /// Cross-validation segments for Q2X and Q2Y; `None` skips it.
    pub folds: Option<Folds>,
}

impl Default for O2plsOptions {
    fn default() -> Self {
        O2plsOptions {
            algorithm: O2plsAlgorithm::Simultaneous,
            n_joint: 1,
            n_x_ortho: 0,
            n_y_ortho: 0,
            x_scaling: Scaling::Center,
            y_scaling: Scaling::Center,
            folds: Some(Folds::default()),
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct O2pls {
    pub algorithm: O2plsAlgorithm,
    pub x_scaler: ColumnScaler,
    pub y_scaler: ColumnScaler,
    /// Joint X weights `W` (`p x n`), orthonormal.
    pub x_weights: Mat,
    /// Joint Y weights `C` (`q x n`), orthonormal.
    pub y_weights: Mat,
    /// Joint X scores `T = X_f W` (filtered X).
    pub x_scores: Mat,
    /// Joint Y scores `U = Y_f C`.
    pub y_scores: Mat,
    /// X-orthogonal weights, scores and loadings.
    pub x_ortho_weights: Mat,
    pub x_ortho_scores: Mat,
    pub x_ortho_loadings: Mat,
    /// Y-orthogonal weights, scores and loadings.
    pub y_ortho_weights: Mat,
    pub y_ortho_scores: Mat,
    pub y_ortho_loadings: Mat,
    /// Inner relation `U ~ T B_T` (`n x n`).
    pub b_t: Mat,
    /// Inner relation `T ~ U B_U`.
    pub b_u: Mat,
    /// Fractions of the scaled sums of squares: total explained, joint,
    /// orthogonal, and predictable from the other block.
    pub r2x: f64,
    pub r2y: f64,
    pub r2x_joint: f64,
    pub r2y_joint: f64,
    pub r2x_ortho: f64,
    pub r2y_ortho: f64,
    pub r2x_hat: f64,
    pub r2y_hat: f64,
    /// Cross-validated fraction of X predicted from Y and of Y from X.
    pub q2x: Option<f64>,
    pub q2y: Option<f64>,
}

/// Leading `k` singular vectors of `M = X'Y` for kernels of X and Y:
/// `(U (p x k), s, V (q x k))`.
fn top_svd<KX: Kernel, KY: Kernel>(kx: &KX, ky: &KY, k: usize) -> (Mat, Vec<f64>, Mat) {
    let (p, q) = (kx.ncols(), ky.ncols());
    let mv = |v: &[f64]| kx.tmul(&ky.mul(v));
    let mtu = |u: &[f64]| ky.tmul(&kx.mul(u));
    let small = p.min(q);
    if small <= 300 {
        // Form M from its narrow side.
        let m = if q <= p {
            let cols: Vec<Vec<f64>> = (0..q)
                .into_par_iter()
                .map(|j| {
                    let mut e = vec![0.0; q];
                    e[j] = 1.0;
                    mv(&e)
                })
                .collect();
            let mut m = Mat::empty(p);
            cols.iter().for_each(|c| m.push_col(c));
            m
        } else {
            let cols: Vec<Vec<f64>> = (0..p)
                .into_par_iter()
                .map(|j| {
                    let mut e = vec![0.0; p];
                    e[j] = 1.0;
                    mtu(&e)
                })
                .collect();
            let mut mt = Mat::empty(q);
            cols.iter().for_each(|c| mt.push_col(c));
            mt.transpose()
        };
        let (u, s, v) = svd(&m);
        return (first_cols(&u, k), s[..k].to_vec(), first_cols(&v, k));
    }
    // Block subspace iteration with Rayleigh-Ritz.
    let b = (k + 8).min(small);
    let mut rng = Rng::new(0x5eed);
    let mut v = Mat::zeros(q, b);
    for j in 0..b {
        v.col_mut(j).iter_mut().for_each(|x| *x = rng.normal());
    }
    orthonormalize(&mut v);
    let mut last = vec![0.0; k];
    let mut out = (Mat::zeros(p, k), vec![0.0; k], Mat::zeros(q, k));
    for _ in 0..3000 {
        let mut u = Mat::empty(p);
        for c in (0..b).into_par_iter().map(|j| mv(v.col(j))).collect::<Vec<_>>() {
            u.push_col(&c);
        }
        orthonormalize(&mut u);
        let mut nv = Mat::empty(q);
        for c in (0..b).into_par_iter().map(|j| mtu(u.col(j))).collect::<Vec<_>>() {
            nv.push_col(&c);
        }
        // nv = M'U = V_new S'; Rayleigh-Ritz on the small matrix U'M V.
        let mut vq = nv.clone();
        orthonormalize(&mut vq);
        let small_m = nv.transpose().matmul(&vq); // (M'U)' V = U'MV (b x b)
        let (ub, s, vb) = svd(&small_m);
        let uu = u.matmul(&ub);
        let vv = vq.matmul(&vb);
        v = vq;
        let conv = (0..k).all(|i| (s[i] - last[i]).abs() <= 1e-13 * s[0].max(1e-300));
        last = s[..k].to_vec();
        out = (first_cols(&uu, k), last.clone(), first_cols(&vv, k));
        if conv {
            break;
        }
    }
    out
}

fn first_cols(m: &Mat, k: usize) -> Mat {
    let mut o = Mat::empty(m.nrows());
    for j in 0..k {
        o.push_col(m.col(j));
    }
    o
}

fn scores_of<K: Kernel>(k: &K, w: &Mat) -> Mat {
    let mut t = Mat::empty(k.nrows());
    for a in 0..w.ncols() {
        t.push_col(&k.mul(w.col(a)));
    }
    t
}

/// Orthogonal components of one block: weights, scores, loadings.
#[derive(Clone)]
struct Ortho {
    w: Mat,
    t: Mat,
    p: Mat,
}

impl Ortho {
    fn empty(n: usize, p: usize) -> Self {
        Ortho { w: Mat::empty(p), t: Mat::empty(n), p: Mat::empty(p) }
    }
    fn push(&mut self, o: Ortho) {
        for k in 0..o.w.ncols() {
            self.w.push_col(o.w.col(k));
            self.t.push_col(o.t.col(k));
            self.p.push_col(o.p.col(k));
        }
    }
    /// Sum of squares of `T P'`.
    fn ss(&self) -> f64 {
        let tt = self.t.transpose().matmul(&self.t);
        let pp = self.p.transpose().matmul(&self.p);
        (0..tt.nrows()).map(|i| (0..tt.ncols()).map(|j| tt.get(i, j) * pp.get(j, i)).sum::<f64>()).sum()
    }
}

/// Remove `k` components of `kx` orthogonal to the joint space `w`, `t`,
/// all at once: `W_o` = leading left singular vectors of `(X - T W')' T`,
/// `T_o = X W_o`, `P_o = X'T_o (T_o'T_o)^-1`, `X -= T_o P_o'`.
fn remove_ortho<K: Kernel>(kx: &mut K, w: &Mat, t: &Mat, k: usize) -> Ortho {
    let nc = w.ncols();
    let mut m = Mat::empty(kx.ncols());
    for a in 0..nc {
        let mut c = kx.tmul(t.col(a));
        for b in 0..nc {
            let tt = dot(t.col(b), t.col(a));
            c.iter_mut().zip(w.col(b)).for_each(|(x, wb)| *x -= wb * tt);
        }
        m.push_col(&c);
    }
    let (u, _, _) = svd(&m);
    let wo = first_cols(&u, k);
    let to = scores_of(kx, &wo);
    let xt = {
        let mut xt = Mat::empty(kx.ncols());
        for a in 0..k {
            xt.push_col(&kx.tmul(to.col(a)));
        }
        xt
    };
    // P = X'T (T'T)^-1, computed as ((T'T) \ (X'T)')'.
    let tt = to.transpose().matmul(&to);
    let po = solve(&tt, &xt.transpose()).map(|m| m.transpose()).unwrap_or_else(|| Mat::zeros(kx.ncols(), k));
    for a in 0..k {
        kx.deflate(to.col(a), po.col(a));
    }
    Ortho { w: wo, t: to, p: po }
}

struct Core<KX, KY> {
    w: Mat,
    c: Mat,
    t: Mat,
    u: Mat,
    xo: Ortho,
    yo: Ortho,
    kx: KX,
    ky: KY,
}

fn core<KX: Kernel, KY: Kernel>(mut kx: KX, mut ky: KY, o: &O2plsOptions) -> Core<KX, KY> {
    let n = o.n_joint;
    let mut xo = Ortho::empty(kx.nrows(), kx.ncols());
    let mut yo = Ortho::empty(ky.nrows(), ky.ncols());
    match o.algorithm {
        O2plsAlgorithm::Simultaneous => {
            if o.n_x_ortho + o.n_y_ortho > 0 {
                let n2 = n + o.n_x_ortho.max(o.n_y_ortho);
                let (w, _, c) = top_svd(&kx, &ky, n2);
                if o.n_x_ortho > 0 {
                    let t = scores_of(&kx, &w);
                    xo = remove_ortho(&mut kx, &w, &t, o.n_x_ortho);
                }
                if o.n_y_ortho > 0 {
                    let u = scores_of(&ky, &c);
                    yo = remove_ortho(&mut ky, &c, &u, o.n_y_ortho);
                }
            }
        }
        O2plsAlgorithm::Sequential => {
            for i in 0..o.n_x_ortho.max(o.n_y_ortho) {
                let (w, _, c) = top_svd(&kx, &ky, n);
                if i < o.n_x_ortho {
                    let t = scores_of(&kx, &w);
                    xo.push(remove_ortho(&mut kx, &w, &t, 1));
                }
                if i < o.n_y_ortho {
                    let u = scores_of(&ky, &c);
                    yo.push(remove_ortho(&mut ky, &c, &u, 1));
                }
            }
        }
    }
    let (w, _, c) = top_svd(&kx, &ky, n);
    let t = scores_of(&kx, &w);
    let u = scores_of(&ky, &c);
    Core { w, c, t, u, xo, yo, kx, ky }
}

/// `(A'A)^-1 A'B`.
fn ls(a: &Mat, b: &Mat) -> Mat {
    let ata = a.transpose().matmul(a);
    let atb = a.transpose().matmul(b);
    solve(&ata, &atb).unwrap_or_else(|| Mat::zeros(a.ncols(), b.ncols()))
}

/// Predict the other block's scaled values from a kernel of this block:
/// remove this block's orthogonal components, project on `w`, map through
/// `b` and the other block's weights.
fn predict_from<K: Kernel>(mut k: K, ortho: &Ortho, alg: O2plsAlgorithm, w: &Mat, b: &Mat, c: &Mat) -> Mat {
    match alg {
        O2plsAlgorithm::Simultaneous => {
            let to = scores_of(&k, &ortho.w);
            for a in 0..to.ncols() {
                k.deflate(to.col(a), ortho.p.col(a));
            }
        }
        O2plsAlgorithm::Sequential => {
            for a in 0..ortho.w.ncols() {
                let to = k.mul(ortho.w.col(a));
                k.deflate(&to, ortho.p.col(a));
            }
        }
    }
    let t = scores_of(&k, w);
    t.matmul(b).matmul(&c.transpose())
}

fn sum_sq_diff(a: &Mat, b: &Mat) -> f64 {
    a.as_slice().iter().zip(b.as_slice()).filter(|(x, _)| !x.is_nan()).map(|(x, y)| (x - y).powi(2)).sum()
}

impl O2pls {
    pub fn fit<DX: Data, DY: Data>(x: &DX, y: &DY, opts: &O2plsOptions) -> Result<O2pls> {
        let n = x.nrows();
        if y.nrows() != n {
            return Err(ChemoError::Shape(format!("X has {n} rows but Y has {}", y.nrows())));
        }
        let (p, q) = (x.ncols(), y.ncols());
        let a = opts.n_joint;
        if a == 0 || a + opts.n_x_ortho > p.min(n - 1) || a + opts.n_y_ortho > q.min(n - 1) {
            return Err(ChemoError::Param(format!(
                "need 1 <= n_joint, n_joint + n_x_ortho <= {}, n_joint + n_y_ortho <= {}",
                p.min(n - 1),
                q.min(n - 1)
            )));
        }
        let x_scaler = ColumnScaler::fit_data(x, opts.x_scaling);
        let y_scaler = ColumnScaler::fit_data(y, opts.y_scaling);
        let kx = x.kernel(&x_scaler, MissingScores::Zero)?;
        let ky = y.kernel(&y_scaler, MissingScores::Zero)?;
        let (ssx, ssy) = (kx.sum_sq(), ky.sum_sq());
        let c0 = core(kx.clone(), ky.clone(), opts);

        let b_t = ls(&c0.t, &c0.u);
        let b_u = ls(&c0.u, &c0.t);
        let tss = |m: &Mat| m.sum_sq();
        let (mut ekx, mut eky) = (c0.kx.clone(), c0.ky.clone());
        for a in 0..opts.n_joint {
            ekx.deflate(c0.t.col(a), c0.w.col(a));
            eky.deflate(c0.u.col(a), c0.c.col(a));
        }

        let (q2x, q2y) = match &opts.folds {
            Some(f) => {
                let parts: Vec<(f64, f64)> = f
                    .splits(n)?
                    .par_iter()
                    .map(|(train, test)| {
                        let cf = core(kx.select_rows(train), ky.select_rows(train), opts);
                        let bt = ls(&cf.t, &cf.u);
                        let bu = ls(&cf.u, &cf.t);
                        let yhat = predict_from(kx.select_rows(test), &cf.xo, opts.algorithm, &cf.w, &bt, &cf.c);
                        let xhat = predict_from(ky.select_rows(test), &cf.yo, opts.algorithm, &cf.c, &bu, &cf.w);
                        (sum_sq_diff(&kx.dense_rows(test), &xhat), sum_sq_diff(&ky.dense_rows(test), &yhat))
                    })
                    .collect();
                let (px, py) = parts.iter().fold((0.0, 0.0), |s, v| (s.0 + v.0, s.1 + v.1));
                (Some(1.0 - px / ssx), Some(1.0 - py / ssy))
            }
            None => (None, None),
        };

        Ok(O2pls {
            r2x: 1.0 - ekx.sum_sq() / ssx,
            r2y: 1.0 - eky.sum_sq() / ssy,
            r2x_joint: tss(&c0.t) / ssx,
            r2y_joint: tss(&c0.u) / ssy,
            r2x_ortho: c0.xo.ss() / ssx,
            r2y_ortho: c0.yo.ss() / ssy,
            r2x_hat: tss(&c0.u.matmul(&b_u)) / ssx,
            r2y_hat: tss(&c0.t.matmul(&b_t)) / ssy,
            q2x,
            q2y,
            algorithm: opts.algorithm,
            x_ortho_weights: c0.xo.w,
            x_ortho_scores: c0.xo.t,
            x_ortho_loadings: c0.xo.p,
            y_ortho_weights: c0.yo.w,
            y_ortho_scores: c0.yo.t,
            y_ortho_loadings: c0.yo.p,
            x_weights: c0.w,
            y_weights: c0.c,
            x_scores: c0.t,
            y_scores: c0.u,
            b_t,
            b_u,
            x_scaler,
            y_scaler,
        })
    }

    fn ortho(w: &Mat, t: &Mat, p: &Mat) -> Ortho {
        Ortho { w: w.clone(), t: t.clone(), p: p.clone() }
    }

    /// Predict Y (original units) from new X.
    pub fn predict_y<D: Data>(&self, x: &D) -> Result<Mat> {
        let k = x.kernel(&self.x_scaler, MissingScores::Zero)?;
        let o = Self::ortho(&self.x_ortho_weights, &self.x_ortho_scores, &self.x_ortho_loadings);
        let ys = predict_from(k, &o, self.algorithm, &self.x_weights, &self.b_t, &self.y_weights);
        self.y_scaler.inverse_transform(&ys)
    }

    /// Predict X (original units) from new Y.
    pub fn predict_x<D: Data>(&self, y: &D) -> Result<Mat> {
        let k = y.kernel(&self.y_scaler, MissingScores::Zero)?;
        let o = Self::ortho(&self.y_ortho_weights, &self.y_ortho_scores, &self.y_ortho_loadings);
        let xs = predict_from(k, &o, self.algorithm, &self.y_weights, &self.b_u, &self.x_weights);
        self.x_scaler.inverse_transform(&xs)
    }
}
