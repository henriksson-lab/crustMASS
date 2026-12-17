//! Consensus OPLS(-DA) for multiblock data fusion (Boccard and Rutledge
//! 2013).
//!
//! Each block `X_k` (column-scaled) contributes its linear kernel
//! `K_k = X_k X_k'`, normalised to unit Frobenius norm, and the consensus
//! kernel is their weighted sum `W = sum_k w_k K_k / |K_k|_F`. The model is
//! kernel OPLS on `W`. With a linear kernel that is OPLS on the
//! concatenated blocks, block `k` multiplied by `sqrt(w_k / |K_k|_F)`
//! (`X X' = W`), which is how it is fitted here: the usual OPLS machinery
//! (cross-validation, diagnostics, prediction) applies unchanged, and the
//! cost is that of OPLS rather than of `n x n` kernels.
//!
//! The block weights `w_k` default to the RV coefficient of each block with
//! Y, `RV(K_k, Y_c Y_c') = |X_k'Y_c|_F^2 / (|K_k|_F |Y_c Y_c'|_F)`, so that
//! blocks related to the response weigh more. Block contributions
//! ("saliences") per component are `lambda_ka = t_a' K_k t_a / (|K_k|_F
//! t_a't_a)`, and the normalised contributions divide each by their sum
//! over blocks.
//!
//! The R ConsensusOPLS package uses a polynomial kernel of order one,
//! `X X' + 1`, which kernel centring reduces to `X X'` but which changes the
//! Frobenius norm; [`ConsensusOptions::kernel_offset`] = 1 reproduces it.
//! Its block weights are not documented and are not the RV coefficient
//! above; with its weights given as [`ConsensusWeight::Custom`], models
//! agree (`tests/consensus.rs`).
//!
//! Each block is scaled with `opls.scaling` over all observations before
//! the fit, and the scaling stays fixed during cross-validation (as in
//! SIMCA and the R package, which expects scaled blocks).
//!
//! ```
//! use chemo::consensus::{ConsensusOpls, ConsensusOptions};
//! use chemo::stats::Rng;
//! use chemo::Mat;
//!
//! let mut r = Rng::new(5);
//! let labels: Vec<&str> = (0..20).map(|i| if i < 10 { "ctrl" } else { "case" }).collect();
//! let mut block = |p: usize, effect: f64| {
//!     let mut b = Mat::zeros(20, p);
//!     (0..20).for_each(|i| (0..p).for_each(|j| b.set(i, j, if i >= 10 && j < 3 { effect } else { 0.0 } + r.normal())));
//!     b
//! };
//! let blocks = vec![block(40, 2.0), block(8, 0.5)];
//! let m = ConsensusOpls::fit_da(&blocks, &labels, &ConsensusOptions::default())?;
//! // Normalised block contributions (blocks x components, predictive first).
//! let c = &m.contribution;
//! assert!(c.get(0, 0) > c.get(1, 0));
//! let classes = m.predict_class(&blocks)?;
//! # assert_eq!(classes.len(), 20);
//! # Ok::<(), chemo::ChemoError>(())
//! ```

use rayon::prelude::*;

use crate::mat::{dot, Mat};
use crate::multiblock::concat_raw;
use crate::opls::{Opls, OplsOptions};
use crate::pls::{dummy_y, dummy_y_ordered};
use crate::preprocess::ColumnScaler;
use crate::validation::{check_groups, permutations, similarity, summarise, PermutationTest};
use crate::{ChemoError, Result};

/// Weights of the normalised block kernels in the consensus kernel.
#[derive(Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConsensusWeight {
    /// The RV coefficient of each block with the (scaled) response.
    #[default]
    Rv,
    /// All blocks weigh the same.
    Equal,
    /// Given weights, one per block, all positive.
    Custom(Vec<f64>),
}

/// Options for [`ConsensusOpls`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConsensusOptions {
    /// OPLS options; `scaling` is applied to each block's columns.
    pub opls: OplsOptions,
    pub weight: ConsensusWeight,
    /// Constant `c` of the block kernel `X_k X_k' + c` whose Frobenius norm
    /// normalises the block (0: the linear kernel; 1: as R ConsensusOPLS).
    pub kernel_offset: f64,
}

impl Default for ConsensusOptions {
    fn default() -> Self {
        ConsensusOptions { opls: OplsOptions::default(), weight: ConsensusWeight::Rv, kernel_offset: 0.0 }
    }
}

/// A fitted consensus OPLS model.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConsensusOpls {
    /// OPLS of the concatenated, block-weighted data (scores, loadings,
    /// R2/Q2, cross-validation, diagnostics, prediction).
    pub model: Opls,
    /// Column range of each block in the concatenated data.
    pub ranges: Vec<(usize, usize)>,
    /// RV coefficient of each block with the scaled response.
    pub rv: Vec<f64>,
    /// Weight `w_k` of each normalised kernel in the consensus kernel.
    pub weights: Vec<f64>,
    /// Frobenius norm of each block kernel `X_k X_k' + c`.
    pub kernel_norms: Vec<f64>,
    /// Block contributions `lambda` (blocks x components: predictive, then
    /// orthogonal).
    pub lambda: Mat,
    /// `lambda` divided by its sum over blocks, per component.
    pub contribution: Mat,
    /// Block loadings `X_k't_a / t_a't_a` in the block's scaled units, one
    /// `p_k x components` matrix per block.
    pub block_loadings: Vec<Mat>,
    /// The options the model was fitted with.
    pub options: ConsensusOptions,
}

impl ConsensusOpls {
    /// Consensus OPLS-DA: `labels` gives the class of each observation
    /// (coded as [`Opls::fit_da`]).
    pub fn fit_da<S: AsRef<str>>(blocks: &[Mat], labels: &[S], opts: &ConsensusOptions) -> Result<ConsensusOpls> {
        let (y, classes) = dummy_y(labels)?;
        let mut m = Self::fit(blocks, &y, opts)?;
        m.model.classes = Some(classes);
        Ok(m)
    }

    /// Consensus OPLS-DA with the classes in the given order (see
    /// [`crate::pls::dummy_y_ordered`]).
    pub fn fit_da_ordered<S: AsRef<str>, C: AsRef<str>>(
        blocks: &[Mat],
        labels: &[S],
        classes: &[C],
        opts: &ConsensusOptions,
    ) -> Result<ConsensusOpls> {
        let (y, classes) = dummy_y_ordered(labels, classes)?;
        let mut m = Self::fit(blocks, &y, opts)?;
        m.model.classes = Some(classes);
        Ok(m)
    }

    /// Consensus OPLS of the responses `y` on the blocks (unscaled, same
    /// observations in the same order, no missing values).
    pub fn fit(blocks: &[Mat], y: &Mat, opts: &ConsensusOptions) -> Result<ConsensusOpls> {
        if blocks.is_empty() {
            return Err(ChemoError::Param("no blocks".into()));
        }
        let n = blocks[0].nrows();
        if blocks.iter().any(|b| b.nrows() != n) {
            return Err(ChemoError::Shape("all blocks must have the same number of rows".into()));
        }
        if y.nrows() != n {
            return Err(ChemoError::Shape(format!("blocks have {n} rows but Y has {}", y.nrows())));
        }
        if blocks.iter().any(|b| b.as_slice().iter().any(|v| !v.is_finite())) {
            return Err(ChemoError::Param("consensus OPLS needs finite values in every block".into()));
        }
        if opts.kernel_offset.is_nan() || opts.kernel_offset < 0.0 {
            return Err(ChemoError::Param("kernel_offset must be >= 0".into()));
        }
        // The response as the model scales it, centred.
        let mut ys = ColumnScaler::fit(y, opts.opls.y_scaling).transform(y)?;
        for j in 0..ys.ncols() {
            let m = ys.col(j).iter().sum::<f64>() / n as f64;
            ys.col_mut(j).iter_mut().for_each(|v| *v -= m);
        }
        let yy = gram_frobenius(&ys);
        let scalers: Vec<ColumnScaler> = blocks.iter().map(|b| ColumnScaler::fit(b, opts.opls.scaling)).collect();
        let scaled: Vec<Mat> = blocks.iter().zip(&scalers).map(|(b, s)| s.transform(b)).collect::<Result<_>>()?;
        let mut rv = vec![];
        let mut norms = vec![];
        for xs in &scaled {
            let k2 = gram_frobenius(xs).powi(2);
            let colsum: Vec<f64> = (0..xs.ncols()).map(|j| xs.col(j).iter().sum()).collect();
            let c = opts.kernel_offset;
            let nf = n as f64;
            norms.push((k2 + 2.0 * c * dot(&colsum, &colsum) + c * c * nf * nf).max(0.0).sqrt());
            let xty = xs.transpose().matmul(&ys);
            let denom = k2.sqrt() * yy;
            rv.push(if denom > 0.0 { xty.sum_sq() / denom } else { 0.0 });
        }
        let weights = match &opts.weight {
            ConsensusWeight::Rv => rv.clone(),
            ConsensusWeight::Equal => vec![1.0; blocks.len()],
            ConsensusWeight::Custom(w) => {
                if w.len() != blocks.len() {
                    return Err(ChemoError::Shape(format!("{} weights for {} blocks", w.len(), blocks.len())));
                }
                w.clone()
            }
        };
        if weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
            return Err(ChemoError::Param(format!("block weights must be positive, got {weights:?}")));
        }
        if norms.iter().any(|v| v.is_nan() || *v <= 0.0) {
            return Err(ChemoError::Param("a block has no variance".into()));
        }
        // Concatenate with scale_kj = scale_j * sqrt(|K_k| / w_k).
        let mut x = Mat::empty(n);
        let (mut mean, mut sd, mut scale, mut ranges) = (vec![], vec![], vec![], vec![]);
        for (k, (b, s)) in blocks.iter().zip(&scalers).enumerate() {
            let f = (norms[k] / weights[k]).sqrt();
            let start = x.ncols();
            for j in 0..b.ncols() {
                x.push_col(b.col(j));
            }
            ranges.push((start, x.ncols()));
            mean.extend_from_slice(&s.mean);
            sd.extend_from_slice(&s.sd);
            scale.extend(s.scale.iter().map(|v| v * f));
        }
        let scaler = ColumnScaler { scaling: opts.opls.scaling, mean, sd, scale };
        let model = Opls::fit_multi_with_scaler(&x, y, scaler, &opts.opls)?;

        let comps: Vec<&[f64]> = (0..model.n_pred())
            .map(|a| model.scores.col(a))
            .chain((0..model.n_ortho()).map(|a| model.ortho_scores.col(a)))
            .collect();
        let nb = blocks.len();
        let mut lambda = Mat::zeros(nb, comps.len());
        let mut block_loadings = vec![];
        for (k, xs) in scaled.iter().enumerate() {
            let mut l = Mat::zeros(xs.ncols(), comps.len());
            for (a, t) in comps.iter().enumerate() {
                let tt = dot(t, t);
                let xt: Vec<f64> = (0..xs.ncols()).map(|j| dot(xs.col(j), t)).collect();
                lambda.set(k, a, if tt > 0.0 { dot(&xt, &xt) / (norms[k] * tt) } else { 0.0 });
                for (j, v) in xt.iter().enumerate() {
                    l.set(j, a, if tt > 0.0 { v / tt } else { 0.0 });
                }
            }
            block_loadings.push(l);
        }
        let mut contribution = lambda.clone();
        for a in 0..comps.len() {
            let s: f64 = lambda.col(a).iter().sum();
            if s > 0.0 {
                contribution.col_mut(a).iter_mut().for_each(|v| *v /= s);
            }
        }
        Ok(ConsensusOpls {
            model,
            ranges,
            rv,
            weights,
            kernel_norms: norms,
            lambda,
            contribution,
            block_loadings,
            options: opts.clone(),
        })
    }

    /// Predicted responses (original units) of new observations, as blocks.
    pub fn predict(&self, blocks: &[Mat]) -> Result<Mat> {
        self.model.predict(&concat_raw(blocks, &self.ranges)?)
    }

    /// Predicted classes (consensus OPLS-DA).
    pub fn predict_class(&self, blocks: &[Mat]) -> Result<Vec<String>> {
        self.model.predict_class(&concat_raw(blocks, &self.ranges)?)
    }

    /// Response permutation test: the whole consensus model is refitted on
    /// `n_perm` permutations of the rows of `y` (within `groups` if given),
    /// block weights included, with the model's numbers of components.
    /// `blocks` and `y` are the training data (for consensus OPLS-DA, the
    /// dummy response, [`crate::pls::dummy_y_ordered`] with the model's
    /// classes).
    pub fn permutation_test(
        &self,
        blocks: &[Mat],
        y: &Mat,
        groups: Option<&[usize]>,
        n_perm: usize,
        seed: u64,
    ) -> Result<PermutationTest> {
        let m = &self.model;
        let q2 = m.q2.ok_or_else(|| ChemoError::Param("a permutation test needs cross-validation for Q2".into()))?;
        if y.nrows() != m.scores.nrows() || y.ncols() != m.y_weights.nrows() {
            return Err(ChemoError::Shape("y is not the shape of the training response".into()));
        }
        check_groups(groups, y.nrows())?;
        let mut fixed = self.options.clone();
        fixed.opls.n_ortho = Some(m.n_ortho());
        fixed.opls.n_pred = Some(m.n_pred());
        let res: Result<Vec<(f64, f64, f64)>> = permutations(y.nrows(), n_perm, seed, groups)
            .par_iter()
            .map(|idx| {
                let yp = y.select_rows(idx);
                let p = ConsensusOpls::fit(blocks, &yp, &fixed)?.model;
                Ok((p.r2y, p.q2.unwrap(), similarity(y, &yp)))
            })
            .collect();
        Ok(summarise(m.r2y, q2, res?))
    }

    /// Predictive and orthogonal scores of new observations, as blocks.
    pub fn transform(&self, blocks: &[Mat]) -> Result<(Mat, Mat)> {
        self.model.transform(&concat_raw(blocks, &self.ranges)?)
    }
}

/// `|A A'|_F` for `A` (`n x p`), from the smaller Gram matrix.
fn gram_frobenius(a: &Mat) -> f64 {
    let g = if a.nrows() <= a.ncols() { a.matmul(&a.transpose()) } else { a.transpose().matmul(a) };
    g.sum_sq().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gram_norm_is_the_same_from_both_sides() {
        let a = Mat::from_rows(&[[1.0, 2.0, 0.5], [0.0, -1.0, 3.0]]).unwrap();
        let g1 = a.matmul(&a.transpose()).sum_sq().sqrt();
        let g2 = a.transpose().matmul(&a).sum_sq().sqrt();
        assert!((g1 - g2).abs() < 1e-12);
        assert!((gram_frobenius(&a) - g1).abs() < 1e-12);
        assert!((gram_frobenius(&a.transpose()) - g1).abs() < 1e-12);
    }
}
