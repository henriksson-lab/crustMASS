//! Multiblock and hierarchical models.
//!
//! **Multiblock PCA and PLS.** Consensus PCA (CPCA-W) and multiblock PLS with
//! super-score deflation give the same super scores as PCA and PLS of the
//! concatenated, block-scaled blocks (Westerhuis, Kourti and MacGregor 1998;
//! Westerhuis and Smilde 2001). They are fitted that way here, and the block
//! level results are derived from the concatenated model: for component `a`
//! and block `b`, the super weight is `w_T[b, a] = |w_a[b]|` (the part of the
//! weight vector on the block's variables), the block weight is
//! `w_b,a = w_a[b] / |w_a[b]|`. Block scores come in two conventions: from
//! the block-scaled but undeflated block, `t_b,a = X_b w_b,a` (as in the R
//! multiblock package), and from the block deflated by the previous super
//! scores, `t_b,a = E_b,a w_b,a`, for which `t_a = sum_b w_T[b, a] t_b,a`.
//!
//! **Hierarchical models.** Base models (PCA or PLS) are fitted per block and
//! their scores become the variables of a top model (PCA or PLS), as in
//! SIMCA's hierarchical models.
//!
//! ```
//! use chemo::stats::Rng;
//! use chemo::{BlockWeight, Mat, MbPls, PlsOptions};
//!
//! let mut r = Rng::new(4);
//! let t: Vec<f64> = (0..30).map(|_| r.normal()).collect();
//! let mut block = |p: usize| {
//!     let mut b = Mat::zeros(30, p);
//!     (0..30).for_each(|i| (0..p).for_each(|j| b.set(i, j, t[i] * (j as f64 - 1.0) + 0.5 * r.normal())));
//!     b
//! };
//! let blocks = vec![block(12), block(4)];
//! let y = Mat::from_column(&t);
//! let opts = PlsOptions { n_components: Some(1), ..Default::default() };
//! let m = MbPls::fit(&blocks, &y, BlockWeight::SqrtVariables, &opts)?;
//! // Block importance (super weights, blocks x components) and the model.
//! let w = &m.blocks.super_weights;
//! let y_hat = m.predict(&blocks)?;
//! # assert_eq!((w.nrows(), y_hat.nrows()), (2, 30));
//! # Ok::<(), chemo::ChemoError>(())
//! ```

use crate::kernel::{Data, Kernel};
use crate::mat::{dot, Mat};
use crate::pca::{Pca, PcaOptions};
use crate::pls::{Pls, PlsOptions};
use crate::preprocess::{mean_var, ColumnScaler, Scaling};
use crate::{ChemoError, Result};

/// Weighting of whole blocks after column scaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BlockWeight {
    /// No block weighting.
    None,
    /// Divide each block by the square root of its number of variables, so
    /// UV-scaled blocks carry equal total variance (SIMCA's block scaling).
    #[default]
    SqrtVariables,
    /// Divide each block by the square root of its total variance after
    /// column scaling, so every block carries unit total variance.
    TotalVariance,
}

/// Column range `(start, end)` of a block in the concatenated matrix.
type Range = (usize, usize);

/// Concatenate blocks and build the block-scaled column scaler. Returns
/// `(X, scaler, column ranges)`.
fn concat(blocks: &[Mat], scaling: Scaling, weight: BlockWeight) -> Result<(Mat, ColumnScaler, Vec<Range>)> {
    if blocks.is_empty() {
        return Err(ChemoError::Param("no blocks".into()));
    }
    let n = blocks[0].nrows();
    if blocks.iter().any(|b| b.nrows() != n) {
        return Err(ChemoError::Shape("all blocks must have the same number of rows".into()));
    }
    let mut x = Mat::empty(n);
    let (mut mean, mut sd, mut scale) = (vec![], vec![], vec![]);
    let mut ranges = vec![];
    for b in blocks {
        let s = ColumnScaler::fit(b, scaling);
        let total_var: f64 =
            (0..b.ncols()).map(|j| mean_var(b.col(j)).1 / s.scale[j].powi(2)).filter(|v| v.is_finite()).sum();
        let f = match weight {
            BlockWeight::None => 1.0,
            BlockWeight::SqrtVariables => (b.ncols() as f64).sqrt(),
            BlockWeight::TotalVariance => total_var.sqrt().max(1e-300),
        };
        let start = x.ncols();
        for j in 0..b.ncols() {
            x.push_col(b.col(j));
        }
        ranges.push((start, x.ncols()));
        mean.extend_from_slice(&s.mean);
        sd.extend_from_slice(&s.sd);
        scale.extend(s.scale.iter().map(|v| v * f));
    }
    Ok((x, ColumnScaler { scaling, mean, sd, scale }, ranges))
}

/// Block-level results derived from a concatenated model.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BlockResults {
    /// Super weights `w_T` (`B x A`); each column has unit norm.
    pub super_weights: Mat,
    /// Block weights (or loadings for MB-PCA), one `p_b x A` matrix per
    /// block, unit-norm columns.
    pub block_weights: Vec<Mat>,
    /// Block scores from the undeflated blocks, one `n x A` matrix per block.
    pub block_scores: Vec<Mat>,
    /// Block scores from the blocks deflated by the previous super scores.
    pub block_scores_deflated: Vec<Mat>,
    /// Fraction of each block's sum of squares explained per component
    /// (`B x A`).
    pub r2_block: Mat,
}

fn block_results(
    x: &Mat,
    scaler: &ColumnScaler,
    ranges: &[(usize, usize)],
    weights: &Mat,
    scores: &Mat,
    loadings: &Mat,
) -> Result<BlockResults> {
    let nb = ranges.len();
    let a = weights.ncols();
    let mut k = x.kernel(scaler, crate::mat::MissingScores::Rescale)?;
    let ss_block: Vec<f64> = {
        let c = k.col_sum_sq();
        ranges.iter().map(|&(s, e)| c[s..e].iter().sum()).collect()
    };
    let mut super_weights = Mat::zeros(nb, a);
    let mut block_weights: Vec<Mat> = ranges.iter().map(|&(s, e)| Mat::zeros(e - s, a)).collect();
    let mut block_scores: Vec<Mat> = ranges.iter().map(|_| Mat::zeros(x.nrows(), a)).collect();
    let mut block_scores_deflated = block_scores.clone();
    let x0 = k.matrix().clone();
    let mut r2_block = Mat::zeros(nb, a);
    for c in 0..a {
        let w = weights.col(c);
        let t = scores.col(c);
        let p = loadings.col(c);
        let e = k.matrix().clone();
        for (b, &(s, en)) in ranges.iter().enumerate() {
            let wb = &w[s..en];
            let nrm = dot(wb, wb).sqrt();
            super_weights.set(b, c, nrm);
            let mut tb = vec![0.0; x.nrows()];
            let mut tb0 = vec![0.0; x.nrows()];
            for (jj, j) in (s..en).enumerate() {
                let v = if nrm > 0.0 { wb[jj] / nrm } else { 0.0 };
                block_weights[b].set(jj, c, v);
                for i in 0..x.nrows() {
                    let (xv, x0v) = (e.get(i, j), x0.get(i, j));
                    if !xv.is_nan() {
                        tb[i] += xv * v;
                        tb0[i] += x0v * v;
                    }
                }
            }
            block_scores_deflated[b].col_mut(c).copy_from_slice(&tb);
            block_scores[b].col_mut(c).copy_from_slice(&tb0);
            let pb = &p[s..en];
            r2_block.set(b, c, if ss_block[b] > 0.0 { dot(t, t) * dot(pb, pb) / ss_block[b] } else { 0.0 });
        }
        k.deflate(t, p);
    }
    Ok(BlockResults { super_weights, block_weights, block_scores, block_scores_deflated, r2_block })
}

/// Multiblock PCA (consensus PCA, CPCA-W).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MbPca {
    /// The PCA of the concatenated, block-scaled data (super scores and
    /// loadings, diagnostics).
    pub model: Pca,
    pub blocks: BlockResults,
    /// Column range of each block in the concatenated data.
    pub ranges: Vec<(usize, usize)>,
}

impl MbPca {
    pub fn fit(blocks: &[Mat], weight: BlockWeight, opts: &PcaOptions) -> Result<MbPca> {
        let (x, scaler, ranges) = concat(blocks, opts.scaling, weight)?;
        let model = Pca::fit_with_scaler(&x, scaler.clone(), opts)?;
        let blocks = block_results(&x, &scaler, &ranges, &model.loadings, &model.scores, &model.loadings)?;
        Ok(MbPca { model, blocks, ranges })
    }

    /// Super scores of new observations, given as blocks.
    pub fn transform(&self, blocks: &[Mat]) -> Result<Mat> {
        self.model.transform(&concat_raw(blocks, &self.ranges)?)
    }
}

/// Multiblock PLS (MB-PLS with super-score deflation).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MbPls {
    /// The PLS of the concatenated, block-scaled data.
    pub model: Pls,
    pub blocks: BlockResults,
    pub ranges: Vec<(usize, usize)>,
    /// Block importance in prediction:
    /// `sqrt(B * sum_a SSY_a w_T[b, a]^2 / sum_a SSY_a)`, the block analogue
    /// of VIP (values above 1 mark important blocks).
    pub block_importance: Vec<f64>,
}

impl MbPls {
    pub fn fit(blocks: &[Mat], y: &Mat, weight: BlockWeight, opts: &PlsOptions) -> Result<MbPls> {
        let (x, scaler, ranges) = concat(blocks, opts.scaling, weight)?;
        let model = Pls::fit_with_scaler(&x, y, scaler.clone(), opts)?;
        let blocks = block_results(&x, &scaler, &ranges, &model.weights, &model.scores, &model.loadings)?;
        let nb = ranges.len() as f64;
        let tot: f64 = model.r2y.iter().sum();
        let block_importance = (0..ranges.len())
            .map(|b| {
                let s: f64 =
                    (0..model.n_components()).map(|a| model.r2y[a] * blocks.super_weights.get(b, a).powi(2)).sum();
                (nb * s / tot).sqrt()
            })
            .collect();
        Ok(MbPls { model, blocks, ranges, block_importance })
    }

    /// Predicted Y (original units) for new observations, given as blocks.
    pub fn predict(&self, blocks: &[Mat]) -> Result<Mat> {
        self.model.predict(&concat_raw(blocks, &self.ranges)?)
    }
}

pub(crate) fn concat_raw(blocks: &[Mat], ranges: &[(usize, usize)]) -> Result<Mat> {
    if blocks.len() != ranges.len() {
        return Err(ChemoError::Shape(format!("expected {} blocks, got {}", ranges.len(), blocks.len())));
    }
    let n = blocks[0].nrows();
    let mut x = Mat::empty(n);
    for (b, &(s, e)) in blocks.iter().zip(ranges) {
        if b.ncols() != e - s || b.nrows() != n {
            return Err(ChemoError::Shape("block shape differs from the training blocks".into()));
        }
        for j in 0..b.ncols() {
            x.push_col(b.col(j));
        }
    }
    Ok(x)
}

/// Base model of a hierarchical model.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BaseOptions {
    Pca(PcaOptions),
    /// PLS of the block against the hierarchical model's response.
    Pls(PlsOptions),
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BaseModel {
    Pca(Pca),
    Pls(Pls),
}

impl BaseModel {
    fn scores(&self) -> &Mat {
        match self {
            BaseModel::Pca(m) => &m.scores,
            BaseModel::Pls(m) => &m.scores,
        }
    }
    fn transform(&self, x: &Mat) -> Result<Mat> {
        match self {
            BaseModel::Pca(m) => m.transform(x),
            BaseModel::Pls(m) => m.transform(x),
        }
    }
}

/// Top model of a hierarchical model.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TopModel {
    Pca(Pca),
    Pls(Pls),
}

/// Hierarchical model: per-block base models, and a top model on their
/// scores.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Hierarchical {
    pub base: Vec<BaseModel>,
    pub top: TopModel,
    /// For each top-level variable, `(block, component)`.
    pub top_variables: Vec<(usize, usize)>,
}

impl Hierarchical {
    /// Fit base models (one set of options per block) and a top model. With
    /// `y = Some(..)` the top model is a PLS with `top_pls`; otherwise a PCA
    /// with `top_pca`.
    pub fn fit(
        blocks: &[Mat],
        base: &[BaseOptions],
        y: Option<&Mat>,
        top_pca: &PcaOptions,
        top_pls: &PlsOptions,
    ) -> Result<Hierarchical> {
        if blocks.len() != base.len() {
            return Err(ChemoError::Param("one base model per block is needed".into()));
        }
        let mut models = vec![];
        for (b, o) in blocks.iter().zip(base) {
            models.push(match o {
                BaseOptions::Pca(po) => BaseModel::Pca(Pca::fit(b, po)?),
                BaseOptions::Pls(po) => {
                    let y = y.ok_or_else(|| ChemoError::Param("a PLS base model needs y".into()))?;
                    BaseModel::Pls(Pls::fit(b, y, po)?)
                }
            });
        }
        let (z, top_variables) = Self::stack(models.iter().map(|m| m.scores().clone()).collect());
        let top = match y {
            Some(y) => TopModel::Pls(Pls::fit(&z, y, top_pls)?),
            None => TopModel::Pca(Pca::fit(&z, top_pca)?),
        };
        Ok(Hierarchical { base: models, top, top_variables })
    }

    fn stack(scores: Vec<Mat>) -> (Mat, Vec<(usize, usize)>) {
        let n = scores[0].nrows();
        let mut z = Mat::empty(n);
        let mut vars = vec![];
        for (b, s) in scores.iter().enumerate() {
            for a in 0..s.ncols() {
                z.push_col(s.col(a));
                vars.push((b, a));
            }
        }
        (z, vars)
    }

    /// Top-level scores of new observations, given as blocks.
    pub fn transform(&self, blocks: &[Mat]) -> Result<Mat> {
        let z = self.top_input(blocks)?;
        match &self.top {
            TopModel::Pca(m) => m.transform(&z),
            TopModel::Pls(m) => m.transform(&z),
        }
    }

    /// Predicted Y for new observations (PLS top model only).
    pub fn predict(&self, blocks: &[Mat]) -> Result<Mat> {
        let z = self.top_input(blocks)?;
        match &self.top {
            TopModel::Pls(m) => m.predict(&z),
            TopModel::Pca(_) => Err(ChemoError::Param("the top model is a PCA".into())),
        }
    }

    fn top_input(&self, blocks: &[Mat]) -> Result<Mat> {
        if blocks.len() != self.base.len() {
            return Err(ChemoError::Shape(format!("expected {} blocks, got {}", self.base.len(), blocks.len())));
        }
        let s: Result<Vec<Mat>> = self.base.iter().zip(blocks).map(|(m, b)| m.transform(b)).collect();
        Ok(Self::stack(s?).0)
    }
}
