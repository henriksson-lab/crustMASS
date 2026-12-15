//! Variance-stabilising transformation for count data (negative binomial),
//! after DESeq2 (Love, Huber and Anders 2014; Anders and Huber 2010):
//!
//! 1. Size factors by the median-of-ratios method (or `poscounts` for
//!    sparse data, or total counts).
//! 2. Gene-wise dispersion: maximum likelihood with the Cox-Reid adjustment
//!    for an intercept-only design, with `mu_ij = s_i * mean_i(k_ij / s_i)`.
//! 3. A parametric trend `alpha(mu) = a0 + a1 / mu`, fitted by a gamma GLM
//!    with identity link, excluding outlying genes iteratively.
//! 4. The closed-form transform for that trend, in log2 units:
//!    `vst(q) = log2((1 + a1 + 2 a0 q + 2 sqrt(a0 q (1 + a1 + a0 q))) / (4 a0))`
//!    of the normalised counts `q = k / s`.
//!
//! Rows are samples and columns are features (genes), as everywhere in this
//! crate. For a sparse matrix the result is `vst(q) - vst(0)`, which keeps
//! zeros at zero; it differs from the dense result by a constant, which
//! column centring removes.

use rayon::prelude::*;

use crate::mat::Mat;
use crate::preprocess::median;
use crate::sparse::CsrMat;
use crate::stats::ln_gamma;
use crate::{ChemoError, Result};

/// Size factor estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SizeFactors {
    /// Median of ratios to the per-gene geometric mean, over genes with no
    /// zero count (DESeq2's default).
    #[default]
    MedianRatio,
    /// Geometric means over positive counts only (DESeq2 `poscounts`), for
    /// sparse data where few genes are nonzero everywhere.
    PosCounts,
    /// Total count per sample, scaled to geometric mean 1.
    TotalCount,
}

/// Minimum dispersion (as in DESeq2).
pub const MIN_DISPERSION: f64 = 1e-8;

/// A fitted variance-stabilising transformation.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vst {
    pub size_factors: Vec<f64>,
    /// Mean normalised count per feature.
    pub base_mean: Vec<f64>,
    /// Gene-wise dispersion estimates (`NaN` for all-zero features).
    pub gene_dispersion: Vec<f64>,
    /// Trend coefficients: `alpha(mu) = asymptotic + extra_poisson / mu`.
    pub asymptotic: f64,
    pub extra_poisson: f64,
}

/// Counts in either layout, as needed here.
trait Counts: Sync {
    fn n(&self) -> usize;
    fn p(&self) -> usize;
    /// Values of column j, as (row, value) pairs for nonzeros.
    fn col_nonzero(&self, j: usize) -> Vec<(usize, f64)>;
}

impl Counts for Mat {
    fn n(&self) -> usize {
        self.nrows()
    }
    fn p(&self) -> usize {
        self.ncols()
    }
    fn col_nonzero(&self, j: usize) -> Vec<(usize, f64)> {
        self.col(j).iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, v)| (i, *v)).collect()
    }
}

/// Column view of a CSR matrix (built once).
struct CscView {
    n: usize,
    cols: Vec<Vec<(usize, f64)>>,
}

impl CscView {
    fn new(x: &CsrMat) -> Self {
        let n = x.indptr().len() - 1;
        let p = crate::kernel::LinOp::ncols(x);
        let mut cols = vec![vec![]; p];
        for i in 0..n {
            for k in x.indptr()[i]..x.indptr()[i + 1] {
                cols[x.indices()[k] as usize].push((i, x.values()[k]));
            }
        }
        CscView { n, cols }
    }
}

impl Counts for CscView {
    fn n(&self) -> usize {
        self.n
    }
    fn p(&self) -> usize {
        self.cols.len()
    }
    fn col_nonzero(&self, j: usize) -> Vec<(usize, f64)> {
        self.cols[j].clone()
    }
}

fn check_counts<C: Counts>(c: &C) -> Result<()> {
    for j in 0..c.p() {
        for (_, v) in c.col_nonzero(j) {
            if !v.is_finite() || v < 0.0 {
                return Err(ChemoError::Domain("counts must be finite and non-negative".into()));
            }
        }
    }
    Ok(())
}

fn size_factors<C: Counts>(c: &C, method: SizeFactors) -> Result<Vec<f64>> {
    let (n, p) = (c.n(), c.p());
    let cols: Vec<Vec<(usize, f64)>> = (0..p).map(|j| c.col_nonzero(j)).collect();
    let sf = match method {
        SizeFactors::TotalCount => {
            let mut tot = vec![0.0; n];
            for col in &cols {
                for &(i, v) in col {
                    tot[i] += v;
                }
            }
            let lg = tot.iter().map(|t| t.ln()).sum::<f64>() / n as f64;
            tot.iter().map(|t| t / lg.exp()).collect::<Vec<_>>()
        }
        SizeFactors::MedianRatio | SizeFactors::PosCounts => {
            let pos = method == SizeFactors::PosCounts;
            let mut ratios: Vec<Vec<f64>> = vec![vec![]; n];
            for col in &cols {
                if col.is_empty() || (!pos && col.len() < n) {
                    continue;
                }
                // log geometric mean; poscounts divides by n (zeros count as 1).
                let lgm = col.iter().map(|(_, v)| v.ln()).sum::<f64>() / if pos { n as f64 } else { col.len() as f64 };
                for &(i, v) in col {
                    ratios[i].push(v.ln() - lgm);
                }
            }
            let mut sf: Vec<f64> = ratios.iter().map(|r| median(r).exp()).collect();
            if pos {
                // Scale to geometric mean 1.
                let lg = sf.iter().map(|s| s.ln()).sum::<f64>() / n as f64;
                sf.iter_mut().for_each(|s| *s /= lg.exp());
            }
            sf
        }
    };
    if let Some(i) = sf.iter().position(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(ChemoError::Domain(format!(
            "size factor of sample {i} is undefined{}",
            if method == SizeFactors::MedianRatio {
                " (no gene without zeros? try SizeFactors::PosCounts)"
            } else {
                ""
            }
        )));
    }
    Ok(sf)
}

/// Cox-Reid adjusted NB log-likelihood of dispersion `alpha` for one gene
/// with an intercept-only design, given counts and fitted means.
pub fn nb_cr_loglik(counts: &[f64], mu: &[f64], alpha: f64) -> f64 {
    let r = 1.0 / alpha;
    let lgr = ln_gamma(r);
    let mut ll = 0.0;
    let mut w = 0.0;
    for (&k, &m) in counts.iter().zip(mu) {
        ll += ln_gamma_ratio(r, k, lgr) - r * (m / r).ln_1p() + if k > 0.0 { k * (m / (r + m)).ln() } else { 0.0 };
        w += m / (1.0 + alpha * m);
    }
    ll - 0.5 * w.ln()
}

/// `ln Gamma(r + k) - ln Gamma(r)`, exactly as a sum of logs for small
/// integer `k` (the difference of log-gammas cancels badly when `r >> k`).
fn ln_gamma_ratio(r: f64, k: f64, lgr: f64) -> f64 {
    if k == 0.0 {
        0.0
    } else if k.fract() == 0.0 && k <= 4096.0 {
        (0..k as usize).map(|i| (r + i as f64).ln()).sum()
    } else {
        ln_gamma(r + k) - lgr
    }
}

/// Maximise over `log alpha` in `[ln(MIN), ln(max)]`: a coarse grid, then
/// golden-section search around the best grid point.
fn gene_dispersion(counts: &[f64], mu: &[f64], max_disp: f64) -> f64 {
    let (lo, hi) = (MIN_DISPERSION.ln(), max_disp.ln());
    let f = |la: f64| nb_cr_loglik(counts, mu, la.exp());
    let grid = 40;
    let step = (hi - lo) / grid as f64;
    let (mut best, mut best_v) = (lo, f64::NEG_INFINITY);
    for g in 0..=grid {
        let la = lo + g as f64 * step;
        let v = f(la);
        if v > best_v {
            best_v = v;
            best = la;
        }
    }
    let (mut a, mut b) = ((best - step).max(lo), (best + step).min(hi));
    let gr = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..100 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f(d);
        }
        if b - a < 1e-10 {
            break;
        }
    }
    (0.5 * (a + b)).exp()
}

/// Gamma GLM with identity link of `disp ~ a0 + a1 / mean`, by IRLS, with
/// iterative exclusion of genes whose dispersion is outside
/// `[1e-4, 15] x fitted`. Returns `(a0, a1)`.
pub fn parametric_fit(mean: &[f64], disp: &[f64]) -> Result<(f64, f64)> {
    let mut coef = (0.1, 1.0);
    for _outer in 0..10 {
        let good: Vec<usize> = (0..mean.len())
            .filter(|&g| {
                let r = disp[g] / (coef.0 + coef.1 / mean[g]);
                r > 1e-4 && r < 15.0
            })
            .collect();
        if good.len() < 3 {
            return Err(ChemoError::Domain("too few genes for the dispersion trend".into()));
        }
        let mut c = coef;
        for _irls in 0..100 {
            // Weighted least squares with weights 1 / mu^2.
            let (mut s0, mut s1, mut s2, mut t0, mut t1) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &g in &good {
                let x = 1.0 / mean[g];
                let mu = (c.0 + c.1 * x).max(1e-12);
                let w = 1.0 / (mu * mu);
                s0 += w;
                s1 += w * x;
                s2 += w * x * x;
                t0 += w * disp[g];
                t1 += w * x * disp[g];
            }
            let det = s0 * s2 - s1 * s1;
            let new = ((s2 * t0 - s1 * t1) / det, (s0 * t1 - s1 * t0) / det);
            let conv = (new.0 - c.0).abs() <= 1e-10 * c.0.abs() && (new.1 - c.1).abs() <= 1e-10 * c.1.abs();
            c = new;
            if conv {
                break;
            }
        }
        if !(c.0 > 0.0 && c.1 > 0.0) {
            return Err(ChemoError::Domain("parametric dispersion trend has non-positive coefficients".into()));
        }
        let change = (c.0 / coef.0).ln().powi(2) + (c.1 / coef.1).ln().powi(2);
        coef = c;
        if change < 1e-6 {
            break;
        }
    }
    Ok(coef)
}

impl Vst {
    fn fit_counts<C: Counts>(c: &C, method: SizeFactors) -> Result<Vst> {
        check_counts(c)?;
        let (n, p) = (c.n(), c.p());
        let sf = size_factors(c, method)?;
        let max_disp = (n as f64).max(10.0);
        let per_gene: Vec<(f64, f64)> = (0..p)
            .into_par_iter()
            .map(|j| {
                let nz = c.col_nonzero(j);
                let mut k = vec![0.0; n];
                for (i, v) in nz {
                    k[i] = v;
                }
                let bm = k.iter().zip(&sf).map(|(v, s)| v / s).sum::<f64>() / n as f64;
                if bm <= 0.0 {
                    return (0.0, f64::NAN);
                }
                let mu: Vec<f64> = sf.iter().map(|s| s * bm).collect();
                (bm, gene_dispersion(&k, &mu, max_disp))
            })
            .collect();
        let (base_mean, gene_dispersion): (Vec<f64>, Vec<f64>) = per_gene.into_iter().unzip();
        let use_fit: Vec<usize> = (0..p).filter(|&g| gene_dispersion[g] > 100.0 * MIN_DISPERSION).collect();
        let means: Vec<f64> = use_fit.iter().map(|&g| base_mean[g]).collect();
        let disps: Vec<f64> = use_fit.iter().map(|&g| gene_dispersion[g]).collect();
        let (a0, a1) = parametric_fit(&means, &disps)?;
        Ok(Vst { size_factors: sf, base_mean, gene_dispersion, asymptotic: a0, extra_poisson: a1 })
    }

    /// Fit on a dense count matrix (samples x features).
    pub fn fit(counts: &Mat, method: SizeFactors) -> Result<Vst> {
        if counts.has_missing() {
            return Err(ChemoError::Param("counts must not have missing values".into()));
        }
        Self::fit_counts(counts, method)
    }

    /// Fit on a sparse count matrix.
    pub fn fit_sparse(counts: &CsrMat, method: SizeFactors) -> Result<Vst> {
        Self::fit_counts(&CscView::new(counts), method)
    }

    /// Fitted dispersion trend at mean `mu`.
    pub fn trend(&self, mu: f64) -> f64 {
        self.asymptotic + self.extra_poisson / mu
    }

    /// The transform of a normalised count `q`.
    pub fn transform_value(&self, q: f64) -> f64 {
        vst_value(q, self.asymptotic, self.extra_poisson)
    }

    /// Transform dense counts, using the stored size factors (one per row).
    pub fn transform(&self, counts: &Mat) -> Result<Mat> {
        self.check_rows(counts.nrows())?;
        let mut out = counts.clone();
        for j in 0..out.ncols() {
            for (v, s) in out.col_mut(j).iter_mut().zip(&self.size_factors) {
                *v = self.transform_value(*v / s);
            }
        }
        Ok(out)
    }

    /// Transform sparse counts to `vst(q) - vst(0)`, keeping zeros.
    pub fn transform_sparse(&self, counts: &CsrMat) -> Result<CsrMat> {
        self.check_rows(counts.indptr().len() - 1)?;
        let v0 = self.transform_value(0.0);
        let inv: Vec<f64> = self.size_factors.iter().map(|s| 1.0 / s).collect();
        let scaled = counts.scale_rows(&inv);
        Ok(scaled.map_values(|_, q| self.transform_value(q) - v0))
    }

    fn check_rows(&self, n: usize) -> Result<()> {
        if n != self.size_factors.len() {
            return Err(ChemoError::Shape(format!(
                "{n} samples, but the transform has {} size factors",
                self.size_factors.len()
            )));
        }
        Ok(())
    }
}

/// DESeq2's closed-form VST for the parametric trend `a0 + a1 / mu`.
pub fn vst_value(q: f64, a0: f64, a1: f64) -> f64 {
    ((1.0 + a1 + 2.0 * a0 * q + 2.0 * (a0 * q * (1.0 + a1 + a0 * q)).sqrt()) / (4.0 * a0)).log2()
}
