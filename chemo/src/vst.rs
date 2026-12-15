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

/// Counts in either layout, read one feature (column) at a time.
trait Counts: Sync {
    fn n(&self) -> usize;
    fn p(&self) -> usize;
    /// Calls `f(row, value)` for the nonzeros of column `j`, in row order.
    fn for_nonzero(&self, j: usize, f: &mut dyn FnMut(usize, f64));
}

impl Counts for Mat {
    fn n(&self) -> usize {
        self.nrows()
    }
    fn p(&self) -> usize {
        self.ncols()
    }
    fn for_nonzero(&self, j: usize, f: &mut dyn FnMut(usize, f64)) {
        for (i, &v) in self.col(j).iter().enumerate() {
            if v != 0.0 {
                f(i, v);
            }
        }
    }
}

/// Column view of a CSR matrix: its transpose, 12 bytes per nonzero.
struct CscView {
    n: usize,
    t: CsrMat,
}

impl CscView {
    fn new(x: &CsrMat) -> Self {
        CscView { n: x.indptr().len() - 1, t: x.transpose() }
    }
}

impl Counts for CscView {
    fn n(&self) -> usize {
        self.n
    }
    fn p(&self) -> usize {
        self.t.indptr().len() - 1
    }
    fn for_nonzero(&self, j: usize, f: &mut dyn FnMut(usize, f64)) {
        let r = self.t.indptr()[j]..self.t.indptr()[j + 1];
        for (&i, &v) in self.t.indices()[r.clone()].iter().zip(&self.t.values()[r]) {
            f(i as usize, v);
        }
    }
}

fn check_counts<C: Counts>(c: &C) -> Result<()> {
    let bad = (0..c.p()).into_par_iter().any(|j| {
        let mut bad = false;
        c.for_nonzero(j, &mut |_, v| bad |= !v.is_finite() || v < 0.0);
        bad
    });
    if bad {
        return Err(ChemoError::Domain("counts must be finite and non-negative".into()));
    }
    Ok(())
}

fn size_factors<C: Counts>(c: &C, method: SizeFactors) -> Result<Vec<f64>> {
    let (n, p) = (c.n(), c.p());
    let sf = match method {
        SizeFactors::TotalCount => {
            let mut tot = vec![0.0; n];
            for j in 0..p {
                c.for_nonzero(j, &mut |i, v| tot[i] += v);
            }
            let lg = tot.iter().map(|t| t.ln()).sum::<f64>() / n as f64;
            tot.iter().map(|t| t / lg.exp()).collect::<Vec<_>>()
        }
        SizeFactors::MedianRatio | SizeFactors::PosCounts => {
            let pos = method == SizeFactors::PosCounts;
            let mut ratios: Vec<Vec<f64>> = vec![vec![]; n];
            let mut col: Vec<(usize, f64)> = Vec::new();
            for j in 0..p {
                col.clear();
                c.for_nonzero(j, &mut |i, v| col.push((i, v.ln())));
                if col.is_empty() || (!pos && col.len() < n) {
                    continue;
                }
                // log geometric mean; poscounts divides by n (zeros count as 1).
                let lgm = col.iter().map(|(_, l)| l).sum::<f64>() / if pos { n as f64 } else { col.len() as f64 };
                for &(i, l) in &col {
                    ratios[i].push(l - lgm);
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

/// The likelihood of [`nb_cr_loglik`] for one gene, arranged for repeated
/// evaluation: with `L_i = ln(1 + alpha mu_i)`,
/// `ll = sum_{k_i > 0} [lnG(r + k_i) - lnG(r) + k_i (ln mu_i + ln alpha - L_i)]
///      - r sum_i L_i - 0.5 ln sum_i mu_i / (1 + alpha mu_i)`,
/// one logarithm per sample. The log-gamma ratios use the distinct counts.
struct GeneLik<'a> {
    mu: &'a [f64],
    /// Nonzero samples, ascending: (sample, k, ln mu).
    nz: Vec<(usize, f64, f64)>,
    /// Distinct integer counts up to 4096, ascending, with multiplicities.
    int_counts: Vec<(usize, f64)>,
    /// Other nonzero counts (fractional or large).
    other_counts: Vec<f64>,
}

impl<'a> GeneLik<'a> {
    fn new(counts: &[f64], mu: &'a [f64]) -> Self {
        let nz: Vec<(usize, f64, f64)> = counts
            .iter()
            .zip(mu)
            .enumerate()
            .filter(|(_, (k, _))| **k > 0.0)
            .map(|(i, (&k, &m))| (i, k, m.ln()))
            .collect();
        let mut ints: Vec<usize> = vec![];
        let mut other_counts = vec![];
        for &(_, k, _) in &nz {
            if k.fract() == 0.0 && k <= 4096.0 {
                ints.push(k as usize);
            } else {
                other_counts.push(k);
            }
        }
        ints.sort_unstable();
        let mut int_counts: Vec<(usize, f64)> = vec![];
        for k in ints {
            match int_counts.last_mut() {
                Some((v, m)) if *v == k => *m += 1.0,
                _ => int_counts.push((k, 1.0)),
            }
        }
        GeneLik { mu, nz, int_counts, other_counts }
    }

    fn eval(&self, alpha: f64) -> f64 {
        let r = 1.0 / alpha;
        let la = alpha.ln();
        // Log-gamma ratios: sum_{i<k} ln(r + i), accumulated over ascending k.
        let mut lg = 0.0;
        let (mut acc, mut upto) = (0.0, 0usize);
        for &(k, mult) in &self.int_counts {
            while upto < k {
                acc += (r + upto as f64).ln();
                upto += 1;
            }
            lg += mult * acc;
        }
        if !self.other_counts.is_empty() {
            let lgr = ln_gamma(r);
            lg += self.other_counts.iter().map(|&k| ln_gamma(r + k) - lgr).sum::<f64>();
        }
        let (mut sum_l, mut w, mut kl) = (0.0, 0.0, 0.0);
        let mut next = self.nz.iter().peekable();
        for (i, &m) in self.mu.iter().enumerate() {
            let l = (alpha * m).ln_1p();
            sum_l += l;
            w += m / (1.0 + alpha * m);
            if let Some(&(_, k, lm)) = next.next_if(|e| e.0 == i) {
                kl += k * (lm + la - l);
            }
        }
        lg - r * sum_l + kl - 0.5 * w.ln()
    }
}

/// Maximise over `log alpha` in `[ln(MIN), ln(max)]`: a coarse grid, then
/// Brent's method (golden section with parabolic steps) around the best grid
/// point.
fn gene_dispersion(counts: &[f64], mu: &[f64], max_disp: f64) -> f64 {
    let (lo, hi) = (MIN_DISPERSION.ln(), max_disp.ln());
    let lik = GeneLik::new(counts, mu);
    let f = |la: f64| lik.eval(la.exp());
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
    let x = brent_max(f, (best - step).max(lo), (best + step).min(hi), 1e-10);
    if f(x) >= best_v {
        x.exp()
    } else {
        best.exp()
    }
}

/// Maximum of a unimodal `f` on `[a, b]` by Brent's method; `tol` is the
/// absolute tolerance on the argument.
fn brent_max(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let g = |x: f64| -f(x);
    let c = (3.0 - 5f64.sqrt()) / 2.0;
    let mut x = a + c * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = g(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        let tol1 = tol + 1e-12 * x.abs();
        let tol2 = 2.0 * tol1;
        if (x - m).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }
        let mut golden = true;
        if e.abs() > tol1 {
            // Parabola through x, w, v.
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            if p.abs() < (0.5 * q * e).abs() && p > q * (a - x) && p < q * (b - x) {
                e = d;
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = if x < m { tol1 } else { -tol1 };
                }
                golden = false;
            }
        }
        if golden {
            e = if x < m { b - x } else { a - x };
            d = c * e;
        }
        let u = if d.abs() >= tol1 { x + d } else { x + tol1.copysign(d) };
        let fu = g(u);
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            (v, fv, w, fw, x, fx) = (w, fw, x, fx, u, fu);
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                (v, fv, w, fw) = (w, fw, u, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        }
    }
    x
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
                let mut k = vec![0.0; n];
                c.for_nonzero(j, &mut |i, v| k[i] = v);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_likelihood_equals_the_reference() {
        let counts = [0.0, 3.0, 1.0, 0.0, 12.0, 7.0, 3.0, 0.0, 5000.0, 2.5];
        let mu: Vec<f64> = (0..counts.len()).map(|i| 0.5 + i as f64 * 0.7).collect();
        let lik = GeneLik::new(&counts, &mu);
        for alpha in [1e-8, 1e-4, 0.01, 0.3, 2.0, 40.0] {
            let (a, b) = (lik.eval(alpha), nb_cr_loglik(&counts, &mu, alpha));
            assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "alpha {alpha}: {a} vs {b}");
        }
    }

    #[test]
    fn brent_finds_the_maximum() {
        let x = brent_max(|x| -(x - 0.3).powi(2) + 0.1 * (x - 0.3).powi(3), -2.0, 2.0, 1e-10);
        assert!((x - 0.3).abs() < 1e-8, "{x}");
        let edge = brent_max(|x| x, 0.0, 1.0, 1e-10);
        assert!(edge > 1.0 - 1e-8, "{edge}");
    }
}
