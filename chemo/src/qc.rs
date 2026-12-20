//! Quality-control based signal correction and feature filters for
//! untargeted profiling data (metabolomics, lipidomics, proteomics), where
//! rows are injections and columns are features.
//!
//! - Drift and batch correction from pooled QC injections ([`qc_correct`]):
//!   per feature and batch, a robust LOWESS trend (Cleveland 1979) of the QC
//!   values against injection order, or the QC median, is divided out
//!   (or subtracted) and the overall QC median put back, in the spirit of
//!   QC-RLSC (Dunn et al. 2011). Batch offsets disappear with the trend.
//! - Batch correction without QC samples ([`batch_median_correct`]).
//! - QC metrics: relative standard deviation ([`rsd`]) and the dispersion
//!   ratio of QC to study samples ([`d_ratio`], Broadhurst et al. 2018).
//! - Filters: fraction of observed values per group ([`missing_fraction`],
//!   [`filter_missing`], the "80% rule" of Bijlsma et al. 2006) and the ratio
//!   of study samples to process blanks ([`blank_ratio`], [`filter_blank`]).
//!
//! Missing values are `NaN`. Nothing here is specific to mass spectrometry:
//! the inputs are a matrix, an injection order, masks and labels.

use crate::mat::Mat;
use crate::preprocess::median;
use crate::{ChemoError, Result};

/// Robust locally weighted linear regression (Cleveland 1979), evaluated at
/// every point. `x` need not be sorted; the fitted values come back in the
/// input order. `span` is the fraction of points in each local fit and
/// `iterations` the number of robustness re-weightings (R's `lowess` with
/// `delta = 0` uses the same definition: `f = 2/3, iter = 3` by default).
pub fn lowess(x: &[f64], y: &[f64], span: f64, iterations: usize) -> Result<Vec<f64>> {
    let n = x.len();
    if y.len() != n {
        return Err(ChemoError::Shape("lowess: x and y differ in length".into()));
    }
    if !(span > 0.0 && span <= 1.0) {
        return Err(ChemoError::Param("lowess: span must be in (0, 1]".into()));
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(ChemoError::Domain("lowess: non-finite input".into()));
    }
    if n < 2 {
        return Ok(y.to_vec());
    }
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let xs: Vec<f64> = ord.iter().map(|&i| x[i]).collect();
    let ys: Vec<f64> = ord.iter().map(|&i| y[i]).collect();
    let fit = lowess_sorted(&xs, &ys, span, iterations);
    let mut out = vec![0.0; n];
    for (k, &i) in ord.iter().enumerate() {
        out[i] = fit[k];
    }
    Ok(out)
}

fn lowess_sorted(x: &[f64], y: &[f64], span: f64, iterations: usize) -> Vec<f64> {
    let n = x.len();
    let q = ((span * n as f64 + 1e-7).floor() as usize).clamp(2, n);
    let range = x[n - 1] - x[0];
    let mut robust = vec![1.0; n];
    let mut fit = vec![0.0; n];
    let mut w = vec![0.0; n];
    for iter in 0..=iterations {
        let mut left = 0;
        let mut right = q - 1;
        for i in 0..n {
            // Slide the window of q nearest neighbours.
            while right < n - 1 && x[i] - x[left] > x[right + 1] - x[i] {
                left += 1;
                right += 1;
            }
            let h = (x[i] - x[left]).max(x[right] - x[i]);
            fit[i] = local_fit(x, y, i, left, h, range, &robust, &mut w);
        }
        if iter == iterations {
            break;
        }
        let res: Vec<f64> = (0..n).map(|i| (y[i] - fit[i]).abs()).collect();
        let cmad = 6.0 * median(&res);
        let mean_abs = y.iter().map(|v| v.abs()).sum::<f64>() / n as f64;
        if cmad < 1e-7 * mean_abs {
            break;
        }
        for i in 0..n {
            let r = res[i];
            robust[i] = if r <= 0.001 * cmad {
                1.0
            } else if r <= 0.999 * cmad {
                let u = r / cmad;
                (1.0 - u * u).powi(2)
            } else {
                0.0
            };
        }
    }
    fit
}

/// Weighted local linear fit at `x[i]` with tricube weights of bandwidth
/// `h`, using all points (ties included) within `h` of `x[i]`.
#[allow(clippy::too_many_arguments)]
fn local_fit(x: &[f64], y: &[f64], i: usize, left: usize, h: f64, range: f64, robust: &[f64], w: &mut [f64]) -> f64 {
    let n = x.len();
    let xi = x[i];
    let (h_out, h_in) = (0.999 * h, 0.001 * h);
    // Points left of the window can tie with its left end.
    let mut lo = left;
    while lo > 0 && xi - x[lo - 1] <= h_out {
        lo -= 1;
    }
    let mut hi = lo;
    let mut total = 0.0;
    while hi < n {
        let r = (x[hi] - xi).abs();
        if r > h_out {
            if x[hi] > xi {
                break;
            }
            w[hi] = 0.0;
        } else {
            let t = if r <= h_in {
                1.0
            } else {
                let u = r / h;
                (1.0 - u * u * u).powi(3)
            };
            w[hi] = t * robust[hi];
            total += w[hi];
        }
        hi += 1;
    }
    if total <= 0.0 {
        return y[i];
    }
    for v in &mut w[lo..hi] {
        *v /= total;
    }
    if h > 0.0 {
        let a: f64 = (lo..hi).map(|j| w[j] * x[j]).sum();
        let c: f64 = (lo..hi).map(|j| w[j] * (x[j] - a).powi(2)).sum();
        if c.sqrt() > 0.001 * range {
            let b = (xi - a) / c;
            for j in lo..hi {
                w[j] *= b * (x[j] - a) + 1.0;
            }
        }
    }
    (lo..hi).map(|j| w[j] * y[j]).sum()
}

/// Linear interpolation of the points `(xs, ys)` (`xs` sorted ascending) at
/// `x`; constant beyond the ends.
fn interpolate(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let k = xs.partition_point(|&v| v <= x);
    let (x0, x1, y0, y1) = (xs[k - 1], xs[k], ys[k - 1], ys[k]);
    if x1 == x0 {
        y1
    } else {
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    }
}

/// How the QC trend of a feature within a batch is modelled.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Trend {
    /// Robust LOWESS of the QC values against injection order.
    Lowess { span: f64, iterations: usize },
    /// The median of the batch's QC values: batch correction only.
    Median,
}

/// Whether the trend is divided out or subtracted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Correction {
    /// `x / trend * reference`, for raw intensities.
    #[default]
    Multiplicative,
    /// `x - trend + reference`, for log-transformed data.
    Additive,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QcOptions {
    pub trend: Trend,
    pub correction: Correction,
    /// Fewest observed QC values for a LOWESS trend; with fewer (but at
    /// least one) the batch's QC median is used.
    pub min_qc: usize,
}

impl Default for QcOptions {
    fn default() -> Self {
        QcOptions { trend: Trend::Lowess { span: 0.75, iterations: 3 }, correction: Correction::Multiplicative, min_qc: 5 }
    }
}

/// How one feature was corrected in one batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrendFit {
    Lowess,
    /// QC median (requested, or too few QC values, or a LOWESS trend that
    /// was not positive under multiplicative correction).
    Median,
    /// No usable QC value: left as it was.
    None,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QcCorrection {
    /// The corrected matrix.
    pub corrected: Mat,
    /// The trend evaluated at every injection (`NaN` where uncorrected).
    pub trend: Mat,
    /// The value the trend is mapped to per feature: the median of all QC
    /// values of the feature.
    pub reference: Vec<f64>,
    /// Batch labels in order of first appearance.
    pub batches: Vec<usize>,
    /// `fits[b][j]`: how feature `j` was corrected in batch `batches[b]`.
    pub fits: Vec<Vec<TrendFit>>,
}

/// Distinct labels in order of first appearance, and each row's index into
/// them.
fn label_index(labels: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut levels: Vec<usize> = Vec::new();
    let idx = labels
        .iter()
        .map(|l| match levels.iter().position(|v| v == l) {
            Some(k) => k,
            None => {
                levels.push(*l);
                levels.len() - 1
            }
        })
        .collect();
    (levels, idx)
}

fn check_len(len: usize, n: usize, what: &str) -> Result<()> {
    if len != n {
        return Err(ChemoError::Shape(format!("{what}: one value per row is needed ({len} given, {n} rows)")));
    }
    Ok(())
}

/// Correct within-batch drift and between-batch offsets using the QC rows.
///
/// For every feature and batch, the trend of the observed QC values against
/// `order` is fitted (see [`Trend`]), evaluated at every injection of the
/// batch by linear interpolation between the QC fits (constant beyond the
/// first and last QC), and divided out or subtracted; the median of all QC
/// values of the feature is then put back, so QC levels agree across
/// batches. Under multiplicative correction only positive QC values are
/// used. `batch = None` means one batch.
pub fn qc_correct(x: &Mat, order: &[f64], qc: &[bool], batch: Option<&[usize]>, opts: &QcOptions) -> Result<QcCorrection> {
    let (n, p) = (x.nrows(), x.ncols());
    check_len(order.len(), n, "injection order")?;
    check_len(qc.len(), n, "QC mask")?;
    if let Some(b) = batch {
        check_len(b.len(), n, "batch labels")?;
    }
    if order.iter().any(|v| !v.is_finite()) {
        return Err(ChemoError::Domain("injection order must be finite".into()));
    }
    if let Trend::Lowess { span, .. } = opts.trend {
        if !(span > 0.0 && span <= 1.0) {
            return Err(ChemoError::Param("LOWESS span must be in (0, 1]".into()));
        }
    }
    if !qc.iter().any(|&q| q) {
        return Err(ChemoError::Param("no QC rows".into()));
    }
    let ones = vec![0usize; n];
    let (batches, bidx) = label_index(batch.unwrap_or(&ones));
    let mult = opts.correction == Correction::Multiplicative;
    let usable = |v: f64| !v.is_nan() && (!mult || v > 0.0);
    let mut corrected = x.clone();
    let mut trend = Mat::zeros(n, p);
    trend.as_mut_slice().fill(f64::NAN);
    let mut reference = vec![f64::NAN; p];
    let mut fits = vec![vec![TrendFit::None; p]; batches.len()];
    let rows_of: Vec<Vec<usize>> = (0..batches.len()).map(|b| (0..n).filter(|&i| bidx[i] == b).collect()).collect();
    for j in 0..p {
        let col = x.col(j);
        let all_qc: Vec<f64> = (0..n).filter(|&i| qc[i] && usable(col[i])).map(|i| col[i]).collect();
        if all_qc.is_empty() {
            continue;
        }
        let refv = median(&all_qc);
        reference[j] = refv;
        for (b, rows) in rows_of.iter().enumerate() {
            let mut pts: Vec<(f64, f64)> =
                rows.iter().filter(|&&i| qc[i] && usable(col[i])).map(|&i| (order[i], col[i])).collect();
            if pts.is_empty() {
                continue;
            }
            pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (xs, ys): (Vec<f64>, Vec<f64>) = pts.iter().copied().unzip();
            let qmed = median(&ys);
            let mut kind = TrendFit::Median;
            let mut fitted = None;
            if let Trend::Lowess { span, iterations } = opts.trend {
                if xs.len() >= opts.min_qc.max(2) {
                    let f = lowess_sorted(&xs, &ys, span, iterations);
                    if !mult || f.iter().all(|&v| v > 0.0 && v.is_finite()) {
                        fitted = Some(f);
                        kind = TrendFit::Lowess;
                    }
                }
            }
            fits[b][j] = kind;
            let out = corrected.col_mut(j);
            for &i in rows {
                let t = match &fitted {
                    Some(f) => interpolate(&xs, f, order[i]),
                    None => qmed,
                };
                trend.set(i, j, t);
                out[i] = if mult { out[i] / t * refv } else { out[i] - t + refv };
            }
        }
    }
    Ok(QcCorrection { corrected, trend, reference, batches, fits })
}

/// Batch correction without QC samples: each batch's per-feature median
/// over the `reference` rows (all rows if `None`) is mapped to the median
/// of the per-batch medians, by ratio or by difference.
pub fn batch_median_correct(x: &Mat, batch: &[usize], reference: Option<&[bool]>, correction: Correction) -> Result<Mat> {
    let n = x.nrows();
    check_len(batch.len(), n, "batch labels")?;
    if let Some(r) = reference {
        check_len(r.len(), n, "reference mask")?;
    }
    let (levels, bidx) = label_index(batch);
    let mult = correction == Correction::Multiplicative;
    let mut out = x.clone();
    for j in 0..x.ncols() {
        let col = x.col(j);
        let meds: Vec<f64> = (0..levels.len())
            .map(|b| {
                let v: Vec<f64> = (0..n)
                    .filter(|&i| bidx[i] == b && reference.is_none_or(|r| r[i]))
                    .map(|i| col[i])
                    .filter(|&v| !v.is_nan() && (!mult || v > 0.0))
                    .collect();
                median(&v)
            })
            .collect();
        let obs: Vec<f64> = meds.iter().copied().filter(|v| !v.is_nan()).collect();
        if obs.is_empty() {
            continue;
        }
        let target = median(&obs);
        let c = out.col_mut(j);
        for i in 0..n {
            let m = meds[bidx[i]];
            if m.is_nan() {
                continue;
            }
            c[i] = if mult { c[i] / m * target } else { c[i] - m + target };
        }
    }
    Ok(out)
}

fn observed(col: &[f64], rows: &[bool]) -> Vec<f64> {
    col.iter().zip(rows).filter(|(v, &r)| r && !v.is_nan()).map(|(v, _)| *v).collect()
}

fn sd(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return f64::NAN;
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

/// Relative standard deviation in percent of each feature over the selected
/// rows (typically the QC injections), ignoring missing values; `NaN` with
/// fewer than two observed values.
pub fn rsd(x: &Mat, rows: &[bool]) -> Result<Vec<f64>> {
    check_len(rows.len(), x.nrows(), "row mask")?;
    Ok((0..x.ncols())
        .map(|j| {
            let v = observed(x.col(j), rows);
            let m = v.iter().sum::<f64>() / v.len() as f64;
            100.0 * sd(&v) / m.abs()
        })
        .collect())
}

/// Dispersion ratio in percent: the standard deviation over the QC rows
/// divided by that over the study-sample rows. Small values mean the
/// technical variation is small next to the biological variation.
pub fn d_ratio(x: &Mat, qc: &[bool], samples: &[bool]) -> Result<Vec<f64>> {
    check_len(qc.len(), x.nrows(), "QC mask")?;
    check_len(samples.len(), x.nrows(), "sample mask")?;
    Ok((0..x.ncols()).map(|j| 100.0 * sd(&observed(x.col(j), qc)) / sd(&observed(x.col(j), samples))).collect())
}

/// Fraction of missing values of each feature in each group: a
/// `features x groups` matrix with groups in order of first appearance
/// (returned too). With `zero_is_missing`, zeros count as missing.
pub fn missing_fraction(x: &Mat, groups: &[usize], zero_is_missing: bool) -> Result<(Mat, Vec<usize>)> {
    let n = x.nrows();
    check_len(groups.len(), n, "group labels")?;
    let (levels, gidx) = label_index(groups);
    let mut size = vec![0usize; levels.len()];
    for &g in &gidx {
        size[g] += 1;
    }
    let mut out = Mat::zeros(x.ncols(), levels.len());
    for j in 0..x.ncols() {
        let mut miss = vec![0usize; levels.len()];
        for (i, &v) in x.col(j).iter().enumerate() {
            if v.is_nan() || (zero_is_missing && v == 0.0) {
                miss[gidx[i]] += 1;
            }
        }
        for g in 0..levels.len() {
            out.set(j, g, miss[g] as f64 / size[g] as f64);
        }
    }
    Ok((out, levels))
}

/// Features observed in at least `min_present` (a fraction) of the rows of
/// at least one group, the "80% rule" with `min_present = 0.8`. Returns the
/// indices of the kept columns.
pub fn filter_missing(x: &Mat, groups: &[usize], min_present: f64, zero_is_missing: bool) -> Result<Vec<usize>> {
    if !(0.0..=1.0).contains(&min_present) {
        return Err(ChemoError::Param("min_present must be in [0, 1]".into()));
    }
    let (frac, _) = missing_fraction(x, groups, zero_is_missing)?;
    Ok((0..x.ncols()).filter(|&j| (0..frac.ncols()).any(|g| 1.0 - frac.get(j, g) >= min_present - 1e-12)).collect())
}

/// Ratio of each feature's median over the sample rows to its mean over the
/// blank rows, where a value missing in a blank counts as zero. Infinite
/// when the feature is absent from every blank, `NaN` when it is absent
/// from every sample.
pub fn blank_ratio(x: &Mat, blank: &[bool], samples: &[bool]) -> Result<Vec<f64>> {
    check_len(blank.len(), x.nrows(), "blank mask")?;
    check_len(samples.len(), x.nrows(), "sample mask")?;
    let nb = blank.iter().filter(|&&b| b).count();
    if nb == 0 {
        return Err(ChemoError::Param("no blank rows".into()));
    }
    Ok((0..x.ncols())
        .map(|j| {
            let col = x.col(j);
            let s = median(&observed(col, samples));
            let b = observed(col, blank).iter().sum::<f64>() / nb as f64;
            if s.is_nan() {
                f64::NAN
            } else if b <= 0.0 {
                f64::INFINITY
            } else {
                s / b
            }
        })
        .collect())
}

/// Features whose [`blank_ratio`] is at least `min_ratio` (3 or 5 are
/// common). Returns the indices of the kept columns.
pub fn filter_blank(x: &Mat, blank: &[bool], samples: &[bool], min_ratio: f64) -> Result<Vec<usize>> {
    let r = blank_ratio(x, blank, samples)?;
    Ok((0..x.ncols()).filter(|&j| r[j] >= min_ratio).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowess_reproduces_a_line() {
        let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let y: Vec<f64> = x.iter().map(|v| 2.0 + 0.5 * v).collect();
        let f = lowess(&x, &y, 0.5, 3).unwrap();
        for (a, b) in f.iter().zip(&y) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn lowess_downweights_an_outlier() {
        // R: lowess(0:29, y, f = 0.5, iter = 3, delta = 0)$y[16] = 8.36339
        let x: Vec<f64> = (0..30).map(|i| i as f64).collect();
        let mut y: Vec<f64> = x.iter().map(|v| 1.0 + 0.1 * v).collect();
        y[15] = 50.0;
        let f = lowess(&x, &y, 0.5, 3).unwrap();
        assert!((f[15] - 8.36339).abs() < 1e-5, "{}", f[15]);
    }

    #[test]
    fn interpolation_is_flat_outside() {
        let xs = [1.0, 3.0];
        let ys = [10.0, 20.0];
        assert_eq!(interpolate(&xs, &ys, 0.0), 10.0);
        assert_eq!(interpolate(&xs, &ys, 2.0), 15.0);
        assert_eq!(interpolate(&xs, &ys, 9.0), 20.0);
    }
}
