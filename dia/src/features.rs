//! Peak-group features of a candidate.

use crate::chem::ISOTOPE_SPACING;
use crate::run::{ImRange, ScanSet};
use crate::search::dense_xic;

/// Names of the features, in the order of [`Features::values`].
pub const NAMES: &[&str] = &[
    "selection_score",
    "delta_selection_score",
    "fraction_observed",
    "observed_predicted_fraction",
    "correlation",
    "top6_correlation",
    "fraction_correlated",
    "cosine",
    "log_spectral_correlation",
    "log_intensity",
    "rt_deviation",
    "fragment_ppm",
    "ms1_log_intensity",
    "ms1_ppm",
    "ms1_correlation",
    "ms1_isotope_ratio",
    "ms1_fraction",
    "fraction_persistent",
    "summed_log_correlation",
    "im_deviation",
    "im_spread",
    "charge",
    "length",
    "rank",
    "rt",
    "explained_fraction",
];

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Features {
    pub values: Vec<f32>,
    /// Observed apex retention time, s.
    pub rt: f32,
    /// Summed fragment intensity over the peak (a first quantity).
    pub quantity: f32,
    /// Mass errors (ppm) of fragments matched at the apex, for calibration.
    pub fragment_errors: Vec<f32>,
    /// Signed mass error (ppm) of the precursor M0 at the apex, if found.
    pub ms1_error: Option<f32>,
    /// Intensity-weighted mobility of the fragments matched at the apex
    /// (timsTOF), for calibration.
    pub mobility: Option<f32>,
}

#[derive(Clone, Copy)]
pub struct Context<'a> {
    pub ms2: &'a ScanSet,
    pub ms1: &'a ScanSet,
    pub ppm: f32,
    pub ms1_ppm: f32,
    /// Fragment and MS1 m/z offsets (ppm) found by calibration, subtracted
    /// before matching.
    pub fragment_offset: f32,
    pub ms1_offset: f32,
    /// Scans on each side of the apex taken as the peak.
    pub peak_length: usize,
    /// Keep the fragment mass errors (for calibration).
    pub collect_errors: bool,
    /// Mobility range of the lookups (timsTOF), and the expected mobility.
    pub im: ImRange,
    pub expected_im: Option<f32>,
}

fn pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f32;
    if a.len() < 3 {
        return 0.0;
    }
    let (ma, mb) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (x - ma, y - mb);
        sab += dx * dy;
        saa += dx * dx;
        sbb += dy * dy;
    }
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa * sbb).sqrt()
    }
}

/// The closest peak to `mz` within `tol` in scan `i`: (m/z, intensity).
fn closest(scans: &ScanSet, i: usize, mz: f32, tol: f32, im: ImRange) -> Option<(f32, f32)> {
    closest_im(scans, i, mz, tol, im).map(|x| (x.0, x.1))
}

/// The peak nearest `mz` within `tol` in scan `i`: (m/z, intensity,
/// mobility). For data with mobility, the points in the mobility range
/// within `tol` (the TOF bins of a peak) are combined: intensity-weighted
/// m/z and mobility, summed intensity.
fn closest_im(scans: &ScanSet, i: usize, mz: f32, tol: f32, im: ImRange) -> Option<(f32, f32, Option<f32>)> {
    let end = scans.offsets[i + 1] as usize;
    let mut k = scans.lower(i, mz - tol);
    if scans.has_mobility() {
        let (lo, hi) = im.unwrap_or((f32::MIN, f32::MAX));
        let (mut wm, mut wi, mut wim) = (0f64, 0f64, 0f64);
        while k < end && scans.mz[k] <= mz + tol {
            let m = scans.mobility[k];
            if m >= lo && m <= hi {
                let v = scans.intensity[k] as f64;
                wm += scans.mz[k] as f64 * v;
                wim += m as f64 * v;
                wi += v;
            }
            k += 1;
        }
        return (wi > 0.0).then(|| ((wm / wi) as f32, wi as f32, Some((wim / wi) as f32)));
    }
    let mut best: Option<(f32, f32, Option<f32>)> = None;
    while k < end && scans.mz[k] <= mz + tol {
        if best.map_or(true, |b| (scans.mz[k] - mz).abs() < (b.0 - mz).abs()) {
            best = Some((scans.mz[k], scans.intensity[k], None));
        }
        k += 1;
    }
    best
}

/// Features of a candidate with apex at scan `apex` of the window.
#[allow(clippy::too_many_arguments)]
pub fn compute(
    c: &Context,
    apex: usize,
    selection_score: f32,
    next_score: f32,
    rank: u8,
    precursor_mz: f64,
    charge: u8,
    length: usize,
    frag_mz: &[f32],
    frag_int: &[f32],
    predicted_rt: f32,
) -> Features {
    let lo = apex.saturating_sub(c.peak_length);
    let hi = (apex + c.peak_length + 1).min(c.ms2.len());
    let shift = |mz: f32, off: f32| mz * (1.0 + off * 1e-6);
    let frags: Vec<f32> = frag_mz.iter().map(|m| shift(*m, c.fragment_offset)).collect();
    let xic = dense_xic(c.ms2, lo..hi, &frags, c.ppm, c.im);
    let a = apex - lo;
    let total: Vec<f32> = (0..hi - lo).map(|s| xic.iter().map(|r| r[s]).sum()).collect();

    let wsum: f32 = frag_int.iter().sum::<f32>().max(1e-12);
    let observed = xic.iter().filter(|r| r[a] > 0.0).count() as f32 / xic.len().max(1) as f32;
    let corrs: Vec<f32> = xic.iter().map(|r| pearson(r, &total)).collect();
    let correlation = corrs.iter().zip(frag_int).map(|(c, w)| w * c).sum::<f32>() / wsum;
    let top6 = corrs.iter().take(6).sum::<f32>() / corrs.len().clamp(1, 6) as f32;
    let fraction_correlated = corrs.iter().filter(|c| **c > 0.75).count() as f32 / corrs.len().max(1) as f32;
    let observed_predicted = xic.iter().zip(frag_int).filter(|(r, _)| r[a] > 0.0).map(|(_, w)| w).sum::<f32>() / wsum;
    let log_obs: Vec<f32> = xic.iter().map(|r| r[a].ln_1p()).collect();
    let log_pred: Vec<f32> = frag_int.iter().map(|x| x.max(1e-4).ln()).collect();
    let log_spectral_correlation = pearson(&log_obs, &log_pred);
    // cosine of square-rooted intensities around the apex
    let apex_obs: Vec<f32> = xic.iter().map(|r| r[a.saturating_sub(1)..(a + 2).min(r.len())].iter().sum::<f32>().sqrt()).collect();
    let pred: Vec<f32> = frag_int.iter().map(|x| x.sqrt()).collect();
    let dot: f32 = apex_obs.iter().zip(&pred).map(|(x, y)| x * y).sum();
    let no = apex_obs.iter().map(|x| x * x).sum::<f32>().sqrt();
    let np = pred.iter().map(|x| x * x).sum::<f32>().sqrt();
    let cosine = if no > 0.0 && np > 0.0 { dot / (no * np) } else { 0.0 };
    // quantity: the summed XICs of the (up to 6) fragments that best
    // correlate with the total, which leaves out interfered fragments
    let mut by_corr: Vec<usize> = (0..xic.len()).collect();
    by_corr.sort_by(|a, b| corrs[*b].total_cmp(&corrs[*a]));
    let quant_frags: Vec<usize> = by_corr.iter().copied().filter(|&k| corrs[k] > 0.5).take(6).collect();
    let quant_frags = if quant_frags.len() >= 2 { quant_frags } else { by_corr.iter().copied().take(3).collect() };
    // each fragment's trace less its baseline (the smaller of its two end
    // values), so that background does not inflate low quantities
    let quantity: f32 = quant_frags
        .iter()
        .map(|&k| {
            let r = &xic[k];
            let base = r.first().copied().unwrap_or(0.0).min(r.last().copied().unwrap_or(0.0));
            r.iter().map(|v| (v - base).max(0.0)).sum::<f32>()
        })
        .sum();
    // over the apex +- 2 scans: fragments seen in at least 3 scans, and the
    // log spectrum correlation of the summed intensities
    let (n_lo, n_hi) = (a.saturating_sub(2), (a + 3).min(hi - lo));
    let persistent = xic.iter().filter(|r| r[n_lo..n_hi].iter().filter(|v| **v > 0.0).count() >= 3).count() as f32 / xic.len().max(1) as f32;
    let summed_log: Vec<f32> = xic.iter().map(|r| r[n_lo..n_hi].iter().sum::<f32>().ln_1p()).collect();
    let summed_log_correlation = pearson(&summed_log, &log_pred);

    let mut fragment_errors = Vec::new();
    let mut wppm = 0.0;
    let mut wt = 0.0;
    let (mut wim, mut wimt) = (0f32, 0f32);
    let mut frag_ims: Vec<(f32, f32)> = Vec::new();
    for (k, &mz) in frag_mz.iter().enumerate() {
        let target = shift(mz, c.fragment_offset);
        if let Some((m, int, im)) = closest_im(c.ms2, apex, target, target * c.ppm * 1e-6, c.im) {
            if let Some(im) = im {
                wim += im * int;
                wimt += int;
                frag_ims.push((im, int));
            }
            let e = (m - mz) / mz * 1e6;
            if c.collect_errors {
                fragment_errors.push(e);
            }
            wppm += frag_int[k] * int.ln_1p() * (e - c.fragment_offset).abs();
            wt += frag_int[k] * int.ln_1p();
        }
    }
    let fragment_ppm = if wt > 0.0 { wppm / wt } else { c.ppm };
    let mobility = (wimt > 0.0).then(|| wim / wimt);
    // spread of the fragments' mobilities at the apex: fragments of one
    // precursor share its mobility, noise matches scatter over the range
    let im_spread = match (mobility, c.im) {
        (Some(m), _) if frag_ims.len() >= 2 => (frag_ims.iter().map(|(x, w)| w * (x - m).powi(2)).sum::<f32>() / wimt).sqrt(),
        (_, Some((lo, hi))) => (hi - lo) / 2.0,
        _ => 0.0,
    };
    let im_deviation = match (mobility, c.expected_im) {
        (Some(o), Some(e)) => (o - e).abs(),
        (None, Some(_)) => c.im.map_or(0.0, |(lo, hi)| (hi - lo) / 2.0),
        _ => 0.0,
    };

    // MS1: M0 and M1 of the precursor around the apex time
    let rt = c.ms2.rt[apex];
    let (rt_lo, rt_hi) = (c.ms2.rt[lo], c.ms2.rt[hi - 1]);
    let ms1_range = c.ms1.rt_range(rt_lo, rt_hi);
    let m0 = shift(precursor_mz as f32, c.ms1_offset);
    let m1 = shift((precursor_mz + ISOTOPE_SPACING / charge as f64) as f32, c.ms1_offset);
    let (mut ms1_int, mut ms1_err, mut iso) = (0.0f32, c.ms1_ppm, 0.0f32);
    let mut ms1_error = None;
    let mut m0_xic = Vec::new();
    let mut frag_at_ms1 = Vec::new();
    for s in ms1_range.clone() {
        let v = c.ms1.intensity_at_im(s, m0, m0 * c.ms1_ppm * 1e-6, c.im);
        m0_xic.push(v);
        // fragment total at the nearest MS2 scan of the window
        let t = c.ms1.rt[s];
        let j = c.ms2.rt.partition_point(|x| *x < t).clamp(lo, hi - 1);
        frag_at_ms1.push(total[j - lo]);
    }
    let ms1_correlation = pearson(&m0_xic, &frag_at_ms1);
    // the MS1 scan of the peak with the most intense M0 (the peak range, or
    // the scan nearest the apex when the range holds no MS1 scan)
    let range: Vec<usize> = if ms1_range.is_empty() {
        if c.ms1.is_empty() { vec![] } else { vec![c.ms1.rt.partition_point(|x| *x < rt).min(c.ms1.len() - 1)] }
    } else {
        ms1_range.clone().collect()
    };
    let mut ms1_present = 0usize;
    let mut best_s: Option<(usize, f32, f32)> = None;
    for &s in &range {
        if let Some((m, int)) = closest(c.ms1, s, m0, m0 * c.ms1_ppm * 1e-6, c.im) {
            ms1_present += 1;
            if best_s.is_none_or(|b| int > b.2) {
                best_s = Some((s, m, int));
            }
        }
    }
    let ms1_fraction = if range.is_empty() { 0.0 } else { ms1_present as f32 / range.len() as f32 };
    if let Some((s, m, int)) = best_s {
        ms1_int = int;
        let e = (m - precursor_mz as f32) / precursor_mz as f32 * 1e6;
        ms1_error = Some(e);
        ms1_err = (e - c.ms1_offset).abs();
        let i1 = c.ms1.intensity_at_im(s, m1, m1 * c.ms1_ppm * 1e-6, c.im);
        iso = i1 / int;
    }
    // expected M1/M0 for peptides, roughly mass / 1800 (averagine)
    let expected_iso = (precursor_mz as f32 * charge as f32) / 1800.0;
    let ms1_isotope_ratio = -(iso - expected_iso).abs();

    Features {
        values: vec![
            selection_score,
            selection_score - next_score,
            observed,
            observed_predicted,
            correlation,
            top6,
            fraction_correlated,
            cosine,
            log_spectral_correlation,
            quantity.ln_1p(),
            (rt - predicted_rt).abs(),
            fragment_ppm,
            ms1_int.ln_1p(),
            ms1_err,
            ms1_correlation,
            ms1_isotope_ratio,
            ms1_fraction,
            persistent,
            summed_log_correlation,
            im_deviation,
            im_spread,
            charge as f32,
            length as f32,
            rank as f32,
            // where in the gradient: chance matches are denser in crowded
            // regions (e.g. early elution of short peptides)
            rt,
            // filled in after a first scoring (`pipeline::explained`)
            0.0,
        ],
        rt,
        quantity,
        fragment_errors,
        ms1_error,
        mobility,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pearson() {
        assert!((super::pearson(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-6);
        assert_eq!(super::pearson(&[1.0, 1.0, 1.0], &[2.0, 4.0, 6.0]), 0.0);
    }
}
