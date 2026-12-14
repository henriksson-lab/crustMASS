//! Peak-group candidate selection: fragment XICs on the scan grid of the
//! precursor's isolation window, smoothed with a Gaussian kernel and scored
//! by a weighted log dot product with the predicted intensities. Ported in
//! design from alphadia-search-rs `peak_group_selection` (Apache-2.0,
//! MannLabs).

use crate::run::{ImRange, ScanSet};

/// A normalised Gaussian kernel on the scan grid.
#[derive(Debug, Clone)]
pub struct Kernel {
    pub weights: Vec<f32>,
}

impl Kernel {
    /// `fwhm` and `cycle` in seconds; `size` is rounded up to even, as in
    /// alphadia-search-rs (taps `-size/2 .. size/2 - 1`).
    pub fn gaussian(fwhm: f32, cycle: f32, size: usize) -> Self {
        let size = size.div_ceil(2) * 2;
        let sigma = fwhm / 2.3548 / cycle;
        let half = (size / 2) as i32;
        let mut weights: Vec<f32> = (-half..half).map(|x| (-0.5 * (x as f32).powi(2) / sigma.powi(2)).exp()).collect();
        let sum: f32 = weights.iter().sum();
        weights.iter_mut().for_each(|w| *w /= sum);
        Self { weights }
    }

    /// Convolve a row, with the signal treated as zero outside it; output
    /// has the input's length.
    pub fn convolve(&self, x: &[f32]) -> Vec<f32> {
        let half = (self.weights.len() / 2) as isize;
        let n = x.len() as isize;
        (0..n)
            .map(|i| {
                let mut acc = 0.0;
                for (k, w) in self.weights.iter().enumerate() {
                    let j = i + k as isize - half;
                    if j >= 0 && j < n {
                        acc += w * x[j as usize];
                    }
                }
                acc
            })
            .collect()
    }
}

/// Fragment XICs: `xic[f][s]` is the summed intensity within `ppm` of
/// fragment `f` in scan `range.start + s`.
pub fn dense_xic(scans: &ScanSet, range: std::ops::Range<usize>, fragments: &[f32], ppm: f32, im: ImRange) -> Vec<Vec<f32>> {
    fragments
        .iter()
        .map(|&mz| {
            let tol = mz * ppm * 1e-6;
            range.clone().map(|s| scans.intensity_at_im(s, mz, tol, im)).collect()
        })
        .collect()
}

/// `sum_f w_f ln(1 + x[f][s])` for each scan `s`.
pub fn log_dot(xic: &[Vec<f32>], weights: &[f32]) -> Vec<f32> {
    let n = xic.first().map(|r| r.len()).unwrap_or(0);
    let mut out = vec![0f32; n];
    for (row, w) in xic.iter().zip(weights) {
        for (o, x) in out.iter_mut().zip(row) {
            *o += w * x.ln_1p();
        }
    }
    out
}

/// Local maxima (strictly above both neighbours), best first.
pub fn local_maxima(score: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (1..score.len().saturating_sub(1)).filter(|&i| score[i - 1] < score[i] && score[i] > score[i + 1]).collect();
    idx.sort_by(|a, b| score[*b].total_cmp(&score[*a]));
    idx
}

/// The first `count` maxima that are separate peaks: between a maximum and
/// each better accepted one the score falls by at least `min_prominence`.
pub fn separate_peaks(score: &[f32], maxima: &[usize], min_prominence: f32, count: usize) -> Vec<usize> {
    let mut peaks: Vec<usize> = Vec::new();
    for &i in maxima {
        if peaks.len() == count {
            break;
        }
        let limit = score[i] - min_prominence;
        if peaks.iter().all(|&b| (i.min(b) + 1..i.max(b)).any(|k| score[k] <= limit)) {
            peaks.push(i);
        }
    }
    peaks
}

#[derive(Debug, Clone)]
pub struct SelectionParams {
    pub fwhm: f32,
    pub kernel_size: usize,
    pub ppm: f32,
    /// Half width of the retention time window around the prediction, s.
    pub rt_tolerance: f32,
    pub candidates: usize,
    pub min_prominence: f32,
}

impl Default for SelectionParams {
    /// The defaults of alphadia-search-rs.
    fn default() -> Self {
        Self { fwhm: 3.0, kernel_size: 20, ppm: 7.0, rt_tolerance: 200.0, candidates: 3, min_prominence: 2.0 }
    }
}

/// A peak-group candidate: scan indices of the window's scan set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub rank: u8,
    pub score: f32,
    pub apex: usize,
    /// Apex ion mobility (1/K0), for data with mobility.
    pub im: Option<f32>,
}

/// Candidates of one precursor in one window.
pub fn select(scans: &ScanSet, rt: f32, fragments: &[f32], weights: &[f32], p: &SelectionParams, cycle: f32, im: ImRange) -> Vec<Candidate> {
    let range = scans.rt_range(rt - p.rt_tolerance, rt + p.rt_tolerance);
    if range.len() < 3 {
        return Vec::new();
    }
    let kernel = Kernel::gaussian(p.fwhm, cycle, p.kernel_size);
    let xic: Vec<Vec<f32>> = dense_xic(scans, range.clone(), fragments, p.ppm, im).iter().map(|r| kernel.convolve(r)).collect();
    let score = log_dot(&xic, weights);
    let maxima = local_maxima(&score);
    separate_peaks(&score, &maxima, p.min_prominence, p.candidates)
        .into_iter()
        .enumerate()
        .map(|(rank, i)| Candidate { rank: rank as u8, score: score[i], apex: range.start + i, im: None })
        .collect()
}

/// Mobility bin width (1/K0) of the selection grid.
pub const IM_BIN: f32 = 0.004;

/// A normalised Gaussian truncated at 3 sigma; `sigma` in grid steps.
fn gaussian_taps(sigma: f32) -> Vec<f32> {
    let half = (3.0 * sigma).ceil().max(1.0) as i32;
    let mut w: Vec<f32> = (-half..=half).map(|x| (-0.5 * (x as f32 / sigma).powi(2)).exp()).collect();
    let s: f32 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= s);
    w
}

/// Candidates of one precursor in one window of data with ion mobility:
/// peak detection in retention time and mobility together. Each fragment's
/// intensities are binned on a grid of scans by `IM_BIN` mobility bins over
/// `im`, smoothed with separable Gaussians (retention time `p.fwhm`,
/// mobility `im_fwhm`), and scored per cell by the weighted log dot
/// product. Candidates are the best local maxima in both dimensions, at
/// least a peak width apart in one of them.
#[allow(clippy::too_many_arguments)]
pub fn select_2d(scans: &ScanSet, rt: f32, fragments: &[f32], weights: &[f32], p: &SelectionParams, cycle: f32, im: (f32, f32), im_fwhm: f32) -> Vec<Candidate> {
    let range = scans.rt_range(rt - p.rt_tolerance, rt + p.rt_tolerance);
    let ns = range.len();
    if ns < 3 {
        return Vec::new();
    }
    let (lo, hi) = im;
    let nb = (((hi - lo) / IM_BIN).ceil() as usize).max(1);
    let kr = gaussian_taps(p.fwhm / 2.3548 / cycle);
    let km = gaussian_taps(im_fwhm / 2.3548 / IM_BIN);
    let (hr, hm) = ((kr.len() / 2) as isize, (km.len() / 2) as isize);
    let mut score = vec![0f32; ns * nb];
    let mut grid = vec![0f32; ns * nb];
    let mut tmp = vec![0f32; ns * nb];
    // mobility columns and scan rows holding points, so that the smoothing
    // passes skip empty ones (exact: they contribute nothing)
    let mut col_used = vec![false; nb];
    let mut row_used = vec![false; ns];
    for (&mz, &w) in fragments.iter().zip(weights) {
        let tol = mz * p.ppm * 1e-6;
        grid.iter_mut().for_each(|v| *v = 0.0);
        col_used.iter_mut().for_each(|v| *v = false);
        row_used.iter_mut().for_each(|v| *v = false);
        let mut any = false;
        for (si, s) in range.clone().enumerate() {
            let end = scans.offsets[s + 1] as usize;
            let mut k = scans.lower(s, mz - tol);
            while k < end && scans.mz[k] <= mz + tol {
                let m = scans.mobility[k];
                if m >= lo && m < hi {
                    let b = (((m - lo) / IM_BIN) as usize).min(nb - 1);
                    grid[si * nb + b] += scans.intensity[k];
                    col_used[b] = true;
                    row_used[si] = true;
                    any = true;
                }
                k += 1;
            }
        }
        if !any {
            continue;
        }
        // smooth along retention time (columns with points), then along
        // mobility (rows within the retention time kernel of a point)
        tmp.iter_mut().for_each(|v| *v = 0.0);
        for b in (0..nb).filter(|&b| col_used[b]) {
            for si in 0..ns as isize {
                let mut acc = 0.0;
                for (t, kw) in kr.iter().enumerate() {
                    let j = si + t as isize - hr;
                    if j >= 0 && j < ns as isize {
                        acc += kw * grid[j as usize * nb + b];
                    }
                }
                tmp[si as usize * nb + b] = acc;
            }
        }
        let mut near = vec![false; ns];
        for si in (0..ns).filter(|&si| row_used[si]) {
            let (a, z) = ((si as isize - hr).max(0) as usize, ((si as isize + hr) as usize).min(ns - 1));
            near[a..=z].iter_mut().for_each(|v| *v = true);
        }
        for si in (0..ns).filter(|&si| near[si]) {
            for b in 0..nb as isize {
                let mut acc = 0.0;
                for (t, kw) in km.iter().enumerate() {
                    let j = b + t as isize - hm;
                    if j >= 0 && j < nb as isize {
                        acc += kw * tmp[si * nb + j as usize];
                    }
                }
                if acc > 0.0 {
                    score[si * nb + b as usize] += w * acc.ln_1p();
                }
            }
        }
    }
    // local maxima over the 8 neighbours (ties broken towards lower index)
    let at = |si: isize, b: isize| -> f32 {
        if si < 0 || b < 0 || si >= ns as isize || b >= nb as isize {
            f32::NEG_INFINITY
        } else {
            score[si as usize * nb + b as usize]
        }
    };
    let mut maxima: Vec<(usize, usize)> = Vec::new();
    for si in 0..ns as isize {
        for b in 0..nb as isize {
            let v = at(si, b);
            if v <= 0.0 {
                continue;
            }
            let mut ok = true;
            'n: for ds in -1..=1isize {
                for db in -1..=1isize {
                    if ds == 0 && db == 0 {
                        continue;
                    }
                    let u = at(si + ds, b + db);
                    let before = (ds, db) < (0, 0);
                    if u > v || (before && u == v) {
                        ok = false;
                        break 'n;
                    }
                }
            }
            if ok {
                maxima.push((si as usize, b as usize));
            }
        }
    }
    maxima.sort_by(|a, b| score[b.0 * nb + b.1].total_cmp(&score[a.0 * nb + a.1]));
    // separate peaks: farther than a peak width from every better one in
    // retention time or in mobility
    let (sep_s, sep_b) = ((p.fwhm / cycle).ceil() as usize, (im_fwhm / IM_BIN).ceil() as usize);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for m in maxima {
        if out.len() == p.candidates {
            break;
        }
        if out.iter().all(|o| o.0.abs_diff(m.0) > sep_s || o.1.abs_diff(m.1) > sep_b) {
            out.push(m);
        }
    }
    out.into_iter()
        .enumerate()
        .map(|(rank, (si, b))| Candidate { rank: rank as u8, score: score[si * nb + b], apex: range.start + si, im: Some(lo + (b as f32 + 0.5) * IM_BIN) })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_and_peaks() {
        let k = Kernel::gaussian(3.0, 1.0, 5);
        assert_eq!(k.weights.len(), 6);
        assert!((k.weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let y = k.convolve(&[0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]);
        assert_eq!(local_maxima(&y), vec![3]);

        // two peaks separated by a valley, and a shoulder without one
        let s = [0.0, 5.0, 1.0, 4.0, 3.9, 3.95, 0.0];
        let m = local_maxima(&s);
        assert_eq!(m, vec![1, 3, 5]);
        assert_eq!(separate_peaks(&s, &m, 2.0, 3), vec![1, 3]);
    }

    #[test]
    fn select_2d_separates_by_mobility() {
        // two co-eluting precursors with the same fragments, at mobility
        // 0.85 and 0.95, plus a scan grid of 0.5 s
        let mut set = ScanSet::default();
        let frags = [500.0f32, 600.0, 700.0];
        for s in 0..60 {
            let t = s as f32 * 0.5;
            let a = (-0.5 * ((t - 15.0) / 1.5f32).powi(2)).exp();
            let mut peaks = Vec::new();
            let mut ims = Vec::new();
            for (im, scale) in [(0.85f32, 1000.0f32), (0.95, 400.0)] {
                for d in -3..=3 {
                    let m = im + d as f32 * 0.003;
                    let v = scale * a * (-0.5 * (d as f32 * 0.003 / 0.008).powi(2)).exp();
                    for f in frags {
                        peaks.push((f, v));
                        ims.push(m);
                    }
                }
            }
            set.push(t, &mut peaks, &ims);
        }
        let p = SelectionParams { fwhm: 3.0, rt_tolerance: 20.0, ppm: 10.0, ..Default::default() };
        let c = select_2d(&set, 15.0, &frags, &[1.0, 1.0, 1.0], &p, 0.5, (0.8, 1.0), 0.02);
        assert_eq!(c.len(), 2, "{c:?}");
        assert!((c[0].im.unwrap() - 0.85).abs() < 0.006 && (c[1].im.unwrap() - 0.95).abs() < 0.006, "{c:?}");
        assert_eq!(c[0].apex, 30);
        assert_eq!(c[1].apex, 30);
    }
}
