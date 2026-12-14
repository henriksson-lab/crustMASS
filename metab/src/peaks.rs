//! Chromatographic peak detection within a mass trace: Gaussian smoothing,
//! local maxima, splitting at deep valleys, and peak measures (apex, area,
//! FWHM, signal-to-noise).

use crate::run::Ms1;
use crate::traces::MassTrace;

#[derive(Debug, Clone)]
pub struct PeakParams {
    /// Expected chromatographic FWHM, seconds; sets the smoothing width.
    pub fwhm: f32,
    /// Two maxima are separate peaks when the smoothed valley between them
    /// is at most this fraction of the lower maximum.
    pub valley_ratio: f32,
    /// Minimum centroids within a peak.
    pub min_points: usize,
    /// Minimum height over the noise level.
    pub min_snr: f32,
    /// Peak bounds stop where the smoothed signal falls below this fraction
    /// of the apex.
    pub edge_ratio: f32,
}

impl Default for PeakParams {
    fn default() -> Self {
        Self {
            fwhm: 5.0,
            valley_ratio: 0.5,
            min_points: 4,
            min_snr: 3.0,
            edge_ratio: 0.02,
        }
    }
}

/// A chromatographic peak of one mass trace.
#[derive(Debug, Clone)]
pub struct Peak {
    /// Index of the trace.
    pub trace: usize,
    /// Intensity-weighted mean m/z of the centroids within the peak.
    pub mz: f64,
    /// Intensity-weighted standard deviation of the m/z, ppm.
    pub mz_sd_ppm: f32,
    /// Apex retention time, seconds (quadratic fit to the smoothed apex).
    pub rt: f32,
    pub rt_start: f32,
    pub rt_end: f32,
    pub fwhm: f32,
    /// Highest raw intensity.
    pub height: f32,
    /// Trapezoidal area over retention time (seconds) of the raw signal.
    pub area: f32,
    pub snr: f32,
    pub n_points: usize,
    /// First MS1 scan of the peak.
    pub first_scan: usize,
    /// Smoothed intensity per scan from `first_scan`.
    pub profile: Vec<f32>,
}

impl Peak {
    pub fn last_scan(&self) -> usize {
        self.first_scan + self.profile.len() - 1
    }
}

/// Gaussian smoothing with standard deviation `sigma` (in samples).
pub fn smooth(y: &[f32], sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 || y.len() < 3 {
        return y.to_vec();
    }
    let h = (2.5 * sigma).ceil().max(1.0) as isize;
    let w: Vec<f32> = (-h..=h).map(|k| (-(k as f32 / sigma).powi(2) / 2.0).exp()).collect();
    let n = y.len() as isize;
    (0..n)
        .map(|i| {
            let (mut s, mut ws) = (0f32, 0f32);
            for k in -h..=h {
                let j = i + k;
                if j >= 0 && j < n {
                    let wk = w[(k + h) as usize];
                    s += wk * y[j as usize];
                    ws += wk;
                }
            }
            s / ws
        })
        .collect()
}

/// Gaps (intensity 0 between centroids) filled by linear interpolation.
fn fill_gaps(y: &[f32]) -> Vec<f32> {
    let mut out = y.to_vec();
    let mut last: Option<usize> = None;
    for i in 0..y.len() {
        if y[i] > 0.0 {
            if let Some(l) = last {
                for (j, o) in out.iter_mut().enumerate().take(i).skip(l + 1) {
                    let f = (j - l) as f32 / (i - l) as f32;
                    *o = y[l] * (1.0 - f) + y[i] * f;
                }
            }
            last = Some(i);
        }
    }
    out
}

/// Peaks of one trace. `rt` holds the MS1 retention times; `noise` is the
/// run's noise level.
pub fn detect(trace_index: usize, t: &MassTrace, rt: &[f32], noise: f32, p: &PeakParams) -> Vec<Peak> {
    let n = t.intensity.len();
    let rts = &rt[t.first_scan..t.first_scan + n];
    let dt = if n > 1 { (rts[n - 1] - rts[0]) / (n - 1) as f32 } else { 1.0 };
    let sigma = p.fwhm / 2.355 / dt.max(1e-3) / 2.0;
    let raw = fill_gaps(&t.intensity);
    let sm = smooth(&raw, sigma);

    // local maxima of the smoothed signal (plateaus count once)
    let mut maxima: Vec<usize> = Vec::new();
    for i in 0..n {
        let left = i == 0 || sm[i] > sm[i - 1];
        let right = i + 1 == n || sm[i] >= sm[i + 1];
        if left && right && sm[i] > 0.0 {
            maxima.push(i);
        }
    }
    // merge neighbouring maxima separated by a shallow valley: repeatedly,
    // the pair with the shallowest relative valley
    loop {
        let mut best: Option<(usize, f32)> = None;
        for w in 0..maxima.len().saturating_sub(1) {
            let (a, b) = (maxima[w], maxima[w + 1]);
            let valley = sm[a..=b].iter().copied().fold(f32::INFINITY, f32::min);
            let r = valley / sm[a].min(sm[b]);
            if r > p.valley_ratio && best.is_none_or(|x| r > x.1) {
                best = Some((w, r));
            }
        }
        let Some((w, _)) = best else { break };
        let drop = if sm[maxima[w]] >= sm[maxima[w + 1]] { w + 1 } else { w };
        maxima.remove(drop);
    }

    let mut out = Vec::new();
    for (w, &apex) in maxima.iter().enumerate() {
        // bounds: the valley to each neighbouring maximum, or the trace end
        let lo_lim = if w > 0 { argmin(&sm, maxima[w - 1], apex) } else { 0 };
        let hi_lim = if w + 1 < maxima.len() { argmin(&sm, apex, maxima[w + 1]) } else { n - 1 };
        let edge = sm[apex] * p.edge_ratio;
        let mut lo = apex;
        while lo > lo_lim && sm[lo - 1] > edge {
            lo -= 1;
        }
        let mut hi = apex;
        while hi < hi_lim && sm[hi + 1] > edge {
            hi += 1;
        }
        let n_points = (lo..=hi).filter(|&i| t.intensity[i] > 0.0).count();
        if n_points < p.min_points {
            continue;
        }
        let height = (lo..=hi).map(|i| t.intensity[i]).fold(0f32, f32::max);
        let snr = if noise > 0.0 { height / noise } else { f32::INFINITY };
        if snr < p.min_snr {
            continue;
        }
        let mut area = 0f32;
        for i in lo..hi {
            area += (raw[i] + raw[i + 1]) * 0.5 * (rts[i + 1] - rts[i]);
        }
        // weighted m/z and its spread
        let (mut wm, mut w2, mut ws) = (0f64, 0f64, 0f64);
        for i in lo..=hi {
            if t.intensity[i] > 0.0 {
                let wi = t.intensity[i] as f64;
                wm += wi * t.mz[i];
                w2 += wi * t.mz[i] * t.mz[i];
                ws += wi;
            }
        }
        let mz = wm / ws;
        let sd = ((w2 / ws - mz * mz).max(0.0)).sqrt();
        // apex by a parabola through the smoothed maximum
        let apex_rt = if apex > lo && apex < hi {
            let (a, b, c) = (sm[apex - 1], sm[apex], sm[apex + 1]);
            let den = a - 2.0 * b + c;
            let off = if den.abs() > 0.0 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
            let (i, f) = if off >= 0.0 { (apex, off) } else { (apex - 1, 1.0 + off) };
            rts[i] + f * (rts[i + 1] - rts[i])
        } else {
            rts[apex]
        };
        out.push(Peak {
            trace: trace_index,
            mz,
            mz_sd_ppm: (sd / mz * 1e6) as f32,
            rt: apex_rt,
            rt_start: rts[lo],
            rt_end: rts[hi],
            fwhm: fwhm(&sm[lo..=hi], &rts[lo..=hi], apex - lo),
            height,
            area,
            snr,
            n_points,
            first_scan: t.first_scan + lo,
            profile: sm[lo..=hi].to_vec(),
        });
    }
    out
}

fn argmin(y: &[f32], a: usize, b: usize) -> usize {
    (a..=b).min_by(|&i, &j| y[i].total_cmp(&y[j])).unwrap()
}

/// Full width at half maximum, by linear interpolation of the half-height
/// crossings around `apex`; a side without a crossing ends at the bound.
fn fwhm(y: &[f32], rt: &[f32], apex: usize) -> f32 {
    let half = y[apex] / 2.0;
    let mut l = rt[0];
    for i in (0..apex).rev() {
        if y[i] <= half {
            let f = (half - y[i]) / (y[i + 1] - y[i]);
            l = rt[i] + f * (rt[i + 1] - rt[i]);
            break;
        }
    }
    let mut r = rt[rt.len() - 1];
    for i in apex + 1..y.len() {
        if y[i] <= half {
            let f = (y[i - 1] - half) / (y[i - 1] - y[i]);
            r = rt[i - 1] + f * (rt[i] - rt[i - 1]);
            break;
        }
    }
    r - l
}

/// All peaks of all traces.
pub fn detect_all(traces: &[MassTrace], ms1: &Ms1, noise: f32, p: &PeakParams) -> Vec<Peak> {
    use rayon::prelude::*;
    traces.par_iter().enumerate().flat_map_iter(|(k, t)| detect(k, t, &ms1.rt, noise, p)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(y: Vec<f32>) -> MassTrace {
        MassTrace {
            first_scan: 0,
            mz: y.iter().map(|&v| if v > 0.0 { 150.0 } else { f64::NAN }).collect(),
            intensity: y,
            centroid_mz: 150.0,
        }
    }

    #[test]
    fn gaussian_measures() {
        // sigma 2 s, scans every 0.5 s: FWHM 4.71 s, area sqrt(2 pi) 2 1e6
        let rt: Vec<f32> = (0..80).map(|i| i as f32 * 0.5).collect();
        let y: Vec<f32> = rt.iter().map(|&t| 1e6 * (-((t - 20.2) / 2.0).powi(2) / 2.0).exp()).collect();
        let pk = detect(
            0,
            &trace(y),
            &rt,
            1e3,
            &PeakParams {
                fwhm: 2.0,
                ..Default::default()
            },
        );
        assert_eq!(pk.len(), 1);
        let p = &pk[0];
        assert!((p.rt - 20.2).abs() < 0.1, "{}", p.rt);
        assert!((p.fwhm - 4.71).abs() < 0.3, "{}", p.fwhm);
        assert!((p.area / 5.013e6 - 1.0).abs() < 0.02, "{}", p.area);
    }

    #[test]
    fn splits_two_peaks() {
        let rt: Vec<f32> = (0..120).map(|i| i as f32 * 0.5).collect();
        let g = |t: f32, c: f32, h: f32| h * (-((t - c) / 2.0).powi(2) / 2.0).exp();
        let y: Vec<f32> = rt.iter().map(|&t| g(t, 20.0, 1e6) + g(t, 35.0, 4e5)).collect();
        let pk = detect(
            0,
            &trace(y),
            &rt,
            1e3,
            &PeakParams {
                fwhm: 2.0,
                ..Default::default()
            },
        );
        assert_eq!(pk.len(), 2);
        assert!((pk[0].rt - 20.0).abs() < 0.2 && (pk[1].rt - 35.0).abs() < 0.2);
        assert!(pk[0].rt_end <= pk[1].rt_start);
    }

    #[test]
    fn merges_shoulder() {
        let rt: Vec<f32> = (0..120).map(|i| i as f32 * 0.5).collect();
        let g = |t: f32, c: f32, h: f32| h * (-((t - c) / 3.0).powi(2) / 2.0).exp();
        let y: Vec<f32> = rt.iter().map(|&t| g(t, 25.0, 1e6) + g(t, 31.0, 5e5)).collect();
        let pk = detect(
            0,
            &trace(y),
            &rt,
            1e3,
            &PeakParams {
                fwhm: 2.0,
                ..Default::default()
            },
        );
        assert_eq!(pk.len(), 1);
    }
}
