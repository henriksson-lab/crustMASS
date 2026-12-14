//! Per-run m/z recalibration from calibrant ions.
//!
//! Calibrants are known ions: by default common ESI background ions
//! (siloxanes, phthalates, fatty acid amides, polyethylene glycol, fatty
//! acids; Keller et al., Anal Chim Acta 627:71, 2008), or a user list such
//! as internal standards. Each calibrant takes the most intense feature
//! within `search_ppm` (and its RT window, if given). The errors must agree:
//! the median is kept only when at least `min_calibrants` of them lie within
//! `inlier_ppm` of it. With enough inliers over a wide m/z range the error
//! is fitted as a line in m/z (Theil-Sen), otherwise as a constant.

use std::io::{self, BufRead};
use std::path::Path;

use crate::features::Feature;
use crate::run::LcmsRun;

const H: f64 = 1.007_825_032;
const C: f64 = 12.0;
const N: f64 = 14.003_074_004;
const O: f64 = 15.994_914_620;
const SI: f64 = 27.976_926_535;
const NA: f64 = 22.989_769_282;
const PROTON: f64 = 1.007_276_467;
const ELECTRON: f64 = 0.000_548_580;

fn mass(c: u32, h: u32, n: u32, o: u32, si: u32) -> f64 {
    c as f64 * C + h as f64 * H + n as f64 * N + o as f64 * O + si as f64 * SI
}

/// A calibrant ion.
#[derive(Debug, Clone)]
pub struct Calibrant {
    pub name: String,
    pub mz: f64,
    /// Polarity of the ion (+1, -1).
    pub polarity: i8,
    /// Optional RT window, seconds.
    pub rt: Option<(f32, f32)>,
}

/// Common background ions of one polarity.
pub fn background(polarity: i8) -> Vec<Calibrant> {
    let mut v: Vec<(String, f64)> = Vec::new();
    if polarity >= 0 {
        let nh4 = mass(0, 4, 1, 0, 0) - ELECTRON;
        let na = NA - ELECTRON;
        // cyclic dimethylsiloxanes D3..D10, (C2H6OSi)n
        for n in 3..=10u32 {
            let m = mass(2 * n, 6 * n, 0, n, n);
            v.push((format!("D{n} siloxane [M+H]+"), m + PROTON));
            v.push((format!("D{n} siloxane [M+NH4]+"), m + nh4));
        }
        // phthalates and amides
        for (name, m) in [
            ("DEHP", mass(24, 38, 0, 4, 0)),
            ("DBP", mass(16, 22, 0, 4, 0)),
            ("DINP", mass(26, 42, 0, 4, 0)),
            ("erucamide", mass(22, 43, 1, 1, 0)),
            ("oleamide", mass(18, 35, 1, 1, 0)),
            ("palmitamide", mass(16, 33, 1, 1, 0)),
            ("stearamide", mass(18, 37, 1, 1, 0)),
        ] {
            v.push((format!("{name} [M+H]+"), m + PROTON));
            v.push((format!("{name} [M+Na]+"), m + na));
        }
        // polyethylene glycol H(C2H4O)nOH, n = 4..20
        for n in 4..=20u32 {
            let m = mass(2 * n, 4 * n + 2, 0, n + 1, 0);
            v.push((format!("PEG{n} [M+H]+"), m + PROTON));
            v.push((format!("PEG{n} [M+NH4]+"), m + nh4));
            v.push((format!("PEG{n} [M+Na]+"), m + na));
        }
    } else {
        for (name, m) in [
            ("myristic acid", mass(14, 28, 0, 2, 0)),
            ("palmitic acid", mass(16, 32, 0, 2, 0)),
            ("stearic acid", mass(18, 36, 0, 2, 0)),
            ("oleic acid", mass(18, 34, 0, 2, 0)),
            ("linoleic acid", mass(18, 32, 0, 2, 0)),
            ("arachidic acid", mass(20, 40, 0, 2, 0)),
            ("behenic acid", mass(22, 44, 0, 2, 0)),
        ] {
            v.push((format!("{name} [M-H]-"), m - PROTON));
        }
        for n in 4..=20u32 {
            let m = mass(2 * n, 4 * n + 2, 0, n + 1, 0);
            // formate adduct
            v.push((format!("PEG{n} [M+FA-H]-"), m + mass(1, 2, 0, 2, 0) - PROTON));
        }
    }
    v.into_iter().map(|(name, mz)| Calibrant { name, mz, polarity: if polarity >= 0 { 1 } else { -1 }, rt: None }).collect()
}

/// Read calibrants from a TSV with columns `mz`, optional `polarity` (+1 /
/// -1, default +1), `rt_start`, `rt_end` (seconds) and `name`; a header line
/// names the columns.
pub fn read_calibrants(path: &Path) -> io::Result<Vec<Calibrant>> {
    let f = io::BufReader::new(std::fs::File::open(path)?);
    let mut lines = f.lines();
    let header = lines.next().transpose()?.unwrap_or_default();
    let cols: Vec<String> = header.split('\t').map(|s| s.trim().to_ascii_lowercase()).collect();
    let col = |n: &str| cols.iter().position(|c| c == n);
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let mz_c = col("mz").ok_or_else(|| bad(format!("{}: no mz column", path.display())))?;
    let (pol_c, s_c, e_c, n_c) = (col("polarity"), col("rt_start"), col("rt_end"), col("name"));
    let mut out = Vec::new();
    for (k, line) in lines.enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let get = |c: Option<usize>| c.and_then(|c| f.get(c)).map(|s| s.trim()).filter(|s| !s.is_empty());
        let mz: f64 = get(Some(mz_c)).ok_or_else(|| bad(format!("line {}: no mz", k + 2)))?.parse().map_err(|e| bad(format!("line {}: {e}", k + 2)))?;
        let polarity = match get(pol_c) {
            Some(p) if p.starts_with('-') || p.eq_ignore_ascii_case("neg") || p.eq_ignore_ascii_case("negative") => -1,
            _ => 1,
        };
        let rt = match (get(s_c).and_then(|s| s.parse().ok()), get(e_c).and_then(|s| s.parse().ok())) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };
        out.push(Calibrant { name: get(n_c).unwrap_or("").to_string(), mz, polarity, rt });
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct RecalParams {
    /// Window for finding a calibrant's feature, ppm.
    pub search_ppm: f64,
    /// Calibrant errors within this distance of their median agree.
    pub inlier_ppm: f64,
    pub min_calibrants: usize,
    /// Inliers needed, and the m/z span they must cover, for a linear fit.
    pub min_linear: usize,
    pub min_linear_span: f64,
    /// Calibrant features must reach this signal-to-noise.
    pub min_snr: f32,
}

impl Default for RecalParams {
    fn default() -> Self {
        Self { search_ppm: 20.0, inlier_ppm: 3.0, min_calibrants: 3, min_linear: 10, min_linear_span: 300.0, min_snr: 10.0 }
    }
}

/// The m/z error model: error_ppm(mz) = `offset_ppm + slope_ppm_per_th *
/// (mz - pivot)`. Correct m/z values are `mz * (1 - error_ppm * 1e-6)`.
#[derive(Debug, Clone)]
pub struct Calibration {
    pub offset_ppm: f64,
    pub slope_ppm_per_th: f64,
    pub pivot: f64,
    /// (calibrant name, observed m/z, error ppm) of the inliers.
    pub used: Vec<(String, f64, f64)>,
    /// Calibrants with a feature in the search window.
    pub found: usize,
}

impl Calibration {
    pub fn error_ppm(&self, mz: f64) -> f64 {
        self.offset_ppm + self.slope_ppm_per_th * (mz - self.pivot)
    }

    pub fn correct(&self, mz: f64) -> f64 {
        mz * (1.0 - self.error_ppm(mz) * 1e-6)
    }

    /// Correct the run's m/z values (MS1 centroids, MS2 precursors and
    /// fragments) and the features'.
    pub fn apply(&self, run: &mut LcmsRun, features: &mut [Feature]) {
        for m in run.ms1.mz.iter_mut() {
            *m = self.correct(*m);
        }
        for s in run.ms2.iter_mut() {
            s.precursor_mz = self.correct(s.precursor_mz);
            for m in s.mz.iter_mut() {
                *m = self.correct(*m);
            }
        }
        for f in features.iter_mut() {
            f.mono.mz = self.correct(f.mono.mz);
            for i in f.isotopes.iter_mut() {
                i.mz = self.correct(i.mz);
            }
        }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Estimate the run's m/z error from calibrants of its polarity. `None`
/// when too few calibrants are found or they disagree.
pub fn estimate(features: &[Feature], polarity: i8, calibrants: &[Calibrant], p: &RecalParams) -> Option<Calibration> {
    let mut order: Vec<usize> = (0..features.len()).collect();
    order.sort_by(|&a, &b| features[a].mz().total_cmp(&features[b].mz()));
    let mzs: Vec<f64> = order.iter().map(|&k| features[k].mz()).collect();
    let mut obs: Vec<(String, f64, f64)> = Vec::new();
    for c in calibrants.iter().filter(|c| polarity == 0 || c.polarity == polarity) {
        let tol = c.mz * p.search_ppm * 1e-6;
        let lo = mzs.partition_point(|&m| m < c.mz - tol);
        let hi = mzs.partition_point(|&m| m <= c.mz + tol);
        let best = order[lo..hi]
            .iter()
            .map(|&k| &features[k])
            .filter(|f| f.mono.snr >= p.min_snr)
            .filter(|f| c.rt.is_none_or(|(a, b)| f.rt() >= a && f.rt() <= b))
            .max_by(|a, b| a.mono.height.total_cmp(&b.mono.height));
        if let Some(f) = best {
            obs.push((c.name.clone(), f.mz(), (f.mz() - c.mz) / c.mz * 1e6));
        }
    }
    let found = obs.len();
    if found < p.min_calibrants {
        return None;
    }
    let mut e: Vec<f64> = obs.iter().map(|o| o.2).collect();
    let med = median(&mut e);
    let inliers: Vec<(String, f64, f64)> = obs.into_iter().filter(|o| (o.2 - med).abs() <= p.inlier_ppm).collect();
    if inliers.len() < p.min_calibrants {
        return None;
    }
    let mut e: Vec<f64> = inliers.iter().map(|o| o.2).collect();
    let offset = median(&mut e);
    let (lo, hi) = inliers.iter().fold((f64::MAX, f64::MIN), |a, o| (a.0.min(o.1), a.1.max(o.1)));
    let mut cal = Calibration { offset_ppm: offset, slope_ppm_per_th: 0.0, pivot: 0.0, used: inliers, found };
    if cal.used.len() >= p.min_linear && hi - lo >= p.min_linear_span {
        // Theil-Sen slope, intercept as the median residual at the pivot
        let mut slopes = Vec::new();
        for i in 0..cal.used.len() {
            for j in i + 1..cal.used.len() {
                let (a, b) = (&cal.used[i], &cal.used[j]);
                if (b.1 - a.1).abs() > 1.0 {
                    slopes.push((b.2 - a.2) / (b.1 - a.1));
                }
            }
        }
        if !slopes.is_empty() {
            let slope = median(&mut slopes);
            let mut xs: Vec<f64> = cal.used.iter().map(|o| o.1).collect();
            let pivot = median(&mut xs);
            let mut r: Vec<f64> = cal.used.iter().map(|o| o.2 - slope * (o.1 - pivot)).collect();
            cal.offset_ppm = median(&mut r);
            cal.slope_ppm_per_th = slope;
            cal.pivot = pivot;
        }
    }
    Some(cal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peaks::Peak;

    fn feat(mz: f64, height: f32) -> Feature {
        let mono = Peak {
            trace: 0,
            mz,
            mz_sd_ppm: 0.0,
            rt: 100.0,
            rt_start: 95.0,
            rt_end: 105.0,
            fwhm: 4.0,
            height,
            area: 0.0,
            snr: 100.0,
            n_points: 20,
            first_scan: 0,
            profile: vec![],
        };
        Feature { mono, charge: 1, isotopes: vec![], ms2: vec![], adduct: None }
    }

    #[test]
    fn known_masses() {
        let b = background(1);
        let get = |n: &str| b.iter().find(|c| c.name == n).unwrap().mz;
        // lock masses in common use
        assert!((get("D6 siloxane [M+H]+") - 445.120_025).abs() < 2e-5);
        assert!((get("DEHP [M+H]+") - 391.284_286).abs() < 2e-5);
        assert!((get("erucamide [M+H]+") - 338.341_741).abs() < 2e-5);
        let n = background(-1);
        assert!((n.iter().find(|c| c.name == "palmitic acid [M-H]-").unwrap().mz - 255.232_954).abs() < 2e-5);
    }

    #[test]
    fn constant_offset_with_an_outlier() {
        let cal = background(1);
        let pick = ["D6 siloxane [M+H]+", "DEHP [M+H]+", "erucamide [M+H]+", "oleamide [M+H]+", "DBP [M+H]+"];
        let mut f: Vec<Feature> = pick.iter().map(|n| feat(cal.iter().find(|c| c.name == *n).unwrap().mz * (1.0 + 4e-6), 1e7)).collect();
        // an unrelated feature 15 ppm from PEG8 [M+H]+
        let peg = cal.iter().find(|c| c.name == "PEG8 [M+H]+").unwrap().mz;
        f.push(feat(peg * (1.0 + 15e-6), 1e7));
        let c = estimate(&f, 1, &cal, &RecalParams::default()).unwrap();
        assert_eq!(c.found, 6);
        assert_eq!(c.used.len(), 5);
        assert!((c.offset_ppm - 4.0).abs() < 1e-3, "{}", c.offset_ppm);
        assert!((c.correct(500.0 * (1.0 + 4e-6)) - 500.0).abs() < 1e-6);
    }

    #[test]
    fn linear_error() {
        // error 2 ppm at 200, 6 ppm at 1000
        let cal: Vec<Calibrant> = (0..12).map(|i| Calibrant { name: format!("c{i}"), mz: 200.0 + 70.0 * i as f64, polarity: 1, rt: None }).collect();
        let err = |mz: f64| 2.0 + (mz - 200.0) * 0.005;
        let f: Vec<Feature> = cal.iter().map(|c| feat(c.mz * (1.0 + err(c.mz) * 1e-6), 1e7)).collect();
        let c = estimate(&f, 1, &cal, &RecalParams { inlier_ppm: 5.0, ..Default::default() }).unwrap();
        for mz in [250.0, 600.0, 950.0] {
            assert!((c.error_ppm(mz) - err(mz)).abs() < 0.05, "{mz}: {}", c.error_ppm(mz));
        }
    }

    #[test]
    fn too_few() {
        let cal = background(1);
        let f = vec![feat(cal[0].mz, 1e7)];
        assert!(estimate(&f, 1, &cal, &RecalParams::default()).is_none());
    }
}
