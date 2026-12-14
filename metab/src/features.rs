//! Features: chromatographic peaks grouped into isotope patterns, with the
//! MS2 scans that selected them.
//!
//! Isotope grouping in the spirit of OpenMS `FeatureFindingMetabo` (BSD-3):
//! each peak, in increasing m/z, tries charges 1..=max and collects
//! co-eluting peaks at k * 1.00336 / z, with an upper bound on the M+1 ratio
//! from the carbon count the mass allows. The charge with the longest
//! pattern wins. A re-implementation, not a port.

use std::io::{self, Write};

use crate::peaks::Peak;
use crate::run::LcmsRun;

/// 13C - 12C.
pub const C13_DELTA: f64 = 1.003_354_835;

#[derive(Debug, Clone)]
pub struct IsotopeParams {
    pub ppm: f64,
    /// Absolute slack on isotope spacing, Th (spacings other than 13C, such
    /// as 15N, 34S and 2H, are averaged in at modest resolution).
    pub spacing_tol: f64,
    pub max_charge: i32,
    pub max_isotopes: usize,
    /// Minimum Pearson correlation of the smoothed profiles over the scans
    /// the two peaks share.
    pub min_corr: f32,
}

impl Default for IsotopeParams {
    fn default() -> Self {
        Self {
            ppm: 10.0,
            spacing_tol: 0.003,
            max_charge: 3,
            max_isotopes: 5,
            min_corr: 0.7,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Feature {
    /// Monoisotopic peak.
    pub mono: Peak,
    /// Charge, or 0 when no isotope was found (unknown, most likely 1).
    pub charge: i32,
    /// Isotope peaks M+1, M+2, ...
    pub isotopes: Vec<Peak>,
    /// Indices into `LcmsRun::ms2` of the scans that selected this feature.
    pub ms2: Vec<usize>,
    /// Adduct and compound group, when grouped with other features.
    pub adduct: Option<crate::adducts::Annotation>,
}

impl Feature {
    pub fn mz(&self) -> f64 {
        self.mono.mz
    }
    pub fn rt(&self) -> f32 {
        self.mono.rt
    }
}

/// Pearson correlation of two profiles over the scans they share.
pub fn profile_corr(a: &Peak, b: &Peak) -> f32 {
    let lo = a.first_scan.max(b.first_scan);
    let hi = a.last_scan().min(b.last_scan());
    if hi < lo + 2 {
        return 0.0;
    }
    let x = &a.profile[lo - a.first_scan..=hi - a.first_scan];
    let y = &b.profile[lo - b.first_scan..=hi - b.first_scan];
    let n = x.len() as f64;
    let mx = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my = y.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64);
    for (&u, &v) in x.iter().zip(y) {
        let (du, dv) = (u as f64 - mx, v as f64 - my);
        sxy += du * dv;
        sxx += du * du;
        syy += dv * dv;
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return 0.0;
    }
    (sxy / (sxx * syy).sqrt()) as f32
}

/// Upper bound of the M+1 / M height ratio for a neutral mass: as if the
/// molecule were all carbon (1.07% 13C per carbon), plus a margin.
fn max_m1_ratio(mass: f64) -> f32 {
    (mass / 12.0 * 0.0107 * 1.1 + 0.05) as f32
}

/// Group peaks into isotope patterns. Peaks taken as isotopes are not
/// features of their own.
pub fn group_isotopes(mut peaks: Vec<Peak>, p: &IsotopeParams) -> Vec<Feature> {
    peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    let n = peaks.len();
    let mut taken = vec![false; n];
    let mut groups: Vec<(usize, i32, Vec<usize>)> = Vec::new();
    for i in 0..n {
        if taken[i] {
            continue;
        }
        let mono = &peaks[i];
        let mut best: (i32, Vec<usize>) = (0, Vec::new());
        for z in 1..=p.max_charge {
            let mut chain: Vec<usize> = Vec::new();
            let mut prev = i;
            for k in 1..=p.max_isotopes {
                let target = mono.mz + k as f64 * C13_DELTA / z as f64;
                let tol = target * p.ppm * 1e-6 + p.spacing_tol * (k as f64).sqrt() / z as f64;
                let lo = peaks.partition_point(|q| q.mz < target - tol);
                let mut pick: Option<(usize, f32)> = None;
                for j in lo..n {
                    let q = &peaks[j];
                    if q.mz > target + tol {
                        break;
                    }
                    if taken[j] || j == i {
                        continue;
                    }
                    // the isotope apex lies within the monoisotopic peak
                    if q.rt < mono.rt_start || q.rt > mono.rt_end {
                        continue;
                    }
                    let ratio = q.height / peaks[prev].height;
                    let bound = if k == 1 { max_m1_ratio(mono.mz * z as f64) } else { 1.5 };
                    if ratio > bound {
                        continue;
                    }
                    let c = profile_corr(mono, q);
                    if c >= p.min_corr && pick.is_none_or(|x| c > x.1) {
                        pick = Some((j, c));
                    }
                }
                let Some((j, _)) = pick else { break };
                chain.push(j);
                prev = j;
            }
            // a higher charge must explain more isotopes than a lower one
            if chain.len() > best.1.len() {
                best = (z, chain);
            }
        }
        for &j in &best.1 {
            taken[j] = true;
        }
        groups.push((i, best.0, best.1));
    }
    let mut out: Vec<Feature> = groups
        .into_iter()
        .filter(|(i, _, _)| !taken[*i])
        .map(|(i, z, iso)| Feature {
            mono: peaks[i].clone(),
            charge: z,
            isotopes: iso.iter().map(|&j| peaks[j].clone()).collect(),
            ms2: Vec::new(),
            adduct: None,
        })
        .collect();
    out.sort_by(|a, b| a.mono.rt.total_cmp(&b.mono.rt).then(a.mono.mz.total_cmp(&b.mono.mz)));
    out
}

/// Attach each MS2 scan to the feature whose monoisotopic m/z matches its
/// precursor within `ppm` and whose peak bounds contain its retention time
/// (the most intense such feature).
pub fn link_ms2(features: &mut [Feature], run: &LcmsRun, ppm: f64) {
    let mut order: Vec<usize> = (0..features.len()).collect();
    order.sort_by(|&a, &b| features[a].mono.mz.total_cmp(&features[b].mono.mz));
    let mzs: Vec<f64> = order.iter().map(|&k| features[k].mono.mz).collect();
    for (s, scan) in run.ms2.iter().enumerate() {
        let tol = scan.precursor_mz * ppm * 1e-6;
        let lo = mzs.partition_point(|&m| m < scan.precursor_mz - tol);
        let hi = mzs.partition_point(|&m| m <= scan.precursor_mz + tol);
        let best = order[lo..hi]
            .iter()
            .copied()
            .filter(|&k| scan.rt >= features[k].mono.rt_start && scan.rt <= features[k].mono.rt_end)
            .max_by(|&a, &b| features[a].mono.height.total_cmp(&features[b].mono.height));
        if let Some(k) = best {
            features[k].ms2.push(s);
        }
    }
}

/// Header of the tab-separated feature table. Retention times in seconds.
pub fn write_header(w: &mut impl Write) -> io::Result<()> {
    writeln!(
        w,
        "feature_id\tpolarity\tmz\tmz_sd_ppm\trt\trt_start\trt_end\tfwhm\theight\tarea\tsnr\tn_points\tcharge\tn_isotopes\tisotope_mz\tisotope_ratio\tn_ms2\tgroup\tadduct\tneutral_mass"
    )
}

/// Rows of the feature table, numbered from `first_id`.
/// Compound groups are numbered from `first_group`.
pub fn write_rows(w: &mut impl Write, features: &[Feature], polarity: i8, first_id: usize, first_group: usize) -> io::Result<()> {
    for (k, f) in features.iter().enumerate() {
        let m = &f.mono;
        let iso_mz: Vec<String> = f.isotopes.iter().map(|q| format!("{:.5}", q.mz)).collect();
        let iso_r: Vec<String> = f.isotopes.iter().map(|q| format!("{:.4}", q.height / m.height)).collect();
        writeln!(
            w,
            "F{}\t{}\t{:.5}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.4e}\t{:.4e}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            first_id + k,
            polarity,
            m.mz,
            m.mz_sd_ppm,
            m.rt,
            m.rt_start,
            m.rt_end,
            m.fwhm,
            m.height,
            m.area,
            m.snr,
            m.n_points,
            f.charge,
            f.isotopes.len(),
            iso_mz.join(";"),
            iso_r.join(";"),
            f.ms2.len(),
            f.adduct.as_ref().map(|a| format!("G{}", first_group + a.group)).unwrap_or_default(),
            f.adduct.as_ref().map(|a| a.adduct.name).unwrap_or_default(),
            f.adduct.as_ref().map(|a| format!("{:.5}", a.neutral_mass)).unwrap_or_default(),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(mz: f64, height: f32, shift: usize) -> Peak {
        let profile: Vec<f32> = (0..21).map(|i| height * (-((i as f32 - 10.0) / 3.0).powi(2) / 2.0).exp()).collect();
        Peak {
            trace: 0,
            mz,
            mz_sd_ppm: 0.0,
            rt: 10.0 + shift as f32,
            rt_start: 0.0 + shift as f32,
            rt_end: 20.0 + shift as f32,
            fwhm: 7.0,
            height,
            area: 0.0,
            snr: 100.0,
            n_points: 21,
            first_scan: shift,
            profile,
        }
    }

    #[test]
    fn groups_charge_one_and_two() {
        // a z=1 pattern at 300 (M+1 ~ 15 C) and a z=2 pattern at 500
        let peaks = vec![
            peak(300.0, 1e6, 0),
            peak(300.0 + C13_DELTA, 1.7e5, 0),
            peak(300.0 + 2.0 * C13_DELTA, 2e4, 0),
            peak(500.0, 1e6, 0),
            peak(500.0 + C13_DELTA / 2.0, 5e5, 0),
            peak(500.0 + C13_DELTA, 1.5e5, 0),
            // unrelated peak at the M+1 position of 300 but eluting later
            peak(400.0, 1e6, 0),
            peak(400.0 + C13_DELTA, 1e5, 15),
        ];
        let f = group_isotopes(peaks, &IsotopeParams::default());
        let by_mz = |m: f64| f.iter().find(|x| (x.mz() - m).abs() < 1e-6).unwrap();
        assert_eq!(by_mz(300.0).charge, 1);
        assert_eq!(by_mz(300.0).isotopes.len(), 2);
        assert_eq!(by_mz(500.0).charge, 2);
        assert_eq!(by_mz(500.0).isotopes.len(), 2);
        assert_eq!(by_mz(400.0).isotopes.len(), 0);
        assert_eq!(f.len(), 4);
    }

    #[test]
    fn rejects_implausible_m1() {
        // M+1 far above what 150 Da of carbon gives: a separate compound
        let peaks = vec![peak(150.0, 1e5, 0), peak(150.0 + C13_DELTA, 1e6, 0)];
        let f = group_isotopes(peaks, &IsotopeParams::default());
        assert_eq!(f.len(), 2);
    }
}
