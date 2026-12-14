//! Formula annotation of features: candidate formulas per adduct
//! hypothesis, ranked by MS1 (mass error, isotope pattern) and MS2
//! (fragments explained by subformulas of the precursor ion), without
//! fragmentation trees.
//!
//! Scores are log-likelihoods (natural log), summed:
//!
//! - **mass:** Gaussian in ppm, `-0.5 (ppm / mass_sd_ppm)^2`.
//! - **isotope intensities:** for M+1..M+n, the observed intensity ratio to
//!   M against the aggregated pattern of the ion formula, with an
//!   intensity-dependent error model `sd^2 = (a_k t)^2 + b^2 t f + (c f)^2`
//!   (`t` the expected ratio after an optional per-shift bias, `f` the
//!   noise relative to the monoisotopic intensity). A
//!   missing isotope is a censored observation: the probability that it
//!   stayed below the detection limit, so isotopes expected below the
//!   limit cost nothing. Each term is a mixture with a small outlier
//!   probability, which bounds the cost of one interfered peak.
//! - **isotope m/z:** the observed spacing M+k - M against the mean m/z of
//!   the aggregated peaks (this tells 34S and 37Cl from 13C2 and 18O, and
//!   15N from 13C, at Orbitrap resolution), with a precision that falls
//!   with intensity.
//! - **MS2:** scored for the `ms2_max_candidates` best candidates by the
//!   scores above. Each fragment (up to `ms2_max_peaks`, below the
//!   precursor) is decomposed once into formulas within tolerance (bounded
//!   by the union of those candidates' ion formulas, RDBE >= -0.5, radical
//!   and even-electron ions alike); a candidate explains a fragment when
//!   one of these is a subformula of its precursor ion formula. A fragment
//!   adds `w ln(1 + (1 - e) / e exp(-0.5 (ppm / ms2_sd_ppm)^2))`, with `w`
//!   the square root of its intensity relative to the base peak and `e` =
//!   `ms2_noise`, times `ms2_weight`. Neutral losses from the precursor are
//!   implied (precursor minus a subformula); losses between fragments are
//!   not used.
//! - **prior:** a linear log-prior over simple formula features
//!   ([`prior_features`]: counts of rare elements, heteroatom and H ratios
//!   to C, RDBE per C), trained as a softmax ranker of true formulas
//!   against the other candidates at their mass (`examples/formula_bench.rs
//!   prior`; MassBank CC0 and CC BY compounds outside the evaluation sets).
//!
//! - **adduct group:** for a feature in an adduct group, each other member
//!   whose m/z some common adduct of the candidate formula explains adds
//!   `group_weight ln(1 + (1 - e) / e exp(-0.5 (ppm / sd)^2))` (best
//!   adduct; `e` = `group_noise`, `sd` = `mass_sd_ppm` times sqrt 2). The
//!   feature is scored under every ion type that a consistent reading of
//!   the group gives it (a neutral mass explaining two or more members),
//!   plus [M+H]+ / [M-H]-, so a wrong adduct from grouping no longer
//!   removes the true formula: the readings compete on the evidence.
//!
//! Before scoring, raw isotopes prune the candidates: the observed M+2 (or
//! its detection limit) bounds the Cl, Br, S and Si counts, and candidates
//! whose M+1 / M is far from the observed one are dropped (Kind and Fiehn
//! rule #3).
//!
//! Isotope intensities come from the raw MS1 scans (default; centroids
//! summed over the scans of the peak top within windows that hold every
//! fine-structure peak of each nominal shift, so 37Cl and 81Br are found
//! too), or from the feature's isotope peaks (only 13C-spaced chains, as
//! grouped by `features::group_isotopes`).
//!
//! Approach after the published descriptions of SIRIUS isotope scoring
//! (Boecker et al., Bioinformatics 25:218, 2009) and of subformula-based
//! MS2 scoring (e.g. BUDDY, Xing et al., Nature Methods 20:881, 2023); no
//! code from either.

use std::io::{self, Write};

use rayon::prelude::*;

use crate::adducts;
use crate::features::Feature;
use crate::formula::{candidates_bounded, decompose, isotope_pattern, El, ElementSet, Formula, Rules, ELECTRON};
use crate::run::LcmsRun;

/// An ion type: `n_mol` molecules plus `delta`, with signed `charge`.
#[derive(Debug, Clone, PartialEq)]
pub struct IonType {
    pub name: String,
    pub n_mol: i32,
    pub delta: Formula,
    pub charge: i32,
}

fn alias(s: &str) -> Option<Formula> {
    let f = match s {
        "FA" | "HCOOH" => "CH2O2",
        "HCOO" => "CHO2",
        "Hac" | "HAc" | "AcOH" | "CH3COOH" => "C2H4O2",
        "CH3COO" | "OAc" => "C2H3O2",
        "ACN" | "CH3CN" => "C2H3N",
        "MeOH" | "CH3OH" => "CH4O",
        "DMSO" => "C2H6OS",
        "IsoProp" => "C3H8O",
        "TFA" => "C2HF3O2",
        _ => return Formula::parse(s),
    };
    Formula::parse(f)
}

impl IonType {
    /// Parse e.g. `[M+H]+`, `[M-H]-`, `[M+Na]+`, `[2M+H]+`, `[M+2H]2+`,
    /// `[M+H-H2O]+`, `[M-H2O+H]+`, `[M+FA-H]-`, `[M+Cl]-`, `[M]+`.
    pub fn parse(name: &str) -> Option<IonType> {
        let s = name.trim();
        let (inner, suffix) = if let Some(r) = s.strip_prefix('[') {
            let (a, b) = r.split_once(']')?;
            (a, b)
        } else {
            let k = s.rfind(|c: char| c != '+' && c != '-' && !c.is_ascii_digit())?;
            (&s[..=k], &s[k + 1..])
        };
        let digits: String = suffix.chars().filter(|c| c.is_ascii_digit()).collect();
        let mag: i32 = if digits.is_empty() { 1 } else { digits.parse().ok()? };
        let charge = if suffix.ends_with('+') || suffix.starts_with('+') {
            mag
        } else if suffix.ends_with('-') || suffix.starts_with('-') {
            -mag
        } else {
            return None;
        };
        let m = inner.find('M')?;
        let n_mol: i32 = if m == 0 { 1 } else { inner[..m].parse().ok()? };
        let mut delta = Formula::new();
        let rest = &inner[m + 1..];
        let b = rest.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let sign = match b[i] {
                b'+' => 1,
                b'-' => -1,
                _ => return None,
            };
            let mut j = i + 1;
            while j < b.len() && b[j] != b'+' && b[j] != b'-' {
                j += 1;
            }
            let tok = &rest[i + 1..j];
            let nd = tok.chars().take_while(|c| c.is_ascii_digit()).count();
            let mult: i32 = if nd == 0 { 1 } else { tok[..nd].parse().ok()? };
            let f = alias(&tok[nd..])?;
            delta = delta.add(&f.scale(sign * mult));
            i = j;
        }
        Some(IonType {
            name: name.to_string(),
            n_mol,
            delta,
            charge,
        })
    }

    /// Elemental composition of the ion of neutral formula `m` (may have
    /// negative counts when the ion is impossible).
    pub fn ion_formula(&self, m: &Formula) -> Formula {
        m.scale(self.n_mol).add(&self.delta)
    }

    /// Neutral monoisotopic mass for an observed m/z.
    pub fn neutral_mass(&self, mz: f64) -> f64 {
        (mz * self.charge.unsigned_abs() as f64 + self.charge as f64 * ELECTRON - self.delta.mass()) / self.n_mol as f64
    }

    /// Default ion of a polarity and charge: [M+H]+, [M+2H]2+, [M-H]-, ...
    pub fn protonated(charge: i32) -> IonType {
        let z = charge.unsigned_abs().max(1);
        let name = match (charge >= 0, z) {
            (true, 1) => "[M+H]+".to_string(),
            (true, z) => format!("[M+{z}H]{z}+"),
            (false, 1) => "[M-H]-".to_string(),
            (false, z) => format!("[M-{z}H]{z}-"),
        };
        IonType::parse(&name).unwrap()
    }
}

/// Where isotope intensities come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsotopeSource {
    /// Raw MS1 centroids over the peak top (all fine-structure peaks of
    /// each nominal shift).
    Raw,
    /// `Feature::isotopes` heights (13C-spaced chains only).
    FeatureHeight,
    /// `Feature::isotopes` areas.
    FeatureArea,
}

#[derive(Debug, Clone)]
pub struct FormulaParams {
    /// Candidate window around the neutral mass, ppm.
    pub ppm: f64,
    /// Sigma of the mass error score, ppm.
    pub mass_sd_ppm: f64,
    pub elements: ElementSet,
    pub rules: Rules,
    /// Without an adduct from adduct grouping, try all common adducts of
    /// the polarity and charge instead of [M+H]+ / [M-H]- only.
    pub all_adducts: bool,
    /// Candidates reported per feature.
    pub top_k: usize,
    /// Use the isotope pattern.
    pub isotopes: bool,
    pub isotope_source: IsotopeSource,
    /// Isotope peaks M+1..M+n used.
    pub n_isotopes: usize,
    /// Observed / theoretical isotope ratio for M+1, M+2, ... (the last
    /// value repeats). 1.0 is the physics; Orbitrap centroids read lower
    /// (see FORMULA.md for values fitted on a Q Exactive HF).
    pub iso_bias: Vec<f64>,
    /// Error model of isotope ratios: relative sd per shift (a_k, the last
    /// value repeats), shot noise (b), additive (c); see the module
    /// documentation.
    pub iso_rel_sd: Vec<f64>,
    pub iso_shot_sd: f64,
    pub iso_abs_sd: f64,
    /// Detection limit in noise units (an isotope expected below it may be
    /// missing at no cost).
    pub iso_detection_snr: f64,
    /// Precision of isotope spacings: ppm at high intensity, and the term
    /// that grows with the isotope's noise-relative intensity.
    pub iso_mz_sd_ppm: f64,
    pub iso_mz_noise_ppm: f64,
    /// Use isotope spacings.
    pub iso_mz: bool,
    /// Bound Cl, Br, S and Si counts by the observed M+2 (raw isotopes
    /// only: feature isotopes miss 37Cl and 81Br).
    pub iso_element_bounds: bool,
    /// Drop candidates whose M+1 / M (a sum over element counts, before
    /// the full pattern is computed) is more than this many sd from the
    /// observed one (Kind and Fiehn rule #3 as a filter); 0: off.
    pub iso_prefilter_sd: f64,
    /// Use MS2.
    pub ms2: bool,
    /// Fragment tolerance: the larger of ppm and Da.
    pub ms2_ppm: f64,
    pub ms2_da: f64,
    /// Sigma of fragment mass errors, ppm.
    pub ms2_sd_ppm: f64,
    /// Most intense fragments used, and their minimum intensity relative
    /// to the base peak.
    pub ms2_max_peaks: usize,
    pub ms2_min_rel: f64,
    /// Probability that a fragment is noise (or not explainable).
    pub ms2_noise: f64,
    /// Weight of the MS2 score.
    pub ms2_weight: f64,
    /// Only this many candidates, best by MS1 score (mass, isotopes,
    /// prior), are scored on MS2; the others keep an MS2 score of 0 (MS2
    /// scores are >= 0, so they rank below unless their MS1 score is
    /// higher).
    pub ms2_max_candidates: usize,
    /// Candidates beyond this many (per adduct, nearest in mass first) are
    /// dropped before scoring.
    pub max_candidates: usize,
    /// Weights of the formula prior ([`prior_features`]); `None`: no prior.
    pub prior: Option<Vec<f64>>,
    /// Use the other members of the feature's adduct group
    /// ([`annotate_formulas`] and [`group_queries`]).
    pub group: bool,
    /// m/z tolerance of the group readings, ppm.
    pub group_ppm: f64,
    /// Probability that a group member is unrelated to the candidate.
    pub group_noise: f64,
    pub group_weight: f64,
}

impl Default for FormulaParams {
    fn default() -> Self {
        Self {
            ppm: 5.0,
            mass_sd_ppm: 2.0,
            elements: ElementSet::chnops(),
            rules: Rules::default(),
            all_adducts: false,
            top_k: 5,
            isotopes: true,
            isotope_source: IsotopeSource::Raw,
            n_isotopes: 3,
            iso_bias: vec![1.0],
            iso_rel_sd: vec![0.06, 0.12, 0.15],
            iso_shot_sd: 1.2,
            iso_abs_sd: 1.5,
            iso_detection_snr: 3.0,
            iso_mz_sd_ppm: 1.2,
            iso_mz_noise_ppm: 10.0,
            iso_mz: true,
            iso_element_bounds: true,
            iso_prefilter_sd: 6.0,
            ms2: true,
            ms2_ppm: 10.0,
            ms2_da: 0.002,
            ms2_sd_ppm: 6.0,
            ms2_max_peaks: 30,
            ms2_min_rel: 0.01,
            ms2_noise: 0.1,
            ms2_weight: 0.5,
            ms2_max_candidates: 300,
            max_candidates: 5000,
            prior: Some(PRIOR_WEIGHTS.to_vec()),
            group: true,
            group_ppm: 10.0,
            group_noise: 0.1,
            group_weight: 1.0,
        }
    }
}

/// One observed isotope peak M+k.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsoPeak {
    /// Intensity relative to M; `None` when not detected.
    pub ratio: Option<f64>,
    /// m/z minus the observed monoisotopic m/z.
    pub spacing: Option<f64>,
}

/// Observed isotope pattern of one ion.
#[derive(Debug, Clone, PartialEq)]
pub struct IsotopeObs {
    pub mz: f64,
    /// M+1, M+2, ...
    pub peaks: Vec<IsoPeak>,
    /// Noise relative to the monoisotopic intensity (for summed scans, the
    /// noise of the sum).
    pub floor: f64,
    /// Detection limit relative to the monoisotopic intensity.
    pub limit: f64,
}

/// What is known of one ion to annotate.
#[derive(Debug, Clone)]
pub struct Query {
    pub mz: f64,
    /// Signed charge.
    pub charge: i32,
    pub ions: Vec<IonType>,
    pub isotopes: Option<IsotopeObs>,
    /// MS2 centroids (m/z ascending).
    pub ms2: Vec<(f64, f32)>,
    /// Other ions of the same compound (adduct group members).
    pub partners: Vec<Partner>,
}

/// Another ion of the query's compound, of unknown ion type.
#[derive(Debug, Clone)]
pub struct Partner {
    pub mz: f64,
    /// Ion types it may be.
    pub ions: Vec<IonType>,
}

/// Number of prior features.
pub const N_PRIOR: usize = 22;

/// Prior weights, from `formula_bench prior` (see FORMULA.md).
pub const PRIOR_WEIGHTS: [f64; N_PRIOR] = [
    -0.2752, // F
    -0.4784, // Cl
    -0.9181, // Br
    -0.5532, // I
    -2.4215, // Si
    -1.0022, // P
    -1.0575, // S
    -2.8125, // has F
    -0.9090, // has Cl
    -1.7571, // has Br
    -2.0838, // has I
    -2.3084, // has Si
    -0.7173, // has P
    0.2345,  // has S
    -1.3616, // N/C
    2.2226,  // O/C
    1.3520,  // H/C
    -1.3648, // (H/C)^2
    0.6628,  // RDBE/C
    -4.2755, // (RDBE/C)^2
    -0.1737, // (N/C)^2
    -1.8929, // (O/C)^2
];

/// Features of the formula prior: counts of F, Cl, Br, I, Si, P, S; their
/// presence; N/C, O/C, H/C, (H/C)^2, RDBE/C, (RDBE/C)^2, (N/C)^2, (O/C)^2
/// (C taken as at least 1).
pub fn prior_features(f: &Formula) -> [f64; N_PRIOR] {
    let g = |e: El| f.get(e) as f64;
    let c = g(El::C).max(1.0);
    let rare = [El::F, El::Cl, El::Br, El::I, El::Si, El::P, El::S];
    let mut x = [0.0; N_PRIOR];
    for (i, &e) in rare.iter().enumerate() {
        x[i] = g(e);
        x[7 + i] = if g(e) > 0.0 { 1.0 } else { 0.0 };
    }
    let (n, o, h, r) = (g(El::N) / c, g(El::O) / c, g(El::H) / c, f.rdbe() / c);
    x[14] = n;
    x[15] = o;
    x[16] = h;
    x[17] = h * h;
    x[18] = r;
    x[19] = r * r;
    x[20] = n * n;
    x[21] = o * o;
    x
}

/// Log-prior of a formula under `weights`.
pub fn prior_score(f: &Formula, weights: &[f64]) -> f64 {
    prior_features(f).iter().zip(weights).map(|(x, w)| x * w).sum()
}

/// One ranked candidate.
#[derive(Debug, Clone)]
pub struct FormulaHit {
    /// Index of the feature (or query).
    pub feature: usize,
    /// From 1.
    pub rank: usize,
    /// Candidates scored for the feature (all adducts).
    pub n_candidates: usize,
    /// Neutral formula.
    pub formula: Formula,
    pub ion: String,
    pub ion_formula: Formula,
    /// Theoretical m/z of the ion.
    pub ion_mz: f64,
    /// Observed minus theoretical, ppm.
    pub ppm: f64,
    pub score: f64,
    pub mass_score: f64,
    pub iso_score: f64,
    pub iso_mz_score: f64,
    /// Isotope peaks with a score term (detected or censored).
    pub n_iso: usize,
    pub ms2_score: f64,
    /// Fraction of fragment intensity explained.
    pub ms2_explained: f64,
    pub ms2_n_explained: usize,
    pub ms2_n_peaks: usize,
    pub prior_score: f64,
    /// Adduct group term, and the partners it explains.
    pub group_score: f64,
    pub n_group: usize,
}

fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// Complementary error function: Abramowitz and Stegun 7.1.26 (absolute
/// error below 1.5e-7, enough here: the outlier term bounds the log).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-z * z).exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

/// Outlier probability of isotope terms.
const ISO_OUTLIER: f64 = 0.02;

/// Isotope scores of a theoretical pattern against an observation:
/// (intensity score, spacing score, terms).
fn isotope_score(obs: &IsotopeObs, ratios: &[f64], spacing: &[f64], p: &FormulaParams) -> (f64, f64, usize) {
    let (mut si, mut sm, mut n) = (0.0, 0.0, 0);
    for (k, o) in obs.peaks.iter().enumerate() {
        let Some(&t) = ratios.get(k + 1) else { break };
        let at = |v: &[f64]| v.get(k).or(v.last()).copied().unwrap_or(1.0);
        let t = t * at(&p.iso_bias);
        let var = (at(&p.iso_rel_sd) * t).powi(2) + p.iso_shot_sd.powi(2) * t * obs.floor + (p.iso_abs_sd * obs.floor).powi(2);
        let sd = var.sqrt().max(1e-6);
        match o.ratio {
            Some(r) => {
                let z = (r - t) / sd;
                // density relative to an outlier density of 1 per unit ratio
                si += ((1.0 - ISO_OUTLIER) * (-0.5 * z * z).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt()) + ISO_OUTLIER).ln();
                n += 1;
                if let (Some(d), Some(&ds)) = (o.spacing, spacing.get(k + 1)) {
                    if p.iso_mz {
                        let rel = (obs.floor / r.max(1e-6)).max(0.0);
                        let sd_ppm = (p.iso_mz_sd_ppm.powi(2) + p.iso_mz_noise_ppm.powi(2) * rel).sqrt();
                        let sd_mz = sd_ppm * obs.mz * 1e-6;
                        let z = (d - ds) / sd_mz;
                        // outlier density: uniform over a 0.02 Th window
                        sm += ((1.0 - ISO_OUTLIER) * (-0.5 * z * z).exp() / (sd_mz * (2.0 * std::f64::consts::PI).sqrt()) + ISO_OUTLIER / 0.02).ln();
                    }
                }
            }
            None => {
                let pr = norm_cdf((obs.limit - t) / sd);
                si += ((1.0 - ISO_OUTLIER) * pr + ISO_OUTLIER).ln();
                n += 1;
            }
        }
    }
    (si, sm, n)
}

/// Observed isotopes of a feature from the raw MS1 scans: centroids within
/// the window of each nominal shift, summed over the scans where the
/// monoisotopic peak's profile is at least half its maximum. An isotope
/// found in fewer than half of those scans counts as not detected.
pub fn isotopes_from_run(f: &Feature, run: &LcmsRun, n: usize) -> Option<IsotopeObs> {
    let z = f.charge.max(1) as f64;
    let m = &f.mono;
    let pmax = m.profile.iter().copied().fold(0f32, f32::max);
    if pmax <= 0.0 || n == 0 {
        return None;
    }
    let noise = if m.snr > 0.0 { (m.height / m.snr) as f64 } else { 0.0 };
    let tol0 = m.mz * 5e-6 + (m.mz_sd_ppm as f64 * 2.0) * m.mz * 1e-6;
    let mut s0 = 0.0;
    let mut s0mz = 0.0;
    let mut sk = vec![0.0f64; n];
    let mut skmz = vec![0.0f64; n];
    let mut found = vec![0usize; n];
    let mut scans = 0usize;
    for (i, &v) in m.profile.iter().enumerate() {
        if v < 0.5 * pmax {
            continue;
        }
        let s = m.first_scan + i;
        if s >= run.ms1.len() {
            break;
        }
        let Some(j) = run.ms1.nearest(s, m.mz, tol0) else { continue };
        let (mz0, i0) = (run.ms1.mz[j], run.ms1.intensity[j] as f64);
        scans += 1;
        s0 += i0;
        s0mz += i0 * mz0;
        let r = run.ms1.range(s);
        let mzs = &run.ms1.mz[r.clone()];
        for k in 1..=n {
            let kf = k as f64;
            let lo = mz0 + kf * 0.9965 / z - mz0 * 3e-6;
            let hi = mz0 + kf * 1.0065 / z + mz0 * 3e-6;
            let a = mzs.partition_point(|&x| x < lo);
            let mut any = false;
            for (q, &x) in mzs[a..].iter().enumerate() {
                if x > hi {
                    break;
                }
                let w = run.ms1.intensity[r.start + a + q] as f64;
                sk[k - 1] += w;
                skmz[k - 1] += w * (x - mz0);
                any = true;
            }
            if any {
                found[k - 1] += 1;
            }
        }
    }
    if scans == 0 || s0 <= 0.0 {
        return None;
    }
    let mean0 = s0 / scans as f64;
    let peaks = (0..n)
        .map(|k| {
            if found[k] * 2 < scans || sk[k] <= 0.0 {
                IsoPeak { ratio: None, spacing: None }
            } else {
                IsoPeak {
                    ratio: Some(sk[k] / s0),
                    spacing: Some(skmz[k] / sk[k]),
                }
            }
        })
        .collect();
    Some(IsotopeObs {
        mz: s0mz / s0,
        peaks,
        floor: noise / mean0 / (scans as f64).sqrt(),
        limit: 2.0 * noise / mean0,
    })
}

/// Observed isotopes from `Feature::isotopes` (heights or areas).
pub fn isotopes_from_feature(f: &Feature, n: usize, area: bool) -> Option<IsotopeObs> {
    let m = &f.mono;
    let i0 = if area { m.area } else { m.height } as f64;
    if i0 <= 0.0 || n == 0 {
        return None;
    }
    let noise = if m.snr > 0.0 { (m.height / m.snr) as f64 } else { 0.0 };
    let rel = noise / m.height as f64;
    let peaks = (0..n)
        .map(|k| match f.isotopes.get(k) {
            Some(q) => IsoPeak {
                ratio: Some(if area { q.area } else { q.height } as f64 / i0),
                spacing: Some(q.mz - m.mz),
            },
            None => IsoPeak { ratio: None, spacing: None },
        })
        .collect();
    Some(IsotopeObs {
        mz: m.mz,
        peaks,
        floor: rel,
        limit: 3.0 * rel,
    })
}

/// MS2 scans of a feature merged: peaks within `ppm` combined (summed
/// intensity, weighted m/z).
pub fn merged_ms2(f: &Feature, run: &LcmsRun, ppm: f64) -> Vec<(f64, f32)> {
    let mut all: Vec<(f64, f32)> = f
        .ms2
        .iter()
        .filter_map(|&i| run.ms2.get(i))
        .flat_map(|s| s.mz.iter().copied().zip(s.intensity.iter().copied()))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f32)> = Vec::new();
    for (m, i) in all {
        if let Some(last) = out.last_mut() {
            if m - last.0 <= last.0 * ppm * 1e-6 {
                let w = last.1 + i;
                last.0 = (last.0 * last.1 as f64 + m * i as f64) / w as f64;
                last.1 = w;
                continue;
            }
        }
        out.push((m, i));
    }
    out
}

/// The query for one feature.
pub fn feature_query(f: &Feature, run: &LcmsRun, p: &FormulaParams) -> Query {
    let pol = if run.polarity < 0 { -1 } else { 1 };
    let z = f.charge.max(1) * pol;
    let ions: Vec<IonType> = if let Some(a) = f.adduct.as_ref().and_then(|a| IonType::parse(a.adduct.name)) {
        vec![a]
    } else if p.all_adducts {
        adducts::common(pol as i8)
            .iter()
            .filter(|a| a.charge as i32 == z)
            .filter_map(|a| IonType::parse(a.name))
            .collect()
    } else {
        vec![IonType::protonated(z)]
    };
    let isotopes = if !p.isotopes {
        None
    } else {
        match p.isotope_source {
            IsotopeSource::Raw => isotopes_from_run(f, run, p.n_isotopes),
            IsotopeSource::FeatureHeight => isotopes_from_feature(f, p.n_isotopes, false),
            IsotopeSource::FeatureArea => isotopes_from_feature(f, p.n_isotopes, true),
        }
    };
    let ms2 = if p.ms2 && !f.ms2.is_empty() {
        merged_ms2(f, run, p.ms2_ppm)
    } else {
        Vec::new()
    };
    Query {
        mz: f.mz(),
        charge: z,
        ions,
        isotopes,
        ms2,
        partners: Vec::new(),
    }
}

/// Common adducts of a polarity as ion types of signed charge `z`.
fn ion_types(pol: i8, z: i32) -> Vec<IonType> {
    adducts::common(pol)
        .iter()
        .filter(|a| a.charge as i32 == z)
        .filter_map(|a| IonType::parse(a.name))
        .collect()
}

/// Queries for all features. With `group`, a feature of an adduct group
/// gets the other members as partners and, as ion types, every adduct
/// that a reading of the group assigns to it (a neutral mass from one
/// member and adduct explaining two or more members, each member taking
/// its nearest adduct within `group_ppm`), plus [M+H]+ / [M-H]- (all
/// common adducts with `all_adducts`).
pub fn group_queries(features: &[Feature], run: &LcmsRun, p: &FormulaParams) -> Vec<Query> {
    let pol: i8 = if run.polarity < 0 { -1 } else { 1 };
    let mut groups: std::collections::HashMap<usize, Vec<usize>> = Default::default();
    if p.group {
        for (i, f) in features.iter().enumerate() {
            if let Some(a) = &f.adduct {
                groups.entry(a.group).or_default().push(i);
            }
        }
    }
    let common = adducts::common(pol);
    let charge_ok = |f: &Feature, a: &adducts::Adduct| f.charge == 0 || f.charge == a.charge.unsigned_abs() as i32;
    // per feature: ion names from group readings
    let mut readings: Vec<Vec<&'static str>> = vec![Vec::new(); features.len()];
    for members in groups.values() {
        for &i in members {
            for a in common.iter().filter(|a| charge_ok(&features[i], a)) {
                let m = a.mass(features[i].mz());
                if m <= 0.0 {
                    continue;
                }
                let tol = m * p.group_ppm * 1e-6;
                let fit: Vec<(usize, &'static str)> = members
                    .iter()
                    .filter_map(|&j| {
                        common
                            .iter()
                            .filter(|b| charge_ok(&features[j], b))
                            .map(|b| (b, (b.mass(features[j].mz()) - m).abs()))
                            .filter(|x| x.1 <= tol)
                            .min_by(|x, y| x.1.total_cmp(&y.1))
                            .map(|(b, _)| (j, b.name))
                    })
                    .collect();
                if fit.len() >= 2 {
                    for (j, name) in fit {
                        if !readings[j].contains(&name) {
                            readings[j].push(name);
                        }
                    }
                }
            }
        }
    }
    features
        .par_iter()
        .enumerate()
        .map(|(i, f)| {
            let mut q = feature_query(f, run, p);
            let Some(a) = f.adduct.as_ref().filter(|_| p.group) else { return q };
            let z = q.charge;
            let mut ions: Vec<IonType> = if p.all_adducts { ion_types(pol, z) } else { vec![IonType::protonated(z)] };
            for name in &readings[i] {
                if let Some(t) = IonType::parse(name) {
                    if !ions.iter().any(|x| x.name == t.name) {
                        ions.push(t);
                    }
                }
            }
            q.ions = ions;
            q.partners = groups[&a.group]
                .iter()
                .filter(|&&j| j != i)
                .map(|&j| {
                    let g = &features[j];
                    Partner {
                        mz: g.mz(),
                        ions: ion_types(pol, g.charge.max(1) * pol as i32),
                    }
                })
                .collect();
            q
        })
        .collect()
}

/// Adduct group term of a neutral formula: (score, partners explained).
fn group_score(f: &Formula, partners: &[Partner], p: &FormulaParams) -> (f64, usize) {
    let gain = (1.0 - p.group_noise) / p.group_noise;
    let sd = p.mass_sd_ppm * std::f64::consts::SQRT_2;
    let (mut s, mut n) = (0.0, 0);
    for q in partners {
        let best = q
            .ions
            .iter()
            .filter_map(|t| {
                let fi = t.ion_formula(f);
                if !fi.is_valid() {
                    return None;
                }
                let th = fi.ion_mz(t.charge);
                Some(((q.mz - th) / th * 1e6).abs())
            })
            .min_by(|a, b| a.total_cmp(b));
        if let Some(e) = best {
            let t = (1.0 + gain * (-0.5 * (e / sd).powi(2)).exp()).ln();
            s += t;
            if e <= 3.0 * sd {
                n += 1;
            }
        }
    }
    (s * p.group_weight, n)
}

/// M+1 / M of a formula: the sum over elements of count times the
/// abundance ratio of the +1 isotope to the lightest (exact for the
/// single-substitution peaks, which dominate M+1).
pub fn m1_ratio(f: &Formula) -> f64 {
    crate::formula::ELEMENTS
        .iter()
        .map(|&e| {
            let iso = e.info().isotopes;
            let m0 = iso[0].0;
            let a1: f64 = iso.iter().filter(|x| (x.0 - m0 - 1.0).abs() < 0.5).map(|x| x.1).sum();
            f.get(e) as f64 * a1 / iso[0].1
        })
        .sum()
}

/// Upper bounds on Cl, Br, S and Si in the ion from the observed M+2 (or
/// its detection limit): each atom alone adds at least 0.320 (Cl), 0.973
/// (Br), 0.0447 (S) or 0.0335 (Si) to the M+2 / M ratio, so a count above
/// the observed ratio (with a margin) is impossible.
pub fn isotope_element_bounds(obs: &IsotopeObs, p: &FormulaParams) -> Option<[(El, i32); 4]> {
    let m2 = obs.peaks.get(1)?;
    let r = m2.ratio.unwrap_or(obs.limit);
    let a = p.iso_rel_sd.get(1).or(p.iso_rel_sd.last()).copied().unwrap_or(0.1);
    let bias = p.iso_bias.iter().copied().fold(1.0, f64::min);
    let upper = r / bias * (1.0 + 3.0 * a) + 3.0 * p.iso_abs_sd * obs.floor + 0.01;
    let n = |per: f64| (upper / per).floor() as i32;
    Some([(El::Cl, n(0.3200)), (El::Br, n(0.9728)), (El::S, n(0.0447)), (El::Si, n(0.0335))])
}

struct Fragment {
    intensity: f64,
    weight: f64,
    /// Decompositions and their error, ppm.
    decomps: Vec<(Formula, f64)>,
}

fn fragments(q: &Query, union: &Formula, p: &FormulaParams) -> Vec<Fragment> {
    if q.ms2.is_empty() || q.charge.abs() != 1 {
        return Vec::new();
    }
    let z = q.charge;
    let mut peaks: Vec<(f64, f32)> = q.ms2.iter().copied().filter(|x| x.0 < q.mz - 0.5 && x.1 > 0.0).collect();
    let base = peaks.iter().map(|x| x.1).fold(0f32, f32::max) as f64;
    if base <= 0.0 {
        return Vec::new();
    }
    peaks.retain(|x| x.1 as f64 >= p.ms2_min_rel * base);
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    peaks.truncate(p.ms2_max_peaks);
    let mut out = Vec::with_capacity(peaks.len());
    let mut buf = Vec::new();
    for &(mz, inten) in &peaks {
        let tol = (mz * p.ms2_ppm * 1e-6).max(p.ms2_da);
        let mass = mz + z as f64 * ELECTRON;
        buf.clear();
        decompose(mass, tol, union, -0.5, &mut buf);
        let decomps = buf.iter().map(|f| (*f, (mz - f.ion_mz(z)) / mz * 1e6)).collect();
        out.push(Fragment {
            intensity: inten as f64,
            weight: (inten as f64 / base).sqrt(),
            decomps,
        });
    }
    out
}

/// Rank candidate formulas for one query. Hits carry `feature = 0`.
pub fn score_query(q: &Query, p: &FormulaParams) -> Vec<FormulaHit> {
    let bounds = match (&q.isotopes, p.isotope_source) {
        (Some(obs), IsotopeSource::Raw) => isotope_element_bounds(obs, p),
        _ => None,
    };
    // candidates per ion type
    let mut cands: Vec<(usize, Formula, Formula, f64)> = Vec::new(); // (ion, neutral, ion formula, ppm)
    for (ii, ion) in q.ions.iter().enumerate() {
        let mass = ion.neutral_mass(q.mz);
        if mass <= 0.0 {
            continue;
        }
        let mut max = p.elements.max_counts(mass, p.rules.element_counts);
        if let (Some(b), true) = (bounds, p.iso_element_bounds) {
            for (e, n) in b {
                // counts in the neutral: the ion's bound less the adduct's atoms, per molecule
                let lim = ((n - ion.delta.get(e)) / ion.n_mol).max(0);
                max.set(e, max.get(e).min(lim));
            }
        }
        let ppm_of = |f: &Formula| {
            let th = ion.ion_formula(f).ion_mz(ion.charge);
            (q.mz - th) / th * 1e6
        };
        let mut c: Vec<Formula> = candidates_bounded(mass, p.ppm, &max, &p.rules);
        c.retain(|f| ion.ion_formula(f).is_valid());
        if c.len() > p.max_candidates {
            c.select_nth_unstable_by(p.max_candidates, |a, b| ppm_of(a).abs().total_cmp(&ppm_of(b).abs()));
            c.truncate(p.max_candidates);
        }
        let c: Vec<(Formula, Formula, f64)> = c.into_iter().map(|f| (f, ion.ion_formula(&f), ppm_of(&f))).collect();
        cands.extend(c.into_iter().map(|(f, fi, e)| (ii, f, fi, e)));
    }
    // rule #3 pre-filter on M+1
    if let Some(obs) = &q.isotopes {
        if let (Some(r1), true) = (obs.peaks.first().and_then(|x| x.ratio), p.iso_prefilter_sd > 0.0) {
            let at = |v: &[f64]| v.first().copied().unwrap_or(1.0);
            let (bias, a) = (at(&p.iso_bias), at(&p.iso_rel_sd));
            cands.retain(|c| {
                let t = m1_ratio(&c.2) * bias;
                let var = (a * t).powi(2) + p.iso_shot_sd.powi(2) * t * obs.floor + (p.iso_abs_sd * obs.floor).powi(2);
                (r1 - t).abs() <= p.iso_prefilter_sd * var.sqrt()
            });
        }
    }
    if cands.is_empty() {
        return Vec::new();
    }
    let n_pk = q.isotopes.as_ref().map_or(1, |o| o.peaks.len() + 1);
    let n_candidates = cands.len();
    // MS1 scores
    let mut hits: Vec<FormulaHit> = cands
        .iter()
        .map(|(ii, f, fi, ppm)| {
            let ion = &q.ions[*ii];
            let mass_score = -0.5 * (ppm / p.mass_sd_ppm).powi(2);
            let (mut iso_score, mut iso_mz_score, mut n_iso) = (0.0, 0.0, 0);
            if let Some(obs) = &q.isotopes {
                let pat = isotope_pattern(fi, n_pk);
                let ratios = pat.ratios();
                let mzs = pat.mz(ion.charge);
                let spacing: Vec<f64> = mzs.iter().map(|m| m - mzs[0]).collect();
                (iso_score, iso_mz_score, n_iso) = isotope_score(obs, &ratios, &spacing, p);
            }
            let prior_score = p.prior.as_ref().map_or(0.0, |w| prior_score(f, w));
            let (group_score, n_group) = if q.partners.is_empty() { (0.0, 0) } else { group_score(f, &q.partners, p) };
            FormulaHit {
                feature: 0,
                rank: 0,
                n_candidates,
                formula: *f,
                ion: ion.name.clone(),
                ion_formula: *fi,
                ion_mz: fi.ion_mz(ion.charge),
                ppm: *ppm,
                score: mass_score + iso_score + iso_mz_score + prior_score + group_score,
                mass_score,
                iso_score,
                iso_mz_score,
                n_iso,
                ms2_score: 0.0,
                ms2_explained: 0.0,
                ms2_n_explained: 0,
                ms2_n_peaks: 0,
                prior_score,
                group_score,
                n_group,
            }
        })
        .collect();
    // MS2 on the best by MS1
    if p.ms2 && !q.ms2.is_empty() {
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        let n2 = hits.len().min(p.ms2_max_candidates.max(1));
        let union = hits[..n2].iter().fold(Formula::new(), |u, h| u.union(&h.ion_formula));
        let frags = fragments(q, &union, p);
        let total_frag: f64 = frags.iter().map(|f| f.intensity).sum();
        let ms2_gain = (1.0 - p.ms2_noise) / p.ms2_noise;
        for h in hits[..n2].iter_mut() {
            let (mut sc, mut expl, mut n_expl) = (0.0, 0.0, 0);
            for fr in &frags {
                let best = fr
                    .decomps
                    .iter()
                    .filter(|(d, _)| d.le(&h.ion_formula))
                    .map(|(_, e)| e.abs())
                    .min_by(|a, b| a.total_cmp(b));
                if let Some(e) = best {
                    sc += fr.weight * (1.0 + ms2_gain * (-0.5 * (e / p.ms2_sd_ppm).powi(2)).exp()).ln();
                    expl += fr.intensity;
                    n_expl += 1;
                }
            }
            h.ms2_score = sc * p.ms2_weight;
            h.ms2_explained = if total_frag > 0.0 { expl / total_frag } else { 0.0 };
            h.ms2_n_explained = n_expl;
            h.score += h.ms2_score;
        }
        for h in hits.iter_mut() {
            h.ms2_n_peaks = frags.len();
        }
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.ppm.abs().total_cmp(&b.ppm.abs())));
    for (r, h) in hits.iter_mut().enumerate() {
        h.rank = r + 1;
    }
    hits
}

/// Rank candidate formulas for each feature; the `top_k` best per feature.
pub fn annotate_formulas(features: &[Feature], run: &LcmsRun, params: &FormulaParams) -> Vec<FormulaHit> {
    group_queries(features, run, params)
        .into_par_iter()
        .enumerate()
        .flat_map_iter(|(i, q)| {
            let mut h = score_query(&q, params);
            h.truncate(params.top_k);
            for x in h.iter_mut() {
                x.feature = i;
            }
            h
        })
        .collect()
}

/// Header of the formula table.
pub fn write_header(w: &mut impl Write) -> io::Result<()> {
    writeln!(
        w,
        "feature_id\tmz\trt\tcharge\trank\tformula\tion\tion_formula\tion_mz\tppm\tscore\tmass_score\tiso_score\tiso_mz_score\tn_iso\tms2_score\tms2_explained\tms2_n_explained\tms2_n_peaks\tprior_score\tgroup_score\tn_group\tn_candidates"
    )
}

/// Rows of the formula table; feature ids `F{first_id + feature}` as in
/// the feature table.
pub fn write_rows(w: &mut impl Write, hits: &[FormulaHit], features: &[Feature], first_id: usize) -> io::Result<()> {
    for h in hits {
        let f = &features[h.feature];
        writeln!(
            w,
            "F{}\t{:.5}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}",
            first_id + h.feature,
            f.mz(),
            f.rt(),
            f.charge,
            h.rank,
            h.formula,
            h.ion,
            h.ion_formula,
            h.ion_mz,
            h.ppm,
            h.score,
            h.mass_score,
            h.iso_score,
            h.iso_mz_score,
            h.n_iso,
            h.ms2_score,
            h.ms2_explained,
            h.ms2_n_explained,
            h.ms2_n_peaks,
            h.prior_score,
            h.group_score,
            h.n_group,
            h.n_candidates,
        )?;
    }
    Ok(())
}

/// One-line description of the parameters, for logs.
pub fn describe(p: &FormulaParams) -> String {
    format!(
        "elements {}, {} ppm, isotopes {}, MS2 {}",
        p.elements,
        p.ppm,
        if p.isotopes { format!("{:?}", p.isotope_source) } else { "off".into() },
        if p.ms2 { "on" } else { "off" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::isotope_pattern;

    fn f(s: &str) -> Formula {
        Formula::parse(s).unwrap()
    }

    #[test]
    fn ion_types() {
        let h = IonType::parse("[M+H]+").unwrap();
        assert_eq!((h.n_mol, h.charge, h.delta), (1, 1, f("H")));
        let glc = f("C6H12O6");
        assert!((h.ion_formula(&glc).ion_mz(1) - 181.070_664_6).abs() < 1e-6);
        assert!((h.neutral_mass(181.070_664_6) - glc.mass()).abs() < 1e-6);
        let w = IonType::parse("[M+H-H2O]+").unwrap();
        assert_eq!(w.delta, f("H").sub(&f("H2O")));
        assert_eq!(IonType::parse("[M-H2O+H]+").unwrap().delta, w.delta);
        let fa = IonType::parse("[M+FA-H]-").unwrap();
        assert_eq!((fa.charge, fa.delta), (-1, f("CHO2")));
        let d = IonType::parse("[2M+Na]+").unwrap();
        assert_eq!((d.n_mol, d.delta), (2, f("Na")));
        let z2 = IonType::parse("[M+2H]2+").unwrap();
        assert_eq!((z2.charge, z2.delta), (2, f("H2")));
        assert_eq!(IonType::parse("[M-2H]2-").unwrap().charge, -2);
        assert_eq!(IonType::parse("[M]+").unwrap().delta, Formula::new());
        assert_eq!(IonType::parse("[M+Na-2H]-").unwrap().delta, f("Na").sub(&f("H2")));
        assert!(IonType::parse("[M+Xx]+").is_none());
        // every common adduct parses, and its mass agrees with adducts.rs
        for pol in [1i8, -1] {
            for a in adducts::common(pol) {
                let t = IonType::parse(a.name).unwrap_or_else(|| panic!("{}", a.name));
                assert_eq!(t.charge, a.charge as i32);
                assert!((t.neutral_mass(400.0) - a.mass(400.0)).abs() < 2e-5, "{}", a.name);
            }
        }
        assert_eq!(IonType::protonated(-2).name, "[M-2H]2-");
    }

    #[test]
    fn m1_ratio_matches_pattern() {
        for s in ["C6H12O6", "C21H26N2S2", "C12H36O6Si6", "C17H19ClN2S"] {
            let x = f(s);
            let r = isotope_pattern(&x, 2).ratios()[1];
            assert!((m1_ratio(&x) - r).abs() < 1e-12, "{s}");
        }
    }

    #[test]
    fn erfc_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-7);
        assert!((norm_cdf(1.959_964) - 0.975).abs() < 2e-7);
        assert!((norm_cdf(-3.0) - 0.001_349_9).abs() < 2e-7);
    }

    fn synthetic_obs(ion: &Formula, z: i32, n: usize, scale: f64) -> IsotopeObs {
        let pat = isotope_pattern(ion, n + 1);
        let r = pat.ratios();
        let mz = pat.mz(z);
        IsotopeObs {
            mz: mz[0],
            peaks: (1..=n)
                .map(|k| IsoPeak {
                    ratio: Some(r[k] * scale),
                    spacing: Some(mz[k] - mz[0]),
                })
                .collect(),
            floor: 1e-4,
            limit: 3e-4,
        }
    }

    #[test]
    fn isotopes_rank_chlorine_compound_first() {
        // chlorpromazine [M+H]+: the Cl isotope pattern singles it out
        let m = f("C17H19ClN2S");
        let ion = IonType::parse("[M+H]+").unwrap();
        let fi = ion.ion_formula(&m);
        let q = Query {
            mz: fi.ion_mz(1) * (1.0 + 1e-6),
            charge: 1,
            ions: vec![ion],
            isotopes: Some(synthetic_obs(&fi, 1, 3, 1.0)),
            ms2: vec![],
            partners: Vec::new(),
        };
        let p = FormulaParams {
            elements: ElementSet::all(),
            ..Default::default()
        };
        let h = score_query(&q, &p);
        assert!(h.len() > 10, "{}", h.len());
        assert_eq!(h[0].formula, m, "{:?}", h.iter().take(3).map(|x| x.formula.hill()).collect::<Vec<_>>());
        // without isotopes it is one of many within 1 ppm
        let mut q2 = q.clone();
        q2.isotopes = None;
        let h2 = score_query(&q2, &p);
        assert!(h2.iter().position(|x| x.formula == m).unwrap() > 0);
    }

    #[test]
    fn adduct_group_partner_favours_consistent_reading() {
        // hexose seen as [M+Na]+ and [M+K]+; the [M+Na]+ feature read as
        // [M+H]+ gives a C8H? formula that explains no partner
        let m = f("C6H12O6");
        let na = IonType::parse("[M+Na]+").unwrap();
        let k = IonType::parse("[M+K]+").unwrap();
        let mz = na.ion_formula(&m).ion_mz(1);
        let q = Query {
            mz,
            charge: 1,
            ions: vec![IonType::protonated(1), na.clone()],
            isotopes: None,
            ms2: vec![],
            partners: vec![Partner {
                mz: k.ion_formula(&m).ion_mz(1),
                ions: vec![IonType::protonated(1), na, k],
            }],
        };
        let p = FormulaParams { prior: None, ..Default::default() };
        let h = score_query(&q, &p);
        assert_eq!(h[0].formula, m, "{:?}", h.iter().take(3).map(|x| (x.formula.hill(), x.ion.clone())).collect::<Vec<_>>());
        assert_eq!(h[0].ion, "[M+Na]+");
        assert_eq!(h[0].n_group, 1);
        assert!(h[0].group_score > 2.0, "{}", h[0].group_score);
        assert!(h.iter().filter(|x| x.ion == "[M+H]+").all(|x| x.n_group == 0));
    }

    #[test]
    fn missing_isotopes_below_limit_cost_little() {
        let p = FormulaParams::default();
        let obs = |limit: f64| IsotopeObs {
            mz: 181.07,
            peaks: vec![IsoPeak { ratio: None, spacing: None }],
            floor: 1e-3,
            limit,
        };
        let score = |t: f64, limit: f64| isotope_score(&obs(limit), &[1.0, t], &[0.0, 1.003], &p).0;
        // expected 0.1% with a 1% detection limit: (almost) free
        assert!(score(0.001, 0.01) > -0.01);
        // expected 7% with a 1% limit: costly, but bounded by the outlier term
        let s = score(0.07, 0.01);
        assert!(s < -3.0 && s >= ISO_OUTLIER.ln() - 1e-9, "{s}");
    }

    #[test]
    fn ms2_explains_fragments() {
        // protonated glucose losing water(s): fragments are subformulas
        let m = f("C6H12O6");
        let ion = IonType::parse("[M+H]+").unwrap();
        let fi = ion.ion_formula(&m);
        let frag = |s: &str| f(s).ion_mz(1);
        let q = Query {
            mz: fi.ion_mz(1),
            charge: 1,
            ions: vec![ion],
            isotopes: None,
            ms2: vec![(frag("C6H11O5"), 100.0), (frag("C6H9O4"), 50.0), (frag("C5H7O3"), 30.0), (frag("C3H5O2"), 20.0)],
            partners: Vec::new(),
        };
        let p = FormulaParams::default();
        let h = score_query(&q, &p);
        let g = h.iter().find(|x| x.formula == m).unwrap();
        assert_eq!(g.ms2_n_explained, 4);
        assert!((g.ms2_explained - 1.0).abs() < 1e-9);
        assert!(h.iter().all(|x| x.ms2_score <= g.ms2_score + 1e-9));
    }

    #[test]
    fn hit_table() {
        let fi = f("C6H13O6");
        let q = Query {
            mz: fi.ion_mz(1),
            charge: 1,
            ions: vec![IonType::protonated(1)],
            isotopes: None,
            ms2: vec![],
            partners: Vec::new(),
        };
        let h = score_query(&q, &FormulaParams::default());
        assert_eq!(h[0].rank, 1);
        let mut buf = Vec::new();
        write_header(&mut buf).unwrap();
        let ncol = String::from_utf8(buf).unwrap().trim_end().split('\t').count();
        assert_eq!(ncol, 23);
    }
}
