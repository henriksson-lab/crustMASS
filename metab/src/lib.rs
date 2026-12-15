//! Untargeted LC-MS/MS metabolomics: feature finding, and later formula
//! annotation, spectral library search and annotation FDR (workstream B of
//! `../ROADMAP.md`).
//!
//! Feature finding:
//! 1. [`traces`]: mass traces over centroided MS1 scans;
//! 2. [`peaks`]: chromatographic peaks within each trace;
//! 3. [`features`]: isotope grouping and MS2 linking;
//! 4. [`adducts`]: adduct grouping into compounds;
//! 5. [`recal`]: per-run m/z recalibration from calibrant ions;
//! 6. [`align`]: alignment across runs and gap filling.
//!
//! Annotation: [`library`] (MassBank, MSP, GNPS and MoNA JSON via
//! [`json`]), [`entropy`] (spectral entropy similarity and Flash entropy
//! search), [`annotate`] with
//! target-decoy q-values ([`decoy`]); molecular
//! formulas from mass, isotopes and MS2: [`formula`], [`formula_score`].

pub mod adducts;
pub mod align;
pub mod annotate;
pub mod entropy;
pub mod decoy;
pub mod features;
pub mod formula;
pub mod formula_score;
pub mod json;
pub mod library;
pub mod peaks;
pub mod recal;
pub mod run;
pub mod speclib;
pub mod structure;
pub mod traces;

use adducts::AdductParams;
use features::{Feature, IsotopeParams};
use peaks::PeakParams;
use run::LcmsRun;
use traces::TraceParams;

#[derive(Debug, Clone, Default)]
pub struct FeatureParams {
    pub traces: TraceParams,
    pub peaks: PeakParams,
    pub isotopes: IsotopeParams,
    pub adducts: AdductParams,
    /// Precursor tolerance for linking MS2 scans, ppm.
    pub ms2_ppm: f64,
    /// Seeds must reach this multiple of the noise level (when
    /// `traces.min_seed_intensity` is not set higher).
    pub seed_snr: f32,
}

impl FeatureParams {
    pub fn new() -> Self {
        Self {
            ms2_ppm: 10.0,
            seed_snr: 3.0,
            ..Default::default()
        }
    }
}

/// Counts from one feature-finding pass.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub noise: f32,
    pub traces: usize,
    pub peaks: usize,
    pub features: usize,
    pub with_isotopes: usize,
    pub with_ms2: usize,
    pub with_adduct: usize,
    pub groups: usize,
}

/// Run feature finding on one run.
pub fn find_features(run: &LcmsRun, p: &FeatureParams) -> (Vec<Feature>, Stats) {
    let noise = traces::noise_level(&run.ms1);
    let mut tp = p.traces.clone();
    tp.min_seed_intensity = tp.min_seed_intensity.max(noise * p.seed_snr);
    let tr = traces::detect(&run.ms1, &tp);
    let pk = peaks::detect_all(&tr, &run.ms1, noise, &p.peaks);
    let npk = pk.len();
    let mut f = features::group_isotopes(pk, &p.isotopes);
    features::link_ms2(&mut f, run, p.ms2_ppm);
    let ann = adducts::group(&f, run.polarity, &p.adducts);
    let groups = ann.iter().flatten().map(|a| a.group + 1).max().unwrap_or(0);
    for (x, a) in f.iter_mut().zip(ann) {
        x.adduct = a;
    }
    let stats = Stats {
        noise,
        traces: tr.len(),
        peaks: npk,
        features: f.len(),
        with_isotopes: f.iter().filter(|x| !x.isotopes.is_empty()).count(),
        with_ms2: f.iter().filter(|x| !x.ms2.is_empty()).count(),
        with_adduct: f.iter().filter(|x| x.adduct.is_some()).count(),
        groups,
    };
    (f, stats)
}

/// Which calibrants recalibrate a run.
#[derive(Debug, Clone, Default)]
pub enum Calibrants {
    /// No recalibration.
    None,
    /// Common background ions of the run's polarity.
    #[default]
    Background,
    /// A given list (for example internal standards).
    List(Vec<recal::Calibrant>),
}

/// Feature finding followed by recalibration: the run's and the features'
/// m/z values are corrected when the calibrants agree on an error.
pub fn find_features_recal(
    run: &mut LcmsRun,
    p: &FeatureParams,
    calibrants: &Calibrants,
    rp: &recal::RecalParams,
) -> (Vec<Feature>, Stats, Option<recal::Calibration>) {
    let (mut f, s) = find_features(run, p);
    let list = match calibrants {
        Calibrants::None => return (f, s, None),
        Calibrants::Background => recal::background(run.polarity),
        Calibrants::List(v) => v.clone(),
    };
    let cal = recal::estimate(&f, run.polarity, &list, rp);
    if let Some(c) = &cal {
        c.apply(run, &mut f);
    }
    (f, s, cal)
}
