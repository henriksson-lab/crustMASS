//! The search of one run: calibration, extraction of all precursors,
//! scoring and q-values.

use log::info;
use rayon::prelude::*;

use crate::calibrate::{median, quantile, rt_features, Curve, RtCorrection};
use crate::fdr;
use crate::features::{self, Context, Features};
use crate::library::Library;
use crate::run::ImRange;
use crate::run::DiaRun;
use crate::search::{select, select_2d, SelectionParams};
use crate::speclib::SpecLib;

#[derive(Debug, Clone)]
pub struct SearchParams {
    /// Targets sampled for calibration.
    pub calibration_targets: usize,
    /// Initial retention time tolerance as a fraction of the gradient.
    pub initial_rt_fraction: f32,
    pub initial_ppm: f32,
    pub initial_ms1_ppm: f32,
    /// Initial ion mobility tolerance (1/K0) around the predicted value,
    /// for data with mobility.
    pub initial_im_tolerance: f32,
    /// Peak detection in retention time and mobility together; mobility
    /// peak width (FWHM, 1/K0).
    pub im_2d: bool,
    pub im_fwhm: f32,
    /// Fragments used per precursor (most intense first).
    pub top_k: usize,
    pub selection: SelectionParams,
    pub peak_length: usize,
    pub train_fdr: f32,
    pub iterations: usize,
    /// The retention time tolerance after calibration is this many times
    /// the 95% quantile of the identifications' deviations.
    pub rt_factor: f32,
    /// Score with a cross-fitted MLP after the LDA rounds.
    pub mlp: bool,
    /// Ridge penalty of the retention time correction; 0 disables it.
    pub rt_ridge: f64,
    /// Which targets the MLP is trained on.
    pub mlp_train: MlpTrain,
    pub mlp_hidden: Vec<usize>,
    /// Networks per fold, trained from different initialisations; their
    /// logits are averaged (training is otherwise sensitive to the seed).
    pub mlp_ensemble: usize,
    /// First initialisation seed of the ensemble.
    pub mlp_seed: u64,
    /// MLP rounds trained on the targets at `self_train_fdr` under the
    /// best score so far.
    pub mlp_self_rounds: usize,
    pub self_train_fdr: f32,
    /// Rescore with feature `explained_fraction` after a first scoring.
    pub explained: bool,
    pub initial_score: InitialScore,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            calibration_targets: 150000,
            initial_rt_fraction: 0.5,
            initial_ppm: 15.0,
            initial_ms1_ppm: 15.0,
            initial_im_tolerance: 0.06,
            im_2d: true,
            im_fwhm: 0.02,
            top_k: 12,
            selection: SelectionParams::default(),
            peak_length: 5,
            train_fdr: 0.01,
            iterations: 5,
            rt_factor: 3.0,
            mlp: true,
            rt_ridge: 10.0,
            mlp_train: MlpTrain::Auto,
            mlp_hidden: vec![64, 32],
            mlp_ensemble: 5,
            mlp_seed: 1,
            mlp_self_rounds: 8,
            self_train_fdr: 0.05,
            explained: false,
            initial_score: InitialScore::Combined,
        }
    }
}

/// The score the semi-supervised rounds start from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum InitialScore {
    /// The candidate selection score.
    Selection,
    /// A fixed sum of standardised features (`COMBINED_INITIAL`). Separates
    /// far better at high specificity, which matters when few library
    /// precursors are present (timsTOF HYE at 1:65 dilution: 49% of the
    /// DIA-NN identifications above the 99.9th decoy percentile, against
    /// 10% for the selection score).
    Combined,
}

/// Features and signs of the combined initial score.
const COMBINED_INITIAL: &[(&str, f64)] = &[
    ("cosine", 1.0),
    ("correlation", 1.0),
    ("top6_correlation", 1.0),
    ("ms1_log_intensity", 1.0),
    ("observed_predicted_fraction", 1.0),
    ("fraction_observed", 1.0),
    ("fraction_persistent", 1.0),
    ("rt_deviation", -1.0),
    ("im_spread", -1.0),
    ("ms1_correlation", 1.0),
    ("delta_selection_score", 1.0),
];

/// Training targets of the MLP (decoys are always all decoys).
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum MlpTrain {
    /// Both below, keeping the one with more identifications.
    Auto,
    /// The best candidate of every target.
    All,
    /// Targets passing the training FDR under the linear score.
    Confident,
}

/// The calibration in effect.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Calibration {
    pub rt: Curve,
    pub rt_tolerance: f32,
    pub ppm: f32,
    pub ms1_ppm: f32,
    pub fragment_offset: f32,
    pub ms1_offset: f32,
    pub rt_correction: Option<RtCorrection>,
    /// Data with ion mobility: observed 1/K0 = a + b * predicted (from the
    /// library CCS), and the tolerance around it.
    pub im: Option<(f32, f32)>,
    pub im_tolerance: f32,
}

impl Calibration {
    /// Predicted 1/K0 of precursor `i` from its library CCS, uncalibrated.
    /// A decoy gets its target's.
    pub fn predicted_im(lib: &Library, sl: &SpecLib, i: usize) -> f32 {
        let t = lib.precursors[i].target.map_or(i, |t| t as usize);
        let pr = &lib.precursors[t];
        crate::chem::ccs_to_mobility(sl.ccs[i] as f64, pr.charge, pr.mz as f64) as f32
    }

    /// Expected 1/K0 of precursor `i`, if the data have mobility.
    pub fn expected_im(&self, lib: &Library, sl: &SpecLib, i: usize) -> Option<f32> {
        self.im.map(|(a, b)| a + b * Self::predicted_im(lib, sl, i))
    }

    /// The mobility range searched for precursor `i`.
    pub fn im_range(&self, lib: &Library, sl: &SpecLib, i: usize) -> ImRange {
        self.expected_im(lib, sl, i).map(|m| (m - self.im_tolerance, m + self.im_tolerance))
    }

    /// Expected retention time of precursor `i`. A decoy gets its target's,
    /// as it has its target's prediction.
    pub fn expected_rt(&self, lib: &Library, sl: &SpecLib, i: usize) -> f32 {
        let base = self.rt.eval(sl.rt[i]);
        match &self.rt_correction {
            None => base,
            Some(c) => {
                let t = lib.precursors[i].target.map_or(i, |t| t as usize);
                let pep = &lib.peptides[lib.precursors[t].peptide as usize];
                base + c.eval(&rt_features(pep, c.n_mods, base))
            }
        }
    }
}

/// One scored candidate.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Scored {
    pub precursor: u32,
    pub features: Features,
}

/// The result for one precursor: its best candidate.
#[derive(Debug, Clone)]
pub struct PrecursorResult {
    pub precursor: u32,
    pub decoy: bool,
    pub rt: f32,
    pub score: f32,
    pub q: f32,
    pub quantity: f32,
    pub features: Vec<f32>,
}

/// The isolation window of each precursor (closest center among the
/// windows containing it).
fn assign_windows(run: &DiaRun, lib: &Library) -> Vec<Option<u32>> {
    lib.precursors
        .iter()
        .map(|p| {
            run.windows_for(p.mz)
                .min_by(|a, b| {
                    let c = |k: usize| ((run.windows[k].lower + run.windows[k].upper) / 2.0 - p.mz).abs();
                    c(*a).total_cmp(&c(*b))
                })
                .map(|k| k as u32)
        })
        .collect()
}

/// Selection fragments of precursor `i`: the `top_k` most intense,
/// without b1, b2, y1 and y2 (as alphadia-search-rs: they add signal at many
/// wrong retention times).
fn selection_fragments(sl: &SpecLib, i: usize, top_k: usize) -> (Vec<f32>, Vec<f32>) {
    let r = sl.fragments(i);
    let mut mz = Vec::new();
    let mut int = Vec::new();
    for k in r {
        if sl.frag_kind[k].number <= 2 {
            continue;
        }
        mz.push(sl.frag_mz[k]);
        int.push(sl.frag_intensity[k]);
        if mz.len() == top_k {
            break;
        }
    }
    (mz, int)
}

/// Candidates of the given precursors with their features.
#[allow(clippy::too_many_arguments)]
fn extract(run: &DiaRun, lib: &Library, sl: &SpecLib, windows: &[Option<u32>], which: &[usize], cal: &Calibration, p: &SearchParams, cycle: f32, collect_errors: bool) -> Vec<Scored> {
    which
        .par_iter()
        .flat_map_iter(|&i| {
            let mut out = Vec::new();
            let Some(w) = windows[i] else { return out };
            let scans = &run.ms2[w as usize];
            let pr = &lib.precursors[i];
            let (mz, int) = selection_fragments(sl, i, p.top_k);
            if mz.len() < 3 {
                return out;
            }
            let rt = cal.expected_rt(lib, sl, i);
            let mut sel = p.selection.clone();
            sel.ppm = cal.ppm;
            sel.rt_tolerance = cal.rt_tolerance;
            let shifted: Vec<f32> = mz.iter().map(|m| m * (1.0 + cal.fragment_offset * 1e-6)).collect();
            let ctx = Context {
                ms2: scans,
                ms1: &run.ms1,
                ppm: cal.ppm,
                ms1_ppm: cal.ms1_ppm,
                fragment_offset: cal.fragment_offset,
                ms1_offset: cal.ms1_offset,
                peak_length: p.peak_length,
                collect_errors,
                im: cal.im_range(lib, sl, i),
                expected_im: cal.expected_im(lib, sl, i),
            };
            let len = lib.peptides[pr.peptide as usize].sequence.len();
            let cands = match ctx.im {
                Some(r) if scans.has_mobility() && p.im_2d => select_2d(scans, rt, &shifted, &int, &sel, cycle, r, p.im_fwhm),
                _ => select(scans, rt, &shifted, &int, &sel, cycle, ctx.im),
            };
            for (k, c) in cands.iter().enumerate() {
                // the best score among the other candidates
                let next = cands.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, o)| o.score).fold(0f32, f32::max);
                // a candidate with an apex mobility: features within a peak
                // width of it
                let ctx = match c.im {
                    Some(m) => Context { im: Some((m - p.im_fwhm, m + p.im_fwhm)), ..ctx },
                    None => ctx,
                };
                let f = features::compute(&ctx, c.apex, c.score, next, c.rank, pr.mz, pr.charge, len, &mz, &int, rt);
                out.push(Scored { precursor: i as u32, features: f });
            }
            out
        })
        .collect()
}

/// Semi-supervised scoring over candidates: each round picks the best
/// candidate per precursor by the current score, computes q-values, fits
/// an LDA on targets below `train_fdr` against decoys, and rescores every
/// candidate. Returns the best candidate per precursor with score and q.
pub fn score(cands: &[Scored], lib: &Library, p: &SearchParams) -> Vec<PrecursorResult> {
    if cands.is_empty() {
        return Vec::new();
    }
    // features constant over all candidates (e.g. `im_deviation` without
    // ion mobility) are left out, so they do not change the models
    let keep: Vec<usize> = (0..cands[0].features.values.len()).filter(|&j| cands.iter().any(|c| c.features.values[j] != cands[0].features.values[j])).collect();
    let mut x: Vec<Vec<f32>> = cands.iter().map(|c| keep.iter().map(|&j| c.features.values[j]).collect()).collect();
    fdr::standardise(&mut x);
    let nf = x[0].len();
    let mut w = vec![0f64; nf];
    let initial: &[(&str, f64)] = match p.initial_score {
        InitialScore::Selection => &[("selection_score", 1.0)],
        InitialScore::Combined => COMBINED_INITIAL,
    };
    for (name, sign) in initial {
        if let Some(j) = features::NAMES.iter().position(|n| n == name).and_then(|j| keep.iter().position(|&k| k == j)) {
            w[j] = *sign;
        }
    }
    let mut best: Vec<usize> = Vec::new();
    let mut scores = vec![0f32; x.len()];
    for round in 0..=p.iterations {
        scores = x.iter().map(|r| r.iter().zip(&w).map(|(a, b)| *a as f64 * b).sum::<f64>() as f32).collect();
        // best candidate per precursor
        let mut by: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for (k, c) in cands.iter().enumerate() {
            let e = by.entry(c.precursor).or_insert(k);
            if scores[k] > scores[*e] {
                *e = k;
            }
        }
        best = by.into_values().collect();
        best.sort();
        if round == p.iterations {
            break;
        }
        let decoy: Vec<bool> = best.iter().map(|&k| lib.precursors[cands[k].precursor as usize].is_decoy()).collect();
        let s: Vec<f32> = best.iter().map(|&k| scores[k]).collect();
        let q = fdr::qvalues(&s, &decoy);
        // targets at the training FDR; when there are too few (weak
        // initial score), the first rounds take them at 10%, or the 100
        // best-scoring targets
        let at = |t: f32| -> Vec<usize> { best.iter().zip(&q).zip(&decoy).filter(|((_, q), d)| !**d && **q <= t).map(|((k, _), _)| *k).collect() };
        let mut pos = at(p.train_fdr);
        if pos.len() < 100 {
            pos = at(0.1);
        }
        if pos.len() < 100 {
            let mut t: Vec<usize> = best.iter().zip(&decoy).filter(|(_, d)| !**d).map(|(k, _)| *k).collect();
            t.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
            t.truncate(100);
            pos = t;
        }
        let neg: Vec<usize> = best.iter().zip(&decoy).filter(|(_, d)| **d).map(|(k, _)| *k).collect();
        info!("scoring round {round}: {} targets at {} FDR for training, {} decoys", pos.len(), p.train_fdr, neg.len());
        if pos.len() < 20 || neg.len() < 20 {
            break;
        }
        match fdr::lda(&x, &pos, &neg) {
            Some(v) => w = v,
            None => break,
        }
    }
    if p.mlp {
        let decoy: Vec<bool> = best.iter().map(|&k| lib.precursors[cands[k].precursor as usize].is_decoy()).collect();
        let count = |sc: &[f32], best: &[usize]| {
            let d: Vec<bool> = best.iter().map(|&k| lib.precursors[cands[k].precursor as usize].is_decoy()).collect();
            let q = fdr::qvalues(&best.iter().map(|&k| sc[k]).collect::<Vec<_>>(), &d);
            q.iter().zip(&d).filter(|(q, d)| !**d && **q <= p.train_fdr).count()
        };
        let q = fdr::qvalues(&best.iter().map(|&k| scores[k]).collect::<Vec<_>>(), &decoy);
        let mut pos: Vec<usize> = best.iter().zip(&q).zip(&decoy).filter(|((_, q), d)| !**d && **q <= p.train_fdr).map(|((k, _), _)| *k).collect();
        if pos.len() < 100 {
            pos = best.iter().zip(&q).zip(&decoy).filter(|((_, q), d)| !**d && **q <= 0.1).map(|((k, _), _)| *k).collect();
        }
        let neg: Vec<usize> = best.iter().zip(&decoy).filter(|(_, d)| **d).map(|(k, _)| *k).collect();
        let mut before = count(&scores, &best);
        // two training sets: confident targets (robust when most targets
        // are absent) and all targets (Percolator / alphaDIA style, better
        // when the confident set is small); the one giving more
        // identifications is kept
        let all_t: Vec<usize> = best.iter().zip(&decoy).filter(|(_, d)| !**d).map(|(k, _)| *k).collect();
        let sets: Vec<(&str, &Vec<usize>)> = match p.mlp_train {
            MlpTrain::Auto => vec![("confident targets", &pos), ("all targets", &all_t)],
            MlpTrain::All => vec![("all targets", &all_t)],
            MlpTrain::Confident => vec![("confident targets", &pos)],
        };
        for (name, tset) in sets {
            if tset.len() < 50 {
                continue;
            }
            let ms = mlp_scores(&x, cands, lib, tset, &neg, &p.mlp_hidden, p.mlp_ensemble, p.mlp_seed);
            let mbest = best_per_precursor(cands, &ms);
            let after = count(&ms, &mbest);
            info!("MLP on {name}: {after} targets at {} FDR (current best: {})", p.train_fdr, before.max(0));
            if after > before {
                before = after;
                scores = ms;
                best = mbest;
            }
        }
        // self-training: targets at a looser FDR under the best score so
        // far as positives (at low prevalence neither the linear score's
        // confident set nor all targets is a good positive set)
        for it in 0..p.mlp_self_rounds {
            let d: Vec<bool> = best.iter().map(|&k| lib.precursors[cands[k].precursor as usize].is_decoy()).collect();
            let q = fdr::qvalues(&best.iter().map(|&k| scores[k]).collect::<Vec<_>>(), &d);
            let tset: Vec<usize> = best.iter().zip(&q).zip(&d).filter(|((_, q), d)| !**d && **q <= p.self_train_fdr).map(|((k, _), _)| *k).collect();
            if tset.len() < 50 {
                break;
            }
            let ms = mlp_scores(&x, cands, lib, &tset, &neg, &p.mlp_hidden, p.mlp_ensemble, p.mlp_seed);
            let mbest = best_per_precursor(cands, &ms);
            let after = count(&ms, &mbest);
            info!("MLP self-training {it} on {} targets at {} FDR: {after} targets at {} FDR (current best: {})", tset.len(), p.self_train_fdr, p.train_fdr, before.max(0));
            if after <= before {
                break;
            }
            before = after;
            scores = ms;
            best = mbest;
        }
    }
    // target-decoy competition: of a target and its decoy, the better one
    // is kept
    let mut pair_best: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for &k in &best {
        let pr = cands[k].precursor;
        let pair = lib.precursors[pr as usize].target.unwrap_or(pr);
        let e = pair_best.entry(pair).or_insert(k);
        if scores[k] > scores[*e] {
            *e = k;
        }
    }
    let kept: std::collections::HashSet<usize> = pair_best.into_values().collect();
    let decoy: Vec<bool> = best.iter().map(|&k| lib.precursors[cands[k].precursor as usize].is_decoy()).collect();
    let survivors: Vec<usize> = (0..best.len()).filter(|&j| kept.contains(&best[j])).collect();
    let sq = fdr::qvalues(&survivors.iter().map(|&j| scores[best[j]]).collect::<Vec<_>>(), &survivors.iter().map(|&j| decoy[j]).collect::<Vec<_>>());
    let mut q = vec![1.0f32; best.len()];
    for (j, qv) in survivors.iter().zip(sq) {
        q[*j] = qv;
    }
    best.iter()
        .zip(q)
        .zip(decoy)
        .map(|((&k, q), d)| PrecursorResult {
            precursor: cands[k].precursor,
            decoy: d,
            rt: cands[k].features.rt,
            score: scores[k],
            q,
            quantity: cands[k].features.quantity,
            features: cands[k].features.values.clone(),
        })
        .collect()
}

fn best_per_precursor(cands: &[Scored], scores: &[f32]) -> Vec<usize> {
    let mut by: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for (k, c) in cands.iter().enumerate() {
        let e = by.entry(c.precursor).or_insert(k);
        if scores[k] > scores[*e] {
            *e = k;
        }
    }
    let mut best: Vec<usize> = by.into_values().collect();
    best.sort();
    best
}

/// Cross-fitted MLP scores of all candidates: precursors (with their
/// target-decoy partner) are split into two folds; a network trained on
/// the confident targets (`pos`, label 1) and decoys (`neg`, label 0) of
/// one fold, with the classes weighted to equal total weight, scores every
/// candidate of the other.
fn mlp_scores(x: &[Vec<f32>], cands: &[Scored], lib: &Library, pos: &[usize], neg: &[usize], hidden: &[usize], ensemble: usize, seed0: u64) -> Vec<f32> {
    let fold = |k: usize| {
        let pr = cands[k].precursor;
        let pair = lib.precursors[pr as usize].target.unwrap_or(pr) as u64;
        (crate::mlp::Rng::new(pair).next_u64() & 1) as usize
    };
    let mut nets = Vec::new();
    for f in 0..2 {
        // at most MAX_TRAIN rows of each class (a deterministic sample)
        const MAX_TRAIN: usize = 150_000;
        let sample = |v: Vec<usize>| -> Vec<usize> {
            if v.len() <= MAX_TRAIN {
                return v;
            }
            let mut v = v;
            crate::mlp::Rng::new(17 + f as u64).shuffle(&mut v);
            v.truncate(MAX_TRAIN);
            v
        };
        let p = sample(pos.iter().copied().filter(|&k| fold(k) != f).collect());
        let n = sample(neg.iter().copied().filter(|&k| fold(k) != f).collect());
        let wp = (n.len() as f32 / p.len().max(1) as f32).max(1.0);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut ws = Vec::new();
        for &k in &p {
            xs.push(x[k].clone());
            ys.push(1.0);
            ws.push(wp);
        }
        for &k in &n {
            xs.push(x[k].clone());
            ys.push(0.0);
            ws.push(1.0);
        }
        info!("MLP fold {f}: {} targets (weight {wp:.1}), {} decoys, {} networks", p.len(), n.len(), ensemble.max(1));
        let fold_nets: Vec<crate::mlp::Mlp> = (0..ensemble.max(1) as u64)
            .map(|seed| crate::mlp::Mlp::train(&xs, &ys, &ws, &crate::mlp::TrainParams { hidden: hidden.to_vec(), seed: seed0 + seed, ..Default::default() }))
            .collect();
        nets.push(fold_nets);
    }
    (0..x.len())
        .into_par_iter()
        .map(|k| {
            let ns = &nets[fold(k)];
            ns.iter().map(|n| n.logit(&x[k])).sum::<f32>() / ns.len() as f32
        })
        .collect()
}

/// Search a run.
pub fn search(run: &DiaRun, lib: &Library, sl: &SpecLib, p: &SearchParams) -> (Calibration, Vec<PrecursorResult>) {
    let mut windows = assign_windows(run, lib);
    // target-decoy competition needs both members of a pair searchable: a
    // target whose decoy is outside every window (or has too few
    // fragments) would otherwise win unopposed, and the reverse
    let searchable = |i: usize, w: &[Option<u32>]| w[i].is_some() && selection_fragments(sl, i, p.top_k).0.len() >= 3;
    let ok: Vec<bool> = (0..lib.precursors.len()).into_par_iter().map(|i| searchable(i, &windows)).collect();
    let mut dropped = 0usize;
    for i in 0..lib.precursors.len() {
        if let Some(t) = lib.precursors[i].target {
            let t = t as usize;
            if ok[i] != ok[t] {
                dropped += 1;
                windows[i] = None;
                windows[t] = None;
            }
        }
    }
    info!("{dropped} target-decoy pairs with only one member searchable left out");
    let (rt_min, rt_max) = run.ms2.iter().filter(|s| !s.is_empty()).fold((f32::MAX, 0f32), |a, s| (a.0.min(s.rt[0]), a.1.max(*s.rt.last().unwrap())));
    let mut diffs: Vec<f32> = run.ms2.iter().flat_map(|s| s.rt.windows(2).map(|w| w[1] - w[0])).collect();
    let cycle = median(&mut diffs).max(1e-3);
    info!("gradient {rt_min:.1}..{rt_max:.1} s, cycle {cycle:.3} s, {} of {} precursors in a window", windows.iter().filter(|w| w.is_some()).count(), windows.len());

    let mut cal = Calibration {
        rt: Curve::linear(0.0, rt_min, 1.0, rt_max),
        rt_tolerance: p.initial_rt_fraction * (rt_max - rt_min),
        ppm: p.initial_ppm,
        ms1_ppm: p.initial_ms1_ppm,
        fragment_offset: 0.0,
        ms1_offset: 0.0,
        rt_correction: None,
        im: run.ms2.iter().any(|s| s.has_mobility()).then_some((0.0, 1.0)),
        im_tolerance: p.initial_im_tolerance,
    };

    // calibration: evenly spaced targets with their decoys
    let targets: Vec<usize> = (0..lib.precursors.len()).filter(|&i| !lib.precursors[i].is_decoy() && windows[i].is_some()).collect();
    let sample_of = |n: usize| -> Vec<usize> {
        let step = (targets.len() / n.max(1)).max(1);
        let sample: std::collections::HashSet<u32> = targets.iter().step_by(step).map(|&i| i as u32).collect();
        (0..lib.precursors.len())
            .filter(|&i| {
                let pr = &lib.precursors[i];
                sample.contains(&(i as u32)) || pr.target.is_some_and(|t| sample.contains(&t))
            })
            .collect()
    };
    let mut n_sample = p.calibration_targets;
    let mut which = sample_of(n_sample);
    let mut pass = 0;
    let mut retries = 0;
    while pass < 2 {
        let cands = extract(run, lib, sl, &windows, &which, &cal, p, cycle, true);
        let res = score(&cands, lib, p);
        let good: Vec<&PrecursorResult> = res.iter().filter(|r| !r.decoy && r.q <= 0.01).collect();
        info!("calibration pass {pass}: {} candidates, {} of {} precursors at 1% FDR", cands.len(), good.len(), res.len());
        // too few identifications to calibrate on (few library targets
        // present, e.g. low input or short gradients): a larger sample
        if pass == 0 && good.len() < 200 && retries < 3 && n_sample < targets.len() {
            n_sample *= 4;
            retries += 1;
            info!("calibration: sample enlarged to {n_sample} targets");
            which = sample_of(n_sample);
            continue;
        }
        pass += 1;
        if good.len() < 50 {
            break;
        }
        let pts: Vec<(f32, f32)> = good.iter().map(|r| (sl.rt[r.precursor as usize], r.rt)).collect();
        if let Some(curve) = Curve::fit(&pts, 50.max(pts.len() / 40)) {
            // residual correction, cross-fitted in two halves for an honest
            // tolerance, then refitted on all
            let n_mods = lib.modifications.len();
            let x: Vec<Vec<f64>> = good
                .iter()
                .zip(&pts)
                .map(|(r, (px, _))| rt_features(&lib.peptides[lib.precursors[r.precursor as usize].peptide as usize], n_mods, curve.eval(*px)))
                .collect();
            let resid: Vec<f64> = pts.iter().map(|(px, y)| (y - curve.eval(*px)) as f64).collect();
            let mut res_rt: Vec<f32> = resid.iter().map(|e| e.abs() as f32).collect();
            let before = quantile(&mut res_rt.clone(), 0.95);
            cal.rt_correction = None;
            if p.rt_ridge > 0.0 && good.len() >= 200 {
                let mut cross = Vec::with_capacity(good.len());
                for half in 0..2 {
                    let tr: Vec<usize> = (0..good.len()).filter(|k| k % 2 != half).collect();
                    let c = RtCorrection::fit(&tr.iter().map(|&k| x[k].clone()).collect::<Vec<_>>(), &tr.iter().map(|&k| resid[k]).collect::<Vec<_>>(), n_mods, p.rt_ridge);
                    if let Some(c) = c {
                        cross.extend((0..good.len()).filter(|k| k % 2 == half).map(|k| (resid[k] - c.eval(&x[k]) as f64).abs() as f32));
                    }
                }
                if cross.len() == good.len() {
                    let after = quantile(&mut cross.clone(), 0.95);
                    info!("rt correction: |residual| q95 {before:.1} s -> {after:.1} s (cross-fitted)");
                    if after < before {
                        cal.rt_correction = RtCorrection::fit(&x, &resid, n_mods, p.rt_ridge);
                        res_rt = cross;
                    }
                }
            }
            cal.rt = curve;
            cal.rt_tolerance = (p.rt_factor * quantile(&mut res_rt, 0.95)).max(5.0 * cycle);
        }
        // errors of the best candidate (the one with the scored rt)
        let best_rt: std::collections::HashMap<u32, f32> = good.iter().map(|r| (r.precursor, r.rt)).collect();
        let mut fe: Vec<f32> = Vec::new();
        let mut me: Vec<f32> = Vec::new();
        for c in &cands {
            if best_rt.get(&c.precursor) == Some(&c.features.rt) {
                fe.extend(&c.features.fragment_errors);
                me.extend(c.features.ms1_error);
            }
        }
        // offsets from all matched fragments of the identifications; the
        // tolerance from their intensity-weighted mean deviation (feature
        // `fragment_ppm`), which noise matches inflate less
        if fe.len() > 100 {
            cal.fragment_offset = median(&mut fe.clone());
            let k = features::NAMES.iter().position(|n| *n == "fragment_ppm").unwrap();
            let mut dev: Vec<f32> = good.iter().map(|r| r.features[k]).collect();
            cal.ppm = (4.0 * median(&mut dev)).clamp(2.0, p.initial_ppm);
        }
        // mobility: observed against predicted, by least squares
        if cal.im.is_some() {
            let pts: Vec<(f32, f32)> = cands
                .iter()
                .filter(|c| best_rt.get(&c.precursor) == Some(&c.features.rt))
                .filter_map(|c| c.features.mobility.map(|m| (Calibration::predicted_im(lib, sl, c.precursor as usize), m)))
                .collect();
            if pts.len() > 50 {
                let n = pts.len() as f64;
                let (mx, my) = (pts.iter().map(|p| p.0 as f64).sum::<f64>() / n, pts.iter().map(|p| p.1 as f64).sum::<f64>() / n);
                let sxy: f64 = pts.iter().map(|p| (p.0 as f64 - mx) * (p.1 as f64 - my)).sum();
                let sxx: f64 = pts.iter().map(|p| (p.0 as f64 - mx).powi(2)).sum();
                let b = if sxx > 0.0 { sxy / sxx } else { 1.0 };
                let a = my - b * mx;
                cal.im = Some((a as f32, b as f32));
                let mut dev: Vec<f32> = pts.iter().map(|p| (p.1 - (a as f32 + b as f32 * p.0)).abs()).collect();
                cal.im_tolerance = (4.0 * median(&mut dev)).clamp(0.01, p.initial_im_tolerance);
            }
        }
        if me.len() > 50 {
            cal.ms1_offset = median(&mut me.clone());
            let mut dev: Vec<f32> = me.iter().map(|e| (e - cal.ms1_offset).abs()).collect();
            cal.ms1_ppm = (4.0 * median(&mut dev)).clamp(4.0, p.initial_ms1_ppm);
        }
        info!(
            "calibration: rt tolerance {:.1} s, fragment {:.2} +- {:.1} ppm, ms1 {:.2} +- {:.1} ppm, mobility {:?} +- {:.3}",
            cal.rt_tolerance, cal.fragment_offset, cal.ppm, cal.ms1_offset, cal.ms1_ppm, cal.im, cal.im_tolerance
        );
    }

    let all: Vec<usize> = (0..lib.precursors.len()).collect();
    let mut cands = extract(run, lib, sl, &windows, &all, &cal, p, cycle, false);
    info!("main pass: {} candidates", cands.len());
    // development: keep the candidates for `massdia rescore`
    if let Ok(path) = std::env::var("MASSDIA_DUMP_CANDIDATES") {
        match std::fs::File::create(&path).map(std::io::BufWriter::new) {
            Ok(f) => match bincode::serialize_into(f, &cands) {
                Ok(()) => info!("candidates written to {path}"),
                Err(e) => log::warn!("candidates not written: {e}"),
            },
            Err(e) => log::warn!("candidates not written: {e}"),
        }
    }
    let mut res = score(&cands, lib, p);
    if p.explained {
        explained(&mut cands, &res, lib, sl, &windows, p, cal.ppm);
        res = score(&cands, lib, p);
    }
    (cal, res)
}

/// Feature `explained_fraction`: the predicted-intensity-weighted fraction
/// of a candidate's selection fragments that are also fragments of a
/// confident identification (q <= 1%, another precursor and not its
/// target-decoy partner) in the same isolation window with its apex within
/// a peak width in retention time (and mobility). Chance matches of absent
/// precursors often borrow the fragments of a co-eluting peptide.
fn explained(cands: &mut [Scored], res: &[PrecursorResult], lib: &Library, sl: &SpecLib, windows: &[Option<u32>], p: &SearchParams, ppm: f32) {
    let k = features::NAMES.iter().position(|n| *n == "explained_fraction").unwrap();
    let ids: std::collections::HashMap<u32, f32> = res.iter().filter(|r| !r.decoy && r.q <= 0.01).map(|r| (r.precursor, r.rt)).collect();
    // identifications per window, sorted by apex retention time
    let n_win = windows.iter().flatten().max().map_or(0, |w| *w as usize + 1);
    let mut by_win: Vec<Vec<(f32, Option<f32>, u32, Vec<f32>)>> = vec![Vec::new(); n_win];
    for c in cands.iter() {
        if ids.get(&c.precursor) == Some(&c.features.rt) {
            if let Some(w) = windows[c.precursor as usize] {
                let (mz, _) = selection_fragments(sl, c.precursor as usize, p.top_k);
                by_win[w as usize].push((c.features.rt, c.features.mobility, c.precursor, mz));
            }
        }
    }
    for v in &mut by_win {
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v.dedup_by_key(|e| e.2);
    }
    let rt_w = p.selection.fwhm;
    let pair = |i: u32| lib.precursors[i as usize].target.unwrap_or(i);
    cands.par_iter_mut().for_each(|c| {
        let Some(w) = windows[c.precursor as usize] else { return };
        let v = &by_win[w as usize];
        let lo = v.partition_point(|e| e.0 < c.features.rt - rt_w);
        let me = pair(c.precursor);
        let near: Vec<&Vec<f32>> = v[lo..]
            .iter()
            .take_while(|e| e.0 <= c.features.rt + rt_w)
            .filter(|e| pair(e.2) != me)
            .filter(|e| match (e.1, c.features.mobility) {
                (Some(a), Some(b)) => (a - b).abs() <= p.im_fwhm,
                _ => true,
            })
            .map(|e| &e.3)
            .collect();
        if near.is_empty() {
            return;
        }
        let (mz, int) = selection_fragments(sl, c.precursor as usize, p.top_k);
        let total: f32 = int.iter().sum();
        let shared: f32 = mz
            .iter()
            .zip(&int)
            .filter(|(m, _)| near.iter().any(|f| f.iter().any(|g| (g - *m).abs() <= *m * ppm * 1e-6)))
            .map(|(_, i)| i)
            .sum();
     
        if total > 0.0 {
            c.features.values[k] = shared / total;
        }
    });
}

/// The observed retention time and fragment intensities of a passing
/// precursor (target or decoy), for library refinement.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Empirical {
    pub precursor: u32,
    pub decoy: bool,
    pub rt: f32,
    pub score: f32,
    pub q: f32,
    /// Per library fragment of the precursor (same order), summed over the
    /// apex +- 2 scans.
    pub intensity: Vec<f32>,
}

/// The empirical data of one run.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EmpiricalRun {
    pub rt_min: f32,
    pub rt_max: f32,
    pub calibration: Calibration,
    pub entries: Vec<Empirical>,
}

impl EmpiricalRun {
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let f = std::io::BufWriter::new(std::fs::File::create(path)?);
        bincode::serialize_into(f, self).map_err(std::io::Error::other)
    }
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let f = std::io::BufReader::new(std::fs::File::open(path)?);
        bincode::deserialize_from(f).map_err(std::io::Error::other)
    }
}

/// Empirical data of the precursors with q <= `max_q` (the winners of
/// target-decoy competition, so decoys are selected as targets are).
pub fn empirical(run: &DiaRun, lib: &Library, sl: &SpecLib, cal: &Calibration, res: &[PrecursorResult], max_q: f32) -> EmpiricalRun {
    let (rt_min, rt_max) = run.ms2.iter().filter(|s| !s.is_empty()).fold((f32::MAX, 0f32), |a, s| (a.0.min(s.rt[0]), a.1.max(*s.rt.last().unwrap())));
    let entries = res
        .par_iter()
        .filter(|r| r.q <= max_q)
        .filter_map(|r| {
            let i = r.precursor as usize;
            let pr = &lib.precursors[i];
            let w = run.windows_for(pr.mz).min_by(|a, b| {
                let c = |k: usize| ((run.windows[k].lower + run.windows[k].upper) / 2.0 - pr.mz).abs();
                c(*a).total_cmp(&c(*b))
            })?;
            let scans = &run.ms2[w];
            if scans.is_empty() {
                return None;
            }
            let apex = scans.rt.partition_point(|t| *t < r.rt).min(scans.len() - 1);
            let (lo, hi) = (apex.saturating_sub(2), (apex + 3).min(scans.len()));
            let im = cal.im_range(lib, sl, i);
            let intensity = sl
                .fragments(i)
                .map(|k| {
                    let m = sl.frag_mz[k] * (1.0 + cal.fragment_offset * 1e-6);
                    (lo..hi).map(|s| scans.intensity_at_im(s, m, m * cal.ppm * 1e-6, im)).sum()
                })
                .collect();
            Some(Empirical { precursor: r.precursor, decoy: r.decoy, rt: r.rt, score: r.score, q: r.q, intensity })
        })
        .collect();
    EmpiricalRun { rt_min, rt_max, calibration: cal.clone(), entries }
}
