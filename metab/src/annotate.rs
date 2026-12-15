//! Library annotation of features by their MS2 scans: Flash entropy search
//! (see [`crate::entropy`]) against a [`Library`], polarity matched, with
//! optional decoy spectra (see [`crate::decoy`]) for q-values.

use std::io::{self, Write};

use rayon::prelude::*;

use crate::decoy::{compound_ids, compound_key, make_decoys, DecoyMethod, DecoyParams, FdrMethod, QValues, QueryScores};
use crate::entropy::{clean_spectrum, CleanParams, FlashIndex, Hit, Peaks, Scratch, SearchMode};
use crate::features::Feature;
use crate::library::Library;
use crate::run::LcmsRun;

#[derive(Debug, Clone)]
pub struct AnnotateParams {
    /// Precursor tolerance for identity search, ppm.
    pub precursor_ppm: f64,
    /// Fragment tolerance, Da (at most 0.024 with the default cleaning).
    pub ms2_da: f32,
    /// Fragments above precursor m/z minus this are removed (negative: keep).
    pub precursor_removal_da: f64,
    /// Fragments below this fraction of the base peak are removed.
    pub noise: f32,
    /// Fragments closer than this are merged, Da.
    pub min_diff_da: f64,
    /// Entropy-weighted (true) or unweighted similarity.
    pub weighted: bool,
    /// Identity search (precursor within `precursor_ppm`) or one of the
    /// precursor-free modes (open, neutral loss, hybrid) for analogues.
    pub mode: SearchMode,
    pub min_similarity: f32,
    pub min_matched_peaks: u16,
    /// Hits kept per feature.
    pub top: usize,
    /// Decoy spectra searched with the targets, one per target (`None`: no
    /// q-values).
    pub decoys: Option<DecoyMethod>,
    pub decoy_seed: u64,
    /// How q-values are estimated from target and decoy hits.
    pub fdr: FdrMethod,
    /// Hits with a larger q-value are dropped (1: keep all).
    pub max_q: f64,
}

impl Default for AnnotateParams {
    fn default() -> Self {
        Self {
            precursor_ppm: 10.0,
            ms2_da: 0.02,
            precursor_removal_da: 1.6,
            noise: 0.01,
            min_diff_da: 0.05,
            weighted: true,
            mode: SearchMode::Identity,
            min_similarity: 0.5,
            min_matched_peaks: 1,
            top: 3,
            decoys: None,
            decoy_seed: DecoyParams::default().seed,
            fdr: FdrMethod::Concatenated,
            max_q: 1.0,
        }
    }
}

impl AnnotateParams {
    /// Clean a spectrum as library and query spectra are cleaned for search.
    pub fn clean(&self, precursor_mz: f64, peaks: impl IntoIterator<Item = (f64, f32)>) -> Peaks {
        let mut cp = CleanParams::for_search(precursor_mz, self.precursor_removal_da);
        cp.noise_threshold = self.noise;
        cp.min_diff_da = self.min_diff_da;
        clean_spectrum(peaks, &cp)
    }

    /// Decoy parameters for `method` matching this cleaning.
    pub fn decoy_params(&self, method: DecoyMethod, polarity: i8) -> DecoyParams {
        DecoyParams {
            method,
            seed: self.decoy_seed,
            min_diff_da: self.min_diff_da,
            precursor_removal_da: self.precursor_removal_da,
            polarity,
            ..Default::default()
        }
    }
}

/// A library hit for a feature.
#[derive(Debug, Clone, PartialEq)]
pub struct Match {
    /// Index into the feature list.
    pub feature: usize,
    /// Index into `LcmsRun::ms2` of the scan that gave the best score.
    pub scan: usize,
    /// Index into `Library::entries`.
    pub entry: usize,
    pub similarity: f32,
    pub matched_peaks: u16,
    /// (feature m/z - library precursor m/z) / library precursor m/z, ppm.
    pub precursor_ppm: f64,
    /// 1 for the best hit of the feature.
    pub rank: usize,
    /// q-value of the similarity: the estimated FDR of accepting all
    /// features whose best hit scores at least this (NaN without decoys).
    /// With concatenated competition, 1 when the feature's best decoy scores
    /// at least as high as its best target.
    pub q_value: f64,
    /// Best decoy similarity of the feature (NaN without decoys or hit).
    pub decoy_similarity: f32,
    /// Best similarity, for the same feature, of a library entry of another
    /// structure (first InChIKey block, else name) than this hit's; NaN when
    /// no other structure scores above the thresholds. A small margin
    /// `similarity - next_structure_similarity` means the spectrum does not
    /// tell the two apart (often isomers).
    pub next_structure_similarity: f32,
    /// Distinct structures among the feature's target hits.
    pub n_structures: u16,
}

/// Library metadata of one entry, as reported with hits.
#[derive(Debug, Clone, Copy, Default)]
pub struct Meta<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub adduct: &'a str,
    pub formula: &'a str,
    pub inchikey: &'a str,
    pub instrument_type: &'a str,
    pub licence: &'a str,
    pub source: &'a str,
    pub library: &'a str,
    pub precursor_mz: Option<f64>,
}

/// Metadata of library entries by index: a [`Library`] or a
/// [`crate::speclib::SpecLib`].
pub trait EntryMeta: Sync {
    fn meta(&self, entry: usize) -> Meta<'_>;
}

impl EntryMeta for Library {
    fn meta(&self, entry: usize) -> Meta<'_> {
        let e = &self.entries[entry];
        Meta {
            id: &e.id,
            name: &e.name,
            adduct: &e.adduct,
            formula: &e.formula,
            inchikey: &e.inchikey,
            instrument_type: &e.instrument_type,
            licence: &e.licence,
            source: &e.source,
            library: &e.library,
            precursor_mz: e.precursor_mz,
        }
    }
}

/// Search of cleaned query spectra against the library spectra of one
/// polarity: a [`LibraryIndex`] (Flash, every search mode) or a
/// [`crate::speclib::Part`] (identity search).
pub trait SpectrumSearch: Sync {
    fn polarity(&self) -> i8;
    /// Whether decoys are searched (q-values can be estimated).
    fn has_decoys(&self) -> bool;
    /// Library entry of target spectrum `spectrum` (a [`Hit::spectrum`]).
    fn entry(&self, spectrum: usize) -> usize;
    /// Target hits and the best decoy hit of a query; see
    /// [`LibraryIndex::search`].
    fn search(&self, precursor_mz: f64, peaks: &[(f32, f32)], p: &AnnotateParams, s: &mut Scratch) -> QueryHits;
}

impl SpectrumSearch for LibraryIndex {
    fn polarity(&self) -> i8 {
        self.polarity
    }
    fn has_decoys(&self) -> bool {
        self.decoys.is_some()
    }
    fn entry(&self, spectrum: usize) -> usize {
        self.entries[spectrum]
    }
    fn search(&self, precursor_mz: f64, peaks: &[(f32, f32)], p: &AnnotateParams, s: &mut Scratch) -> QueryHits {
        LibraryIndex::search(self, precursor_mz, peaks, p, s)
    }
}

/// A Flash entropy index over the library spectra of one polarity, and
/// optionally one decoy per spectrum.
#[derive(Debug, Clone)]
pub struct LibraryIndex {
    pub index: FlashIndex,
    pub polarity: i8,
    /// Library entry of each indexed target spectrum (spectra
    /// `0..n_targets`); decoy `n_targets + k` is made from target `k`.
    pub entries: Vec<usize>,
    pub n_targets: usize,
    pub decoys: Option<DecoyMethod>,
}

/// Best hits of one query spectrum.
#[derive(Debug, Clone, Default)]
pub struct QueryHits {
    /// Target hits above the thresholds, best first (`Hit::spectrum` indexes
    /// `LibraryIndex::entries`).
    pub targets: Vec<Hit>,
    /// Best decoy hit above the thresholds.
    pub decoy: Option<Hit>,
}

impl LibraryIndex {
    /// Index the entries of `polarity` that have a precursor m/z, are not
    /// MS1, and keep peaks after cleaning; with `p.decoys`, add one decoy per
    /// target.
    pub fn new(library: &Library, polarity: i8, p: &AnnotateParams) -> Self {
        Self::with_entries(library, polarity, p, |_| true)
    }

    /// As [`LibraryIndex::new`] for the entries that `keep` accepts.
    pub fn with_entries(library: &Library, polarity: i8, p: &AnnotateParams, keep: impl Fn(usize) -> bool + Sync) -> Self {
        let picked: Vec<(usize, (f64, Peaks))> = library
            .entries
            .par_iter()
            .enumerate()
            .filter(|(i, e)| e.polarity == polarity && polarity != 0 && e.ms_level != 1 && keep(*i))
            .filter_map(|(i, e)| {
                let prec = e.precursor_mz?;
                let peaks = p.clean(prec, e.peaks());
                (!peaks.is_empty()).then_some((i, (prec, peaks)))
            })
            .collect();
        let (entries, mut spectra): (Vec<usize>, Vec<(f64, Peaks)>) = picked.into_iter().unzip();
        let n_targets = entries.len();
        if let Some(method) = p.decoys {
            let keys: Vec<String> = entries
                .iter()
                .map(|&i| compound_key(&library.entries[i].inchikey, &library.entries[i].name))
                .collect();
            let comp = compound_ids(keys.iter().map(|s| s.as_str()));
            let dec = make_decoys(&spectra, &comp, &p.decoy_params(method, polarity));
            spectra.extend(dec);
        }
        Self {
            index: FlashIndex::build(&spectra, p.weighted),
            polarity,
            entries,
            n_targets,
            decoys: p.decoys,
        }
    }

    pub fn is_decoy(&self, spectrum: usize) -> bool {
        spectrum >= self.n_targets
    }

    /// Search one cleaned query spectrum: target hits and the best decoy hit
    /// with similarity >= `p.min_similarity` and at least
    /// `p.min_matched_peaks` matched peaks (all target hits; truncate to
    /// `p.top` as needed).
    pub fn search(&self, precursor_mz: f64, peaks: &[(f32, f32)], p: &AnnotateParams, s: &mut Scratch) -> QueryHits {
        let mut out = QueryHits::default();
        if peaks.is_empty() {
            return out;
        }
        let tol = precursor_mz * p.precursor_ppm * 1e-6;
        self.index
            .search(p.mode, precursor_mz, (precursor_mz - tol, precursor_mz + tol), peaks, p.ms2_da, s);
        for h in self.index.hits(s, p.min_similarity, 0) {
            if h.matched < p.min_matched_peaks {
                continue;
            }
            if self.is_decoy(h.spectrum) {
                if out.decoy.is_none() {
                    out.decoy = Some(h);
                }
            } else {
                out.targets.push(h);
            }
        }
        out
    }
}

/// Search the MS2 scans linked to each feature against the library: per
/// feature, the best `p.top` library entries (each scored by its best
/// scan), polarity matched. Features without MS2 get no rows. With decoys,
/// hits get q-values ([`Match::q_value`]) and those above `p.max_q` are
/// dropped.
pub fn annotate(features: &[Feature], run: &LcmsRun, library: &Library, p: &AnnotateParams) -> Vec<Match> {
    if run.polarity == 0 {
        log::warn!("run polarity unknown: no library search");
        return Vec::new();
    }
    let idx = LibraryIndex::new(library, run.polarity, p);
    annotate_with(features, run, library, &idx, p)
}

/// As [`annotate`] with a prebuilt index (of the run's polarity).
pub fn annotate_with<L: EntryMeta + ?Sized, I: SpectrumSearch + ?Sized>(features: &[Feature], run: &LcmsRun, library: &L, idx: &I, p: &AnnotateParams) -> Vec<Match> {
    let mut hits = search_features(features, run, library, idx, p);
    if idx.has_decoys() {
        assign_q_values(&mut hits, p.fdr);
    }
    let mut out: Vec<Match> = hits.into_iter().flat_map(|h| h.matches).collect();
    if idx.has_decoys() {
        out.retain(|m| m.q_value <= p.max_q);
    }
    out
}

/// Library hits of one feature with MS2, and its best target and decoy
/// scores (for q-values).
#[derive(Debug, Clone)]
pub struct FeatureHits {
    pub feature: usize,
    /// Best `p.top` target hits, q-values not yet set.
    pub matches: Vec<Match>,
    pub scores: QueryScores,
}

/// Search the features with MS2 (each scored by its best scan) without
/// q-values; see [`assign_q_values`]. Results of several runs can be pooled
/// before q-values are assigned.
pub fn search_features<L: EntryMeta + ?Sized, I: SpectrumSearch + ?Sized>(
    features: &[Feature],
    run: &LcmsRun,
    library: &L,
    idx: &I,
    p: &AnnotateParams,
) -> Vec<FeatureHits> {
    if run.polarity == 0 || idx.polarity() != run.polarity {
        return Vec::new();
    }
    features
        .par_iter()
        .enumerate()
        .filter(|(_, f)| !f.ms2.is_empty())
        .map_init(Scratch::default, |s, (fi, f)| {
            // best (similarity, matched, scan) per indexed spectrum
            let mut best: Vec<(usize, f32, u16, usize)> = Vec::new();
            let mut decoy = f32::NEG_INFINITY;
            for &si in &f.ms2 {
                let scan = &run.ms2[si];
                let q = p.clean(scan.precursor_mz, scan.mz.iter().copied().zip(scan.intensity.iter().copied()));
                let hits = idx.search(scan.precursor_mz, &q, p, s);
                if let Some(d) = hits.decoy {
                    decoy = decoy.max(d.similarity);
                }
                for h in hits.targets {
                    match best.iter_mut().find(|b| b.0 == h.spectrum) {
                        Some(b) if b.1 >= h.similarity => {}
                        Some(b) => *b = (h.spectrum, h.similarity, h.matched, si),
                        None => best.push((h.spectrum, h.similarity, h.matched, si)),
                    }
                }
            }
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            // structures of all target hits, best first, for the ambiguity columns
            let keys: Vec<String> = best
                .iter()
                .map(|b| {
                    let m = library.meta(idx.entry(b.0));
                    compound_key(m.inchikey, m.name)
                })
                .collect();
            let n_structures = {
                let mut k: Vec<&String> = keys.iter().collect();
                k.sort();
                k.dedup();
                k.len().min(u16::MAX as usize) as u16
            };
            let next_structure: Vec<f32> = (0..best.len().min(p.top))
                .map(|r| {
                    // unknown structures (empty key) count as different
                    (0..best.len())
                        .find(|&j| j != r && (keys[j] != keys[r] || keys[r].is_empty()))
                        .map_or(f32::NAN, |j| best[j].1)
                })
                .collect();
            best.truncate(p.top);
            let scores = QueryScores {
                target: best.first().map_or(f32::NEG_INFINITY, |b| b.1),
                decoy,
            };
            let matches = best
                .into_iter()
                .enumerate()
                .map(|(r, (spec, sim, n, si))| {
                    let entry = idx.entry(spec);
                    let lp = library.meta(entry).precursor_mz.unwrap_or(f64::NAN);
                    Match {
                        feature: fi,
                        scan: si,
                        entry,
                        similarity: sim,
                        matched_peaks: n,
                        precursor_ppm: (f.mz() - lp) / lp * 1e6,
                        rank: r + 1,
                        q_value: f64::NAN,
                        decoy_similarity: if decoy > f32::NEG_INFINITY { decoy } else { f32::NAN },
                        next_structure_similarity: next_structure[r],
                        n_structures,
                    }
                })
                .collect();
            FeatureHits { feature: fi, matches, scores }
        })
        .collect()
}

/// Estimate q-values from the features' best target and decoy scores and
/// set [`Match::q_value`]: the q-value of the hit's similarity, or 1 with
/// concatenated competition when the feature's best decoy scores at least
/// as high as its best target (a decoy annotation).
pub fn assign_q_values(hits: &mut [FeatureHits], fdr: FdrMethod) -> QValues {
    let scores: Vec<QueryScores> = hits.iter().map(|h| h.scores).collect();
    let qv = QValues::new(&scores, fdr);
    for h in hits.iter_mut() {
        let lost = fdr == FdrMethod::Concatenated && h.scores.decoy_wins();
        for m in &mut h.matches {
            m.q_value = if lost { 1.0 } else { qv.q(m.similarity) };
        }
    }
    qv
}

pub fn write_header(w: &mut impl Write) -> io::Result<()> {
    writeln!(
        w,
        "run\tfeature_id\tpolarity\tmz\trt\tscan_rt\trank\tsimilarity\tmatched_peaks\tprecursor_ppm\tq_value\tdecoy_similarity\tlibrary_id\tname\tadduct\tformula\tinchikey\tlibrary_precursor_mz\tinstrument_type\tlicence\tnext_structure_similarity\tn_structures"
    )
}

/// One row per match; feature ids are `first_id + feature index`, as in
/// `features.tsv`; `label` names the run (first column). q-value and decoy
/// similarity are empty without decoys.
pub fn write_rows<L: EntryMeta + ?Sized>(w: &mut impl Write, matches: &[Match], features: &[Feature], run: &LcmsRun, library: &L, first_id: usize, label: &str) -> io::Result<()> {
    let t = |s: &str| s.replace(['\t', '\n', '\r'], " ");
    let num = |x: f64, d: usize| if x.is_nan() { String::new() } else { format!("{x:.d$}") };
    for m in matches {
        let f = &features[m.feature];
        let e = library.meta(m.entry);
        writeln!(
            w,
            "{}\t{}\t{}\t{:.5}\t{:.2}\t{:.2}\t{}\t{:.4}\t{}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            t(label),
            first_id + m.feature,
            run.polarity,
            f.mz(),
            f.rt(),
            run.ms2[m.scan].rt,
            m.rank,
            m.similarity,
            m.matched_peaks,
            m.precursor_ppm,
            num(m.q_value, 5),
            num(m.decoy_similarity as f64, 4),
            t(e.id),
            t(e.name),
            t(e.adduct),
            t(e.formula),
            t(e.inchikey),
            e.precursor_mz.map_or(String::new(), |x| format!("{x:.5}")),
            t(e.instrument_type),
            t(e.licence),
            num(m.next_structure_similarity as f64, 4),
            m.n_structures,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::LibraryEntry;
    use crate::peaks::Peak;
    use crate::run::Ms2Scan;

    fn entry(id: &str, prec: f64, pol: i8, peaks: &[(f64, f32)]) -> LibraryEntry {
        LibraryEntry {
            id: id.into(),
            name: id.into(),
            precursor_mz: Some(prec),
            polarity: pol,
            ms_level: 2,
            mz: peaks.iter().map(|p| p.0).collect(),
            intensity: peaks.iter().map(|p| p.1).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn annotate_finds_entry_of_matching_polarity() {
        let frag = [(91.054, 100.0), (119.049, 40.0), (137.060, 80.0), (165.055, 20.0)];
        let library = Library {
            entries: vec![
                entry("neg", 195.0877, -1, &frag),
                entry("pos", 195.0877, 1, &frag),
                entry("other", 195.0880, 1, &[(60.0, 1.0), (80.0, 1.0)]),
                entry("far", 250.0, 1, &frag),
            ],
        };
        let mut run = LcmsRun::from_ms1(vec![(10.0, vec![(195.0878, 1e6)])]);
        run.polarity = 1;
        let q: Vec<(f64, f32)> = frag.iter().map(|&(m, i)| (m + 0.003, i * 1.1)).chain([(195.0878, 500.0)]).collect();
        run.ms2.push(Ms2Scan {
            rt: 10.0,
            precursor_mz: 195.0878,
            charge: Some(1),
            mz: q.iter().map(|p| p.0).collect(),
            intensity: q.iter().map(|p| p.1).collect(),
        });
        let mono = Peak {
            trace: 0,
            mz: 195.0878,
            mz_sd_ppm: 0.0,
            rt: 10.0,
            rt_start: 9.0,
            rt_end: 11.0,
            fwhm: 1.0,
            height: 1e6,
            area: 1e6,
            snr: 100.0,
            n_points: 1,
            first_scan: 0,
            profile: vec![1e6],
        };
        let features = vec![Feature {
            mono,
            charge: 1,
            isotopes: vec![],
            ms2: vec![0],
            adduct: None,
        }];
        let m = annotate(&features, &run, &library, &AnnotateParams::default());
        assert_eq!(m.len(), 1);
        assert_eq!(library.entries[m[0].entry].id, "pos");
        assert!(m[0].similarity > 0.95);
        assert_eq!(m[0].matched_peaks, 4);
        assert!((m[0].precursor_ppm - 0.51).abs() < 0.01);
        assert!(m[0].q_value.is_nan());
        // with decoys: one feature, a target win: q = (0 + 1) / 1
        for method in [DecoyMethod::Naive, DecoyMethod::Spectrum, DecoyMethod::Mirror] {
            let p = AnnotateParams {
                decoys: Some(method),
                ..Default::default()
            };
            let idx = LibraryIndex::new(&library, 1, &p);
            assert_eq!(idx.n_targets, 3);
            assert_eq!(idx.index.len(), 6);
            let m = annotate_with(&features, &run, &library, &idx, &p);
            assert_eq!(library.entries[m[0].entry].id, "pos");
            assert_eq!(m[0].q_value, 1.0);
            let mut w = Vec::new();
            write_rows(&mut w, &m, &features, &run, &library, 1, "run").unwrap();
            let line = String::from_utf8(w).unwrap();
            assert_eq!(line.split('\t').nth(10), Some("1.00000"));
        }
    }

    #[test]
    fn q_values_from_competition() {
        let m = |sim: f32| Match {
            feature: 0,
            scan: 0,
            entry: 0,
            similarity: sim,
            matched_peaks: 3,
            precursor_ppm: 0.0,
            rank: 1,
            q_value: f64::NAN,
            decoy_similarity: f32::NAN,
            next_structure_similarity: f32::NAN,
            n_structures: 1,
        };
        let fh = |t: f32, d: f32| FeatureHits {
            feature: 0,
            matches: if t > f32::NEG_INFINITY { vec![m(t)] } else { vec![] },
            scores: QueryScores { target: t, decoy: d },
        };
        // winners: T 0.9, T 0.8, D 0.75 (feature 3), T 0.7, T 0.6; feature 2 lost (0.5 < 0.6)
        let mut h = vec![
            fh(0.9, 0.1),
            fh(0.8, f32::NEG_INFINITY),
            fh(0.5, 0.75),
            fh(0.7, 0.2),
            fh(0.6, f32::NEG_INFINITY),
        ];
        let qv = assign_q_values(&mut h, FdrMethod::Concatenated);
        let q: Vec<f64> = h.iter().map(|x| x.matches[0].q_value).collect();
        // FDR: 0.9 1/1, 0.8 1/2, 0.75 2/2, 0.7 2/3, 0.6 2/4 -> q 0.5 for all winners
        assert_eq!(q, vec![0.5, 0.5, 1.0, 0.5, 0.5]);
        assert_eq!(qv.threshold(0.5), Some(0.6));
        // separate searches: no competition, the losing target keeps q(score)
        let qv = assign_q_values(&mut h, FdrMethod::SeparateNoPi0);
        assert_eq!(qv.pi0, 1.0);
        assert!(h[2].matches[0].q_value < 1.0);
    }
}
