//! Library annotation of features by their MS2 scans: Flash entropy search
//! (see [`crate::entropy`]) against a [`Library`], polarity matched.

use std::io::{self, Write};

use rayon::prelude::*;

use crate::entropy::{clean_spectrum, CleanParams, FlashIndex, Peaks, Scratch, SearchMode};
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
        }
    }
}

impl AnnotateParams {
    fn clean(&self, precursor_mz: f64, peaks: impl IntoIterator<Item = (f64, f32)>) -> Peaks {
        let mut cp = CleanParams::for_search(precursor_mz, self.precursor_removal_da);
        cp.noise_threshold = self.noise;
        cp.min_diff_da = self.min_diff_da;
        clean_spectrum(peaks, &cp)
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
}

/// A Flash entropy index over the library spectra of one polarity.
#[derive(Debug, Clone)]
pub struct LibraryIndex {
    pub index: FlashIndex,
    pub polarity: i8,
    /// Library entry of each indexed spectrum.
    pub entries: Vec<usize>,
}

impl LibraryIndex {
    /// Index the entries of `polarity` that have a precursor m/z, are not
    /// MS1, and keep peaks after cleaning.
    pub fn new(library: &Library, polarity: i8, p: &AnnotateParams) -> Self {
        let picked: Vec<(usize, (f64, Peaks))> = library
            .entries
            .par_iter()
            .enumerate()
            .filter(|(_, e)| e.polarity == polarity && polarity != 0 && e.ms_level != 1)
            .filter_map(|(i, e)| {
                let prec = e.precursor_mz?;
                let peaks = p.clean(prec, e.peaks());
                (!peaks.is_empty()).then_some((i, (prec, peaks)))
            })
            .collect();
        let (entries, spectra): (Vec<usize>, Vec<(f64, Peaks)>) = picked.into_iter().unzip();
        Self {
            index: FlashIndex::build(&spectra, p.weighted),
            polarity,
            entries,
        }
    }
}

/// Search the MS2 scans linked to each feature against the library: per
/// feature, the best `p.top` library entries (each scored by its best
/// scan), polarity matched. Features without MS2 get no rows.
pub fn annotate(features: &[Feature], run: &LcmsRun, library: &Library, p: &AnnotateParams) -> Vec<Match> {
    if run.polarity == 0 {
        log::warn!("run polarity unknown: no library search");
        return Vec::new();
    }
    let idx = LibraryIndex::new(library, run.polarity, p);
    annotate_with(features, run, library, &idx, p)
}

/// As [`annotate`] with a prebuilt index (of the run's polarity).
pub fn annotate_with(features: &[Feature], run: &LcmsRun, library: &Library, idx: &LibraryIndex, p: &AnnotateParams) -> Vec<Match> {
    if run.polarity == 0 || idx.polarity != run.polarity {
        return Vec::new();
    }
    let per: Vec<Vec<Match>> = features
        .par_iter()
        .enumerate()
        .filter(|(_, f)| !f.ms2.is_empty())
        .map_init(Scratch::default, |s, (fi, f)| {
            // best (similarity, matched, scan) per indexed spectrum
            let mut best: Vec<(usize, f32, u16, usize)> = Vec::new();
            for &si in &f.ms2 {
                let scan = &run.ms2[si];
                let q = p.clean(scan.precursor_mz, scan.mz.iter().copied().zip(scan.intensity.iter().copied()));
                if q.is_empty() {
                    continue;
                }
                let tol = scan.precursor_mz * p.precursor_ppm * 1e-6;
                let w = (scan.precursor_mz - tol, scan.precursor_mz + tol);
                idx.index.search(p.mode, scan.precursor_mz, w, &q, p.ms2_da, s);
                for h in idx.index.hits(s, p.min_similarity, 0) {
                    if h.matched < p.min_matched_peaks {
                        continue;
                    }
                    match best.iter_mut().find(|b| b.0 == h.spectrum) {
                        Some(b) if b.1 >= h.similarity => {}
                        Some(b) => *b = (h.spectrum, h.similarity, h.matched, si),
                        None => best.push((h.spectrum, h.similarity, h.matched, si)),
                    }
                }
            }
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            best.truncate(p.top);
            best.into_iter()
                .enumerate()
                .map(|(r, (spec, sim, n, si))| {
                    let entry = idx.entries[spec];
                    let lp = library.entries[entry].precursor_mz.unwrap_or(f64::NAN);
                    Match {
                        feature: fi,
                        scan: si,
                        entry,
                        similarity: sim,
                        matched_peaks: n,
                        precursor_ppm: (f.mz() - lp) / lp * 1e6,
                        rank: r + 1,
                    }
                })
                .collect()
        })
        .collect();
    per.into_iter().flatten().collect()
}

pub fn write_header(w: &mut impl Write) -> io::Result<()> {
    writeln!(
        w,
        "feature_id\tpolarity\tmz\trt\tscan_rt\trank\tsimilarity\tmatched_peaks\tprecursor_ppm\tlibrary_id\tname\tadduct\tformula\tinchikey\tlibrary_precursor_mz\tinstrument_type\tlicence"
    )
}

/// One row per match; feature ids are `first_id + feature index`, as in
/// `features.tsv`.
pub fn write_rows(w: &mut impl Write, matches: &[Match], features: &[Feature], run: &LcmsRun, library: &Library, first_id: usize) -> io::Result<()> {
    let t = |s: &str| s.replace(['\t', '\n', '\r'], " ");
    for m in matches {
        let f = &features[m.feature];
        let e = &library.entries[m.entry];
        writeln!(
            w,
            "{}\t{}\t{:.5}\t{:.2}\t{:.2}\t{}\t{:.4}\t{}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            first_id + m.feature,
            run.polarity,
            f.mz(),
            f.rt(),
            run.ms2[m.scan].rt,
            m.rank,
            m.similarity,
            m.matched_peaks,
            m.precursor_ppm,
            t(&e.id),
            t(&e.name),
            t(&e.adduct),
            t(&e.formula),
            t(&e.inchikey),
            e.precursor_mz.map_or(String::new(), |x| format!("{x:.5}")),
            t(&e.instrument_type),
            t(&e.licence),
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
    }
}
