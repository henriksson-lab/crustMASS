use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use massrust_metab::{find_features_recal, recal, run::LcmsRun, Calibrants, FeatureParams};

#[derive(Parser)]
#[command(name = "massmetab", about = "Untargeted LC-MS/MS metabolomics")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// m/z recalibration per run: auto (common background ions), none, or
    /// a TSV of calibrant ions (columns mz, optional polarity, rt_start,
    /// rt_end, name).
    #[arg(long, global = true, default_value = "auto")]
    recal: String,
}

fn calibrants(spec: &str) -> std::io::Result<Calibrants> {
    Ok(match spec {
        "auto" => Calibrants::Background,
        "none" => Calibrants::None,
        path => Calibrants::List(recal::read_calibrants(std::path::Path::new(path))?),
    })
}

/// Feature finding with recalibration, logging what the recalibration did.
fn features_of(run: &mut LcmsRun, p: &FeatureParams, cal: &Calibrants) -> (Vec<massrust_metab::features::Feature>, massrust_metab::Stats) {
    let (f, s, c) = find_features_recal(run, p, cal, &recal::RecalParams::default());
    match (&c, cal) {
        (_, Calibrants::None) => {}
        (Some(c), _) => log::info!(
            "recalibrated: {:+.2} ppm at m/z {:.0}, slope {:+.4} ppm/Th, from {} of {} calibrants found",
            c.offset_ppm,
            c.pivot,
            c.slope_ppm_per_th,
            c.used.len(),
            c.found
        ),
        (None, _) => log::info!("not recalibrated: too few calibrants found, or they disagree"),
    }
    (f, s)
}

/// Subset of the library searched.
#[derive(clap::Args, Debug, Clone, Default)]
struct LibFilterArgs {
    /// Only spectra from these sources: massbank, gnps, mona (comma-separated).
    #[arg(long, value_delimiter = ',')]
    source: Vec<String>,
    /// Only these sub-libraries (GNPS library or MoNA library name).
    #[arg(long, value_delimiter = ',')]
    only_library: Vec<String>,
    /// Leave out these sub-libraries, e.g. Enveda-180.
    #[arg(long, value_delimiter = ',')]
    exclude_library: Vec<String>,
    /// Leave out share-alike (CC BY-SA) spectra.
    #[arg(long)]
    no_share_alike: bool,
}

impl LibFilterArgs {
    fn filter(&self) -> massrust_metab::speclib::LibFilter {
        massrust_metab::speclib::LibFilter {
            sources: self.source.clone(),
            libraries: self.only_library.clone(),
            exclude_libraries: self.exclude_library.clone(),
            no_share_alike: self.no_share_alike,
        }
    }
}

fn decoy_method(s: &str) -> std::io::Result<Option<massrust_metab::decoy::DecoyMethod>> {
    match s {
        "none" => Ok(None),
        d => massrust_metab::decoy::DecoyMethod::parse(d)
            .map(Some)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("unknown decoy method {d}"))),
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Rank candidate structures for features with MS2 by a fingerprint
    /// predicted from the spectrum (a model from tools/structure_model.py
    /// and a candidate file of structures with fingerprints).
    Structures {
        /// Thermo .raw or centroided mzML files.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Model file (model.bin).
        #[arg(long)]
        model: PathBuf,
        /// Candidate structures (.mscand).
        #[arg(long)]
        candidates: PathBuf,
        /// Output table (TSV), one row per feature and candidate.
        #[arg(short, long)]
        out: PathBuf,
        /// Candidate mass window around the neutral mass, ppm.
        #[arg(long, default_value_t = 5.0)]
        ppm: f64,
        /// Candidates reported per feature.
        #[arg(long, default_value_t = 5)]
        top: usize,
        /// Instrument class of the runs: orbitrap, tof, iontrap or other.
        #[arg(long, default_value = "orbitrap")]
        instrument: String,
        /// Rank by the fingerprint alone, without the candidate prior.
        #[arg(long)]
        no_prior: bool,
        /// Probability that a feature's compound is among the candidates;
        /// candidate probabilities (and the estimated FDR) are scaled by it.
        /// 1 assumes every compound is in the databases.
        #[arg(long, default_value_t = 1.0)]
        present_probability: f64,
    },
    /// Prepare a spectral library for fast identity search: spectra cleaned,
    /// weighted and sorted by precursor m/z, with their decoys, in one file
    /// that `search -l` memory-maps.
    Index {
        /// Library: MSP file, MassBank record, or MassBank-data directory.
        library: PathBuf,
        /// Output library file (.mslib).
        #[arg(short, long)]
        out: PathBuf,
        /// Decoy spectra: none, naive, spectrum or mirror (as `search`).
        #[arg(long, default_value = "naive")]
        decoys: String,
        /// Seed for the decoy spectra.
        #[arg(long, default_value_t = 0x5EED_DEC0)]
        decoy_seed: u64,
        /// Unweighted entropy similarity instead of entropy-weighted.
        #[arg(long)]
        unweighted: bool,
        #[command(flatten)]
        filter: LibFilterArgs,
    },
    /// Find features (mass traces, peaks, isotope patterns) in one run.
    Features {
        /// Thermo .raw or centroided mzML.
        input: PathBuf,
        /// Output table (TSV).
        #[arg(short, long)]
        out: PathBuf,
        /// Mass trace tolerance, ppm.
        #[arg(long, default_value_t = 10.0)]
        ppm: f64,
        /// Expected chromatographic FWHM, seconds.
        #[arg(long, default_value_t = 5.0)]
        fwhm: f32,
        /// Minimum peak height over the noise level.
        #[arg(long, default_value_t = 3.0)]
        min_snr: f32,
        /// Minimum seed intensity (absolute); the default uses 3x noise.
        #[arg(long, default_value_t = 0.0)]
        min_intensity: f32,
        /// Minimum centroids in a peak.
        #[arg(long, default_value_t = 4)]
        min_points: usize,
        /// Maximum apex distance of adducts of one compound, seconds.
        #[arg(long, default_value_t = 3.0)]
        adduct_rt: f32,
    },
    /// Find features in several runs, align them and fill gaps: a feature
    /// matrix (one table for all polarities).
    Align {
        /// Thermo .raw or centroided mzML files.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output matrix (TSV).
        #[arg(short, long)]
        out: PathBuf,
        /// Also write each run's features here (directory).
        #[arg(long)]
        features_dir: Option<PathBuf>,
        /// m/z tolerance, ppm.
        #[arg(long, default_value_t = 10.0)]
        ppm: f64,
        /// Expected chromatographic FWHM, seconds.
        #[arg(long, default_value_t = 5.0)]
        fwhm: f32,
        /// Maximum distance of corrected apexes within a consensus, seconds.
        #[arg(long, default_value_t = 10.0)]
        rt_tol: f32,
        /// Do not fill gaps from the raw signal.
        #[arg(long)]
        no_gap_fill: bool,
    },
    /// Find features and rank candidate molecular formulas for each: mass,
    /// isotope pattern, and MS2 fragments explained by subformulas.
    Formulas {
        /// Thermo .raw or centroided mzML.
        input: PathBuf,
        /// Output table (TSV), one row per feature and candidate.
        #[arg(short, long)]
        out: PathBuf,
        /// Candidate window around the neutral mass, ppm.
        #[arg(long, default_value_t = 5.0)]
        ppm: f64,
        /// Elements, each optionally with a maximum count: CHNOPS,
        /// CHNOPSFClBrISi, CHNOP2S3F6Cl4.
        #[arg(long, default_value = "CHNOPS")]
        elements: String,
        /// Candidates reported per feature.
        #[arg(long, default_value_t = 5)]
        top: usize,
        /// Feature finding and MS2 linking tolerance, ppm.
        #[arg(long, default_value_t = 10.0)]
        feature_ppm: f64,
        /// Fragment tolerance, ppm (at least 0.002 Da).
        #[arg(long, default_value_t = 10.0)]
        ms2_ppm: f64,
        /// Without an adduct from adduct grouping, try all common adducts.
        #[arg(long)]
        all_adducts: bool,
        /// Do not score isotope patterns.
        #[arg(long)]
        no_isotopes: bool,
        /// Do not score MS2.
        #[arg(long)]
        no_ms2: bool,
        /// Only features with MS2.
        #[arg(long)]
        ms2_only: bool,
        /// Observed / theoretical isotope ratios of M+1, M+2, ... (the last
        /// value repeats). Q Exactive HF centroids: 0.91,0.81,0.80.
        #[arg(long, value_delimiter = ',', default_value = "1.0")]
        iso_bias: Vec<f64>,
        /// Score each feature alone: only its adduct from grouping (or
        /// [M+H]+ / [M-H]-), without the other members of its adduct group.
        #[arg(long)]
        no_group: bool,
    },
    /// Find features and search their MS2 scans against a spectral library
    /// (Flash entropy search). With several inputs, q-values are estimated
    /// over the features of all runs together (see --per-run).
    Search {
        /// Thermo .raw or centroided mzML files.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Library: a file from `massmetab index` (fastest), an MSP file, a
        /// MassBank record, or a MassBank-data directory.
        #[arg(short, long)]
        library: PathBuf,
        /// Output table (TSV), one row per feature and library hit.
        #[arg(short, long)]
        out: PathBuf,
        /// Precursor tolerance (features, MS2 linking, identity search), ppm.
        #[arg(long, default_value_t = 10.0)]
        ppm: f64,
        /// Fragment tolerance, Da (at most 0.024).
        #[arg(long, default_value_t = 0.02)]
        ms2_da: f32,
        /// Minimum entropy similarity.
        #[arg(long, default_value_t = 0.5)]
        min_similarity: f32,
        /// Minimum number of matched fragments.
        #[arg(long, default_value_t = 1)]
        min_matched: u16,
        /// Hits reported per feature.
        #[arg(long, default_value_t = 3)]
        top: usize,
        /// Search mode: identity (precursor matched), open, neutral-loss or hybrid.
        #[arg(long, default_value = "identity")]
        mode: String,
        /// Unweighted entropy similarity instead of entropy-weighted.
        #[arg(long)]
        unweighted: bool,
        /// Decoy spectra for q-values: none, naive, spectrum (spectrum-based,
        /// Scheubert et al. 2017) or mirror (neutral losses as fragments).
        #[arg(long, default_value = "naive")]
        decoys: String,
        /// FDR estimate: concatenated (target-decoy competition, +1
        /// correction), separate (separate searches, Storey pi0) or
        /// separate-nopi0.
        #[arg(long, default_value = "concatenated")]
        fdr: String,
        /// Report hits with q-value at most this (with --decoys).
        #[arg(long, default_value_t = 1.0)]
        max_q: f64,
        /// Seed for the decoy spectra.
        #[arg(long, default_value_t = 0x5EED_DEC0)]
        decoy_seed: u64,
        /// Estimate q-values per run (and polarity) instead of pooling all
        /// runs.
        #[arg(long)]
        per_run: bool,
        #[command(flatten)]
        filter: LibFilterArgs,
    },
}

fn main() -> std::io::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();
    let cal = calibrants(&cli.recal)?;
    match cli.cmd {
        Cmd::Features {
            input,
            out,
            ppm,
            fwhm,
            min_snr,
            min_intensity,
            min_points,
            adduct_rt,
        } => {
            let t = Instant::now();
            let mut runs = LcmsRun::open(&input)?;
            log::info!("{} read in {:.1} s", input.display(), t.elapsed().as_secs_f64());
            let mut p = FeatureParams::new();
            p.traces.ppm = ppm;
            p.traces.min_seed_intensity = min_intensity;
            p.isotopes.ppm = ppm;
            p.ms2_ppm = ppm;
            p.adducts.ppm = ppm;
            p.adducts.rt_tol = adduct_rt;
            p.peaks.fwhm = fwhm;
            p.peaks.min_snr = min_snr;
            p.peaks.min_points = min_points;
            let mut w = BufWriter::new(File::create(&out)?);
            massrust_metab::features::write_header(&mut w)?;
            let (mut next_id, mut next_group) = (1, 1);
            for run in runs.iter_mut() {
                log::info!("{}", run.summary());
                let t = Instant::now();
                let (f, s) = features_of(run, &p, &cal);
                log::info!(
                    "noise {:.3e}: {} traces, {} peaks, {} features ({} with isotopes, {} with MS2, {} in {} adduct groups) in {:.2} s",
                    s.noise,
                    s.traces,
                    s.peaks,
                    s.features,
                    s.with_isotopes,
                    s.with_ms2,
                    s.with_adduct,
                    s.groups,
                    t.elapsed().as_secs_f64()
                );
                massrust_metab::features::write_rows(&mut w, &f, run.polarity, next_id, next_group)?;
                next_id += f.len();
                next_group += s.groups;
            }
        }
        Cmd::Formulas { input, out, ppm, elements, top, feature_ppm, ms2_ppm, all_adducts, no_isotopes, no_ms2, ms2_only, iso_bias, no_group } => {
            use massrust_metab::formula::ElementSet;
            use massrust_metab::formula_score::{self, FormulaParams};
            let Some(elements) = ElementSet::parse(&elements) else {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("bad element set {elements:?}")));
            };
            let fp = FormulaParams { ppm, elements, top_k: top, all_adducts, isotopes: !no_isotopes, ms2: !no_ms2, ms2_ppm, iso_bias, group: !no_group, ..Default::default() };
            let mut p = FeatureParams::new();
            p.traces.ppm = feature_ppm;
            p.isotopes.ppm = feature_ppm;
            p.ms2_ppm = feature_ppm;
            p.adducts.ppm = feature_ppm;
            let t = Instant::now();
            let mut runs = LcmsRun::open(&input)?;
            log::info!("{} read in {:.1} s", input.display(), t.elapsed().as_secs_f64());
            let mut w = BufWriter::new(File::create(&out)?);
            formula_score::write_header(&mut w)?;
            let mut next_id = 1;
            for run in runs.iter_mut() {
                log::info!("{}", run.summary());
                let (f, s) = features_of(run, &p, &cal);
                let run = &*run;
                let n = f.len();
                let t = Instant::now();
                // ids follow the feature table: annotate a filtered copy, map back
                let keep: Vec<usize> = (0..n).filter(|&i| !ms2_only || !f[i].ms2.is_empty()).collect();
                let sel: Vec<_> = keep.iter().map(|&i| f[i].clone()).collect();
                let mut hits = formula_score::annotate_formulas(&sel, run, &fp);
                for h in hits.iter_mut() {
                    h.feature = keep[h.feature];
                }
                log::info!(
                    "{} features ({} annotated, {}): {} candidates reported in {:.2} s",
                    s.features,
                    keep.len(),
                    formula_score::describe(&fp),
                    hits.len(),
                    t.elapsed().as_secs_f64()
                );
                formula_score::write_rows(&mut w, &hits, &f, next_id)?;
                next_id += n;
            }
        }
        Cmd::Structures { inputs, model, candidates, out, ppm, top, instrument, no_prior, present_probability } => {
            if !(present_probability > 0.0 && present_probability <= 1.0) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "--present-probability must be in (0, 1]"));
            }
            use massrust_metab::formula_score::IonType;
            use massrust_metab::structure::{clean_query, rank_query, Candidates, FragmentTolerance, Instrument, Model, Ranked, Ranker};
            use rayon::prelude::*;
            use std::io::Write;
            let inst = Instrument::parse(&instrument)
                .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("unknown instrument {instrument}")))?;
            let model = Model::open(&model)?;
            let cands = Candidates::open(&candidates)?;
            let ranker = Ranker::new(&model, &cands, !no_prior);
            log::info!(
                "{} candidate structures; score scale {}, explained share {:+.3}, prior {}",
                cands.len(),
                ranker.score_scale,
                ranker.explained_weight,
                cands.prior_names.iter().zip(&ranker.prior).map(|(n, w)| format!("{n} {w:+.3}")).collect::<Vec<_>>().join(", ")
            );
            // one entry per feature: (leading columns, candidates)
            let mut feats: Vec<(String, Vec<Ranked>)> = Vec::new();
            let fp = FeatureParams::new();
            let mut next_id = 1;
            for input in &inputs {
                let label = input.file_name().map_or_else(|| input.display().to_string(), |s| s.to_string_lossy().into_owned());
                for mut run in LcmsRun::open(input)? {
                    let (f, _) = features_of(&mut run, &fp, &cal);
                    let pol = run.polarity;
                    let t = Instant::now();
                    let found: Vec<(String, Vec<Ranked>)> = f
                        .par_iter()
                        .enumerate()
                        .filter(|(_, x)| !x.ms2.is_empty() && pol != 0)
                        .filter_map(|(fi, x)| {
                            let ion = x
                                .adduct
                                .as_ref()
                                .and_then(|a| IonType::parse(a.adduct.name))
                                .unwrap_or_else(|| IonType::protonated(x.charge.max(1) * pol as i32));
                            let spectra: Vec<(f64, Vec<(f32, f32)>)> = x
                                .ms2
                                .iter()
                                .map(|&si| {
                                    let s = &run.ms2[si];
                                    (s.precursor_mz, clean_query(s.precursor_mz, s.mz.iter().copied().zip(s.intensity.iter().copied())))
                                })
                                .filter(|s| !s.1.is_empty())
                                .collect();
                            let k = spectra.len();
                            let neutral = ion.neutral_mass(x.mz());
                            let ranked = rank_query(&model, &cands, &spectra, &ion, inst, pol, neutral, ppm, &ranker, FragmentTolerance::default());
                            if ranked.is_empty() {
                                return None;
                            }
                            let lead = format!(
                                "{label}\t{}\t{pol}\t{:.5}\t{:.2}\t{k}\t{}\t{neutral:.5}\t{}",
                                next_id + fi,
                                x.mz(),
                                x.rt(),
                                ion.name,
                                ranked.len()
                            );
                            Some((lead, ranked.into_iter().take(top.max(2)).collect()))
                        })
                        .collect();
                    log::info!("{label} (polarity {pol}): {} features with candidates in {:.1} s", found.len(), t.elapsed().as_secs_f64());
                    feats.extend(found);
                    next_id += f.len();
                }
            }
            if present_probability < 1.0 {
                for (_, ranked) in feats.iter_mut() {
                    for r in ranked.iter_mut() {
                        r.probability *= present_probability as f32;
                    }
                }
            }
            // estimated FDR of the top-1 candidates: features sorted by top-1
            // probability, the mean of (1 - p) over those at least as confident
            let mut order: Vec<usize> = (0..feats.len()).collect();
            order.sort_by(|&a, &b| feats[b].1[0].probability.total_cmp(&feats[a].1[0].probability));
            let mut fdr = vec![0f64; feats.len()];
            let mut sum = 0.0;
            for (n, &i) in order.iter().enumerate() {
                sum += 1.0 - feats[i].1[0].probability as f64;
                fdr[i] = sum / (n + 1) as f64;
            }
            // make it monotone in the order of acceptance
            let mut m = f64::INFINITY;
            for &i in order.iter().rev() {
                m = m.min(fdr[i]);
                fdr[i] = m;
            }
            let mut w = BufWriter::new(File::create(&out)?);
            writeln!(
                w,
                "run\tfeature_id\tpolarity\tmz\trt\tn_ms2\tion\tneutral_mass\tn_candidates\ttop1_probability\testimated_fdr\trank\tprobability\tscore\tfingerprint_score\texplained\tprior_score\tinchikey\tname\tformula\tmass_ppm\tsmiles\tsources"
            )?;
            let t = |s: &str| s.replace(['\t', '\n', '\r'], " ");
            for (fi, (lead, ranked)) in feats.iter().enumerate() {
                let neutral: f64 = lead.split('\t').nth(7).and_then(|v| v.parse().ok()).unwrap_or(0.0);
                for (r, c) in ranked.iter().take(top).enumerate() {
                    let cand = cands.get(c.index);
                    writeln!(
                        w,
                        "{lead}\t{:.4}\t{:.4}\t{}\t{:.4}\t{:.3}\t{:.2}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{:.2}\t{}\t{}",
                        ranked[0].probability,
                        fdr[fi],
                        r + 1,
                        c.probability,
                        c.total,
                        c.fingerprint,
                        c.explained,
                        c.prior,
                        t(cand.inchikey),
                        t(cand.name),
                        t(cand.formula),
                        (neutral - cand.mass) / cand.mass * 1e6,
                        t(cand.smiles),
                        t(cand.sources)
                    )?;
                }
            }
            let accepted = |q: f64| fdr.iter().filter(|&&f| f <= q).count();
            log::info!(
                "{} features ranked; estimated FDR of the top candidate <= 0.1: {}, <= 0.2: {}",
                feats.len(),
                accepted(0.1),
                accepted(0.2)
            );
        }
        Cmd::Index { library, out, decoys, decoy_seed, unweighted, filter } => {
            use massrust_metab::annotate::AnnotateParams;
            let ap = AnnotateParams {
                decoys: decoy_method(&decoys)?,
                decoy_seed,
                weighted: !unweighted,
                ..Default::default()
            };
            let lib = load_speclib(&library, &ap, &filter.filter())?;
            let t = Instant::now();
            lib.write(&out)?;
            log::info!("{}: {:.2} GB written in {:.1} s", out.display(), lib.n_bytes() as f64 / 1e9, t.elapsed().as_secs_f64());
        }
        Cmd::Search {
            inputs,
            library,
            out,
            ppm,
            ms2_da,
            min_similarity,
            min_matched,
            top,
            mode,
            unweighted,
            decoys,
            fdr,
            max_q,
            decoy_seed,
            per_run,
            filter,
        } => {
            use massrust_metab::annotate::{self, AnnotateParams, LibraryIndex, SpectrumSearch};
            use massrust_metab::decoy::FdrMethod;
            let bad = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, m);
            let decoys = decoy_method(&decoys)?;
            let fdr = FdrMethod::parse(&fdr).ok_or_else(|| bad(format!("unknown FDR method {fdr}")))?;
            use massrust_metab::entropy::SearchMode;
            let mode = match mode.as_str() {
                "identity" => SearchMode::Identity,
                "open" => SearchMode::Open,
                "neutral-loss" => SearchMode::NeutralLoss,
                "hybrid" => SearchMode::Hybrid,
                m => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("unknown search mode {m}"))),
            };
            let mut fp = FeatureParams::new();
            fp.traces.ppm = ppm;
            fp.isotopes.ppm = ppm;
            fp.ms2_ppm = ppm;
            fp.adducts.ppm = ppm;
            let ap = AnnotateParams {
                precursor_ppm: ppm,
                ms2_da,
                min_similarity,
                min_matched_peaks: min_matched,
                top,
                mode,
                weighted: !unweighted,
                decoys,
                fdr,
                max_q,
                decoy_seed,
                ..Default::default()
            };
            let lf = filter.filter();
            let lib = load_speclib(&library, &ap, &lf)?;
            use massrust_metab::annotate::EntryMeta;
            let keep = |e: usize| lf.keep(&lib.meta(e));
            let keep_dyn: Option<&(dyn Fn(usize) -> bool + Sync)> = if lf.is_empty() { None } else { Some(&keep) };
            /// Identity search on the sorted library, or Flash for the other modes.
            enum Searcher<'a> {
                Identity(massrust_metab::speclib::Part<'a>),
                Flash(Box<LibraryIndex>),
            }
            impl SpectrumSearch for Searcher<'_> {
                fn polarity(&self) -> i8 {
                    match self {
                        Searcher::Identity(x) => x.polarity(),
                        Searcher::Flash(x) => x.polarity(),
                    }
                }
                fn has_decoys(&self) -> bool {
                    match self {
                        Searcher::Identity(x) => x.has_decoys(),
                        Searcher::Flash(x) => x.has_decoys(),
                    }
                }
                fn entry(&self, spectrum: usize) -> usize {
                    match self {
                        Searcher::Identity(x) => x.entry(spectrum),
                        Searcher::Flash(x) => x.entry(spectrum),
                    }
                }
                fn search(&self, precursor_mz: f64, peaks: &[(f32, f32)], p: &AnnotateParams, s: &mut massrust_metab::entropy::Scratch) -> annotate::QueryHits {
                    match self {
                        Searcher::Identity(x) => x.search(precursor_mz, peaks, p, s),
                        Searcher::Flash(x) => SpectrumSearch::search(x.as_ref(), precursor_mz, peaks, p, s),
                    }
                }
            }
            // one searcher per polarity, made when first needed
            let mut indexes: Vec<(i8, Searcher)> = Vec::new();
            struct Searched {
                label: String,
                run: LcmsRun,
                features: Vec<massrust_metab::features::Feature>,
                hits: Vec<annotate::FeatureHits>,
                first_id: usize,
            }
            let mut done: Vec<Searched> = Vec::new();
            let mut next_id = 1;
            for input in &inputs {
                let label = input.file_name().map_or_else(|| input.display().to_string(), |s| s.to_string_lossy().into_owned());
                let t = Instant::now();
                let runs = LcmsRun::open(input)?;
                log::info!("{} read in {:.1} s", input.display(), t.elapsed().as_secs_f64());
                for mut run in runs {
                    log::info!("{}", run.summary());
                    let (f, s) = features_of(&mut run, &fp, &cal);
                    // MS1 is not needed after feature finding
                    run.ms1 = Default::default();
                    let first_id = next_id;
                    next_id += f.len();
                    if run.polarity == 0 {
                        log::warn!("unknown polarity: no library search");
                        continue;
                    }
                    if !indexes.iter().any(|x| x.0 == run.polarity) {
                        let t = Instant::now();
                        let Some(part) = lib.part(run.polarity, keep_dyn) else {
                            log::warn!("no library spectra of polarity {}", run.polarity);
                            continue;
                        };
                        let n = part.n_searched();
                        let s = if mode == SearchMode::Identity {
                            Searcher::Identity(part)
                        } else {
                            Searcher::Flash(Box::new(part.library_index()))
                        };
                        log::info!(
                            "{} library spectra of polarity {} ready for {:?} search in {:.2} s",
                            n,
                            run.polarity,
                            mode,
                            t.elapsed().as_secs_f64()
                        );
                        indexes.push((run.polarity, s));
                    }
                    let idx = &indexes.iter().find(|x| x.0 == run.polarity).unwrap().1;
                    let t = Instant::now();
                    let hits = annotate::search_features(&f, &run, &lib, idx, &ap);
                    let scans: usize = f.iter().map(|x| x.ms2.len()).sum();
                    log::info!(
                        "{} features, {} with MS2 ({} scans): {} with a library hit in {:.2} s",
                        s.features,
                        s.with_ms2,
                        scans,
                        hits.iter().filter(|h| !h.matches.is_empty()).count(),
                        t.elapsed().as_secs_f64()
                    );
                    done.push(Searched { label: label.clone(), run, features: f, hits, first_id });
                }
            }
            let counts = |hits: &[annotate::FeatureHits]| {
                let n = |q: f64| hits.iter().filter(|h| h.matches.first().is_some_and(|m| m.q_value <= q)).count();
                (n(0.01), n(0.05))
            };
            if decoys.is_some() {
                if per_run || done.len() == 1 {
                    for d in done.iter_mut() {
                        annotate::assign_q_values(&mut d.hits, fdr);
                        let (a, b) = counts(&d.hits);
                        log::info!("{} (polarity {}): {a} features annotated at q <= 0.01, {b} at q <= 0.05", d.label, d.run.polarity);
                    }
                } else {
                    let mut all: Vec<annotate::FeatureHits> = Vec::new();
                    let mut sizes = Vec::new();
                    for d in done.iter_mut() {
                        sizes.push(d.hits.len());
                        all.append(&mut d.hits);
                    }
                    annotate::assign_q_values(&mut all, fdr);
                    let (a, b) = counts(&all);
                    log::info!("pooled over {} runs: {a} features annotated at q <= 0.01, {b} at q <= 0.05", done.len());
                    let mut rest = all.into_iter();
                    for (d, n) in done.iter_mut().zip(sizes) {
                        d.hits = rest.by_ref().take(n).collect();
                        let (a, b) = counts(&d.hits);
                        log::info!("{} (polarity {}): {a} at q <= 0.01, {b} at q <= 0.05", d.label, d.run.polarity);
                    }
                }
            }
            let mut w = BufWriter::new(File::create(&out)?);
            annotate::write_header(&mut w)?;
            for d in &done {
                let mut m: Vec<annotate::Match> = d.hits.iter().flat_map(|h| h.matches.iter().cloned()).collect();
                if decoys.is_some() {
                    m.retain(|x| x.q_value <= max_q);
                }
                annotate::write_rows(&mut w, &m, &d.features, &d.run, &lib, d.first_id, &d.label)?;
            }
        }
        Cmd::Align { inputs, out, features_dir, ppm, fwhm, rt_tol, no_gap_fill } => {
            align(&inputs, &out, features_dir.as_deref(), ppm, fwhm, rt_tol, !no_gap_fill, &cal)?;
        }
    }
    Ok(())
}

/// A library for search: a `massmetab index` file (memory-mapped; its
/// build parameters must match `ap`), or a library read and prepared in
/// memory, with the entries `filter` keeps.
fn load_speclib(
    path: &std::path::Path,
    ap: &massrust_metab::annotate::AnnotateParams,
    filter: &massrust_metab::speclib::LibFilter,
) -> std::io::Result<massrust_metab::speclib::SpecLib> {
    use massrust_metab::annotate::EntryMeta;
    use massrust_metab::speclib::SpecLib;
    let t = Instant::now();
    if !path.is_dir() && SpecLib::is_speclib(path) {
        let lib = SpecLib::open(path)?;
        lib.check(ap).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: {e}", path.display())))?;
        log::info!(
            "{}: library file with {} entries ({:.2} GB) opened in {:.3} s",
            path.display(),
            lib.n_entries(),
            lib.n_bytes() as f64 / 1e9,
            t.elapsed().as_secs_f64()
        );
        return Ok(lib);
    }
    let lib = massrust_metab::library::Library::open(path)?;
    log::info!("{}: {} library spectra read in {:.1} s", path.display(), lib.len(), t.elapsed().as_secs_f64());
    let t = Instant::now();
    let source = path.file_name().map_or(String::new(), |s| s.to_string_lossy().into_owned());
    let sl = SpecLib::build(&lib, ap, &source, |e| filter.keep(&lib.meta(e)));
    log::info!(
        "library prepared ({} decoys, {}) in {:.1} s",
        ap.decoys.map_or("no", |d| d.label()),
        if filter.is_empty() { "all spectra".to_string() } else { format!("{filter:?}") },
        t.elapsed().as_secs_f64()
    );
    Ok(sl)
}

#[allow(clippy::too_many_arguments)]
fn align(
    inputs: &[PathBuf],
    out: &std::path::Path,
    features_dir: Option<&std::path::Path>,
    ppm: f64,
    fwhm: f32,
    rt_tol: f32,
    fill: bool,
    cal: &Calibrants,
) -> std::io::Result<()> {
    use massrust_metab::align::{self, AlignParams};
    use massrust_metab::features::{write_header, write_rows, Feature};
    let mut p = FeatureParams::new();
    p.traces.ppm = ppm;
    p.isotopes.ppm = ppm;
    p.ms2_ppm = ppm;
    p.adducts.ppm = ppm;
    p.peaks.fwhm = fwhm;
    let ap = AlignParams { ppm, rt_tol, ..Default::default() };
    let names: Vec<String> = inputs.iter().map(|x| x.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()).collect();
    // runs are read and processed in turn (memory), feature finding is
    // parallel inside; one entry per (input, polarity)
    let t = Instant::now();
    let mut per: Vec<(usize, LcmsRun, Vec<Feature>)> = Vec::new();
    for (k, path) in inputs.iter().enumerate() {
        for mut run in LcmsRun::open(path)? {
            let (f, s) = features_of(&mut run, &p, cal);
            log::info!("{} (polarity {}): {} features ({} with isotopes)", names[k], run.polarity, s.features, s.with_isotopes);
            if let Some(dir) = features_dir {
                std::fs::create_dir_all(dir)?;
                let sfx = match run.polarity { -1 => "neg", 1 => "pos", _ => "unk" };
                let mut w = BufWriter::new(File::create(dir.join(format!("{}.{sfx}.features.tsv", names[k])))?);
                write_header(&mut w)?;
                write_rows(&mut w, &f, run.polarity, 1, 1)?;
            }
            per.push((k, run, f));
        }
    }
    log::info!("feature finding: {:.1} s", t.elapsed().as_secs_f64());
    let mut w = BufWriter::new(File::create(out)?);
    let mut first_id = 1;
    let mut header = true;
    for pol in [1i8, -1, 0] {
        let idx: Vec<usize> = (0..per.len()).filter(|&i| per[i].1.polarity == pol).collect();
        if idx.is_empty() {
            continue;
        }
        // one column per input; inputs without this polarity stay empty
        let feats: Vec<Vec<Feature>> = (0..inputs.len()).map(|k| idx.iter().find(|&&i| per[i].0 == k).map(|&i| per[i].2.clone()).unwrap_or_default()).collect();
        let (reference, warps, marks) = align::warps(&feats, &ap);
        for k in 0..inputs.len() {
            log::info!("{}: {} landmarks, max shift {:.1} s{}", names[k], marks[k], warps[k].max_shift(), if k == reference { " (reference)" } else { "" });
        }
        let mut cons = align::cluster(&feats, &warps, &ap);
        if fill {
            let empty = massrust_metab::run::Ms1::default();
            let ms1: Vec<&massrust_metab::run::Ms1> =
                (0..inputs.len()).map(|k| idx.iter().find(|&&i| per[i].0 == k).map(|&i| &per[i].1.ms1).unwrap_or(&empty)).collect();
            let (n, n_noise) = align::gap_fill(&mut cons, &ms1, &warps, ppm);
            log::info!(
                "polarity {pol}: {n} cells gap-filled, {n_noise} of them at noise level (apex below {} x noise; detected -1)",
                align::FILL_MIN_SNR
            );
        }
        let full = cons.iter().filter(|c| c.n_detected() == inputs.len()).count();
        log::info!("polarity {pol}: {} consensus features, {} detected in all runs", cons.len(), full);
        align::write_matrix(&mut w, &cons, &names, pol, first_id, header)?;
        header = false;
        first_id += cons.len();
    }
    Ok(())
}
