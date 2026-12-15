use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use massrust_dia::{fasta, features, library, pipeline, predict, protein, quant, refine, run, speclib};

#[derive(Parser)]
#[command(name = "massdia", about = "Library-free DIA proteomics search")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build a refined library from the empirical data (`.emp.bin`) of
    /// first-pass searches with the same library.
    Refine {
        /// The library the first pass searched.
        lib: PathBuf,
        /// Empirical data of the runs.
        #[arg(long, num_args = 1.., required = true)]
        emp: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Quantify precursors and protein groups over runs searched with the
    /// same library.
    Quant {
        /// Precursor tables of the runs.
        #[arg(num_args = 1.., required = true)]
        tables: Vec<PathBuf>,
        /// Output prefix: writes <prefix>.precursors.tsv and
        /// <prefix>.proteins.tsv.
        #[arg(long)]
        out: PathBuf,
    },
    /// Predict the spectra, retention times and mobilities of an existing
    /// library again, e.g. for another instrument or collision energy.
    Repredict {
        lib: PathBuf,
        #[arg(long, env = "MASSDIA_PEPTDEEP")]
        models: PathBuf,
        /// Instrument as peptdeep knows it (Lumos, QE, timsTOF, ...).
        #[arg(long, default_value = "Lumos")]
        instrument: String,
        /// Normalised collision energy.
        #[arg(long, default_value_t = 25.0)]
        nce: f32,
        #[arg(long)]
        out: PathBuf,
    },
    /// Merge an extra predicted library (e.g. entrapment proteins) into a
    /// library, leaving out peptides already in it (I read as L).
    Merge {
        lib: PathBuf,
        #[arg(long)]
        extra: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Write a random subset of a predicted library (every target with
    /// probability 1/`every`, with its decoys), for development.
    Subset {
        lib: PathBuf,
        #[arg(long)]
        every: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Digest a FASTA and report the size of the in-silico library.
    Library {
        fasta: PathBuf,
    },
    /// Build the library and predict it with the AlphaPeptDeep models.
    Predict {
        fasta: PathBuf,
        /// Directory of the exported models.
        #[arg(long, env = "MASSDIA_PEPTDEEP")]
        models: PathBuf,
        /// Predict only the first N precursors (for timing).
        #[arg(long)]
        limit: Option<usize>,
        /// Write the predicted library here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Instrument as peptdeep knows it (Lumos, QE, timsTOF, ...):
        /// Lumos suits Orbitrap and Astral, timsTOF timsTOF.
        #[arg(long, default_value = "Lumos")]
        instrument: String,
        /// Normalised collision energy (25 for Lumos, 30 for timsTOF).
        #[arg(long, default_value_t = 25.0)]
        nce: f32,
    },
    /// Search a DIA run with a predicted library.
    Search {
        raw: PathBuf,
        /// The predicted library (from `predict --out`).
        #[arg(long)]
        lib: PathBuf,
        /// Output table of precursors.
        #[arg(long)]
        out: PathBuf,
        /// Retention time tolerance after calibration, in multiples of the
        /// 95% quantile of the identifications' deviations.
        #[arg(long, default_value_t = 3.0)]
        rt_factor: f32,
        /// Ridge penalty of the retention time correction (0: off).
        #[arg(long, default_value_t = 10.0)]
        rt_ridge: f64,
        /// Targets the MLP is trained on.
        #[arg(long, value_enum, default_value_t = pipeline::MlpTrain::Auto)]
        mlp_train: pipeline::MlpTrain,
        /// Hidden layer sizes of the MLP, comma separated.
        #[arg(long, value_delimiter = ',', default_values_t = vec![64usize, 32])]
        mlp_hidden: Vec<usize>,
        /// MLP networks per fold (different initialisations, averaged).
        #[arg(long, default_value_t = 5)]
        mlp_ensemble: usize,
        /// First initialisation seed of the MLP ensemble.
        #[arg(long, default_value_t = 1)]
        mlp_seed: u64,
        /// MLP self-training rounds on the targets at 5% FDR under the best
        /// score so far (0: off).
        #[arg(long, default_value_t = 8)]
        mlp_self_rounds: usize,
        /// Rescore with the fraction of fragments explained by co-eluting
        /// identifications (feature `explained_fraction`).
        #[arg(long)]
        explained: bool,
        /// Score the semi-supervised rounds start from.
        #[arg(long, value_enum, default_value_t = pipeline::InitialScore::Combined)]
        initial_score: pipeline::InitialScore,
        /// Score with the linear model only.
        #[arg(long)]
        no_mlp: bool,
    },
    /// Development: score candidates written by a search run with
    /// MASSDIA_DUMP_CANDIDATES again, and report identifications.
    Rescore {
        candidates: PathBuf,
        #[arg(long)]
        lib: PathBuf,
        #[arg(long, default_value_t = 8)]
        mlp_self_rounds: usize,
        #[arg(long, default_value_t = 5)]
        mlp_ensemble: usize,
        #[arg(long, default_value_t = 1)]
        mlp_seed: u64,
        #[arg(long, value_enum, default_value_t = pipeline::InitialScore::Combined)]
        initial_score: pipeline::InitialScore,
        #[arg(long, value_enum, default_value_t = pipeline::MlpTrain::Auto)]
        mlp_train: pipeline::MlpTrain,
    },
    /// Load a DIA run and describe its windows and scans.
    Inspect {
        raw: PathBuf,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    match Cli::parse().command {
        Command::Library { fasta: path } => {
            let proteins = fasta::read(BufReader::new(File::open(&path)?))?;
            let t = std::time::Instant::now();
            let lib = library::build(&proteins, &library::LibraryParams::default());
            println!(
                "{} proteins, {} peptides, {} precursors ({} targets) in {:.1} s",
                proteins.len(),
                lib.peptides.len(),
                lib.precursors.len(),
                lib.targets(),
                t.elapsed().as_secs_f64()
            );
        }
        Command::Predict { fasta: path, models, limit, out, instrument, nce } => {
            let bytes = std::fs::read(&path)?;
            let proteins = fasta::read(BufReader::new(&bytes[..]))?;
            let lp = library::LibraryParams::default();
            let sp = speclib::SpecLibParams { nce, ..Default::default() };
            let mut lib = library::build(&proteins, &lp);
            if let Some(n) = limit {
                // keep whole target-decoy pairs
                lib.precursors.truncate(n);
                let len = lib.precursors.len();
                lib.precursors.retain(|p| p.target.map_or(true, |t| (t as usize) < len));
            }
            let model = predict::PeptDeep::load(&models, &lib.modifications, &instrument)?;
            let t = std::time::Instant::now();
            let sl = speclib::predict(&lib, &model, &sp)?;
            let secs = t.elapsed().as_secs_f64();
            println!(
                "{} precursors ({} targets) predicted in {:.1} s ({:.0} targets/s), {} fragments",
                lib.precursors.len(),
                lib.targets(),
                secs,
                lib.targets() as f64 / secs,
                sl.frag_mz.len()
            );
            if let Some(out) = out {
                let key = format!("fasta {} {:016x}; {lp:?}; {sp:?}; limit {limit:?}; models {} {instrument}", bytes.len(), fnv1a(&bytes), models.display());
                speclib::Cached { key, library: lib, speclib: sl }.save(&out)?;
                println!("written {}", out.display());
            }
        }
        Command::Subset { lib, every, out } => {
            let c = speclib::Cached::load(&lib)?;
            let s = c.subset(|t| massrust_dia::mlp::Rng::new(t as u64 ^ 0x5eed).next_u64() % every == 0);
            println!("{} of {} precursors", s.library.precursors.len(), c.library.precursors.len());
            s.save(&out)?;
        }
        Command::Repredict { lib, models, instrument, nce, out } => {
            let c = speclib::Cached::load(&lib)?;
            let model = predict::PeptDeep::load(&models, &c.library.modifications, &instrument)?;
            let sp = speclib::SpecLibParams { nce, ..Default::default() };
            let t = std::time::Instant::now();
            let sl = speclib::predict(&c.library, &model, &sp)?;
            println!("{} precursors predicted in {:.1} s ({instrument}, NCE {nce})", c.library.precursors.len(), t.elapsed().as_secs_f64());
            let key = format!("{}; repredicted {instrument} NCE {nce}", c.key);
            speclib::Cached { key, library: c.library, speclib: sl }.save(&out)?;
        }
        Command::Rescore { candidates, lib, mlp_self_rounds, mlp_ensemble, mlp_seed, initial_score, mlp_train } => {
            let c = speclib::Cached::load(&lib)?;
            let f = std::io::BufReader::new(std::fs::File::open(&candidates)?);
            let cands: Vec<pipeline::Scored> = bincode::deserialize_from(f).map_err(std::io::Error::other)?;
            let t = std::time::Instant::now();
            let p = pipeline::SearchParams { mlp_self_rounds, mlp_ensemble, mlp_seed, initial_score, mlp_train, ..Default::default() };
            let res = pipeline::score(&cands, &c.library, &p);
            let ids = res.iter().filter(|r| !r.decoy && r.q <= 0.01).count();
            println!("{ids} target precursors at 1% FDR ({} candidates, {} scored); {:.1} s", cands.len(), res.len(), t.elapsed().as_secs_f64());
        }
        Command::Merge { lib, extra, out } => {
            let a = speclib::Cached::load(&lib)?;
            let b = speclib::Cached::load(&extra)?;
            let (m, left_out) = a.merge(&b)?;
            println!("merged: {} precursors ({} + {}; {} extra targets already in the library left out)", m.library.precursors.len(), a.library.precursors.len(), m.library.precursors.len() - a.library.precursors.len(), left_out);
            m.save(&out)?;
        }
        Command::Refine { lib, emp, out } => {
            let c = speclib::Cached::load(&lib)?;
            let runs = emp.iter().map(|p| pipeline::EmpiricalRun::load(p)).collect::<std::io::Result<Vec<_>>>()?;
            let (r, observed) = refine::refine(&c, &runs, &refine::RefineParams::default());
            println!("refined library: {} precursors ({} targets with empirical spectra)", r.library.precursors.len(), observed);
            r.save(&out)?;
        }
        Command::Quant { tables, out } => {
            use std::io::Write;
            let runs = tables.iter().map(|p| quant::read_table(BufReader::new(File::open(p)?))).collect::<std::io::Result<Vec<_>>>()?;
            let names: Vec<String> = tables.iter().map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()).collect();
            let (precs, prots) = quant::quantify(&runs, &quant::QuantParams::default());
            let fmt = |v: &Option<f32>| v.map_or("NA".to_string(), |x| format!("{x:.1}"));
            let mut w = std::io::BufWriter::new(File::create(out.with_extension("precursors.tsv"))?);
            writeln!(w, "precursor\tmodified_sequence\tcharge\tproteins\tglobal_q\tquality\t{}", names.join("\t"))?;
            for p in &precs {
                writeln!(w, "{}\t{}\t{}\t{}\t{:.5}\t{:.3}\t{}", p.precursor, p.modified_sequence, p.charge, p.proteins.join(";"), p.global_q, p.quality, p.quantity.iter().map(fmt).collect::<Vec<_>>().join("\t"))?;
            }
            let mut w = std::io::BufWriter::new(File::create(out.with_extension("proteins.tsv"))?);
            writeln!(w, "proteins\tq\tprecursors\t{}", names.join("\t"))?;
            for g in &prots {
                writeln!(w, "{}\t{:.5}\t{}\t{}", g.proteins.join(";"), g.q, g.precursors.len(), g.quantity.iter().map(fmt).collect::<Vec<_>>().join("\t"))?;
            }
            let per_run: Vec<usize> = (0..runs.len()).map(|j| precs.iter().filter(|p| p.quantity[j].is_some()).count()).collect();
            println!("{} precursors (per run {:?}), {} protein groups at 1% FDR", precs.len(), per_run, prots.iter().filter(|g| g.q <= 0.01).count());
        }
        Command::Search { raw, lib, out, rt_factor, rt_ridge, mlp_train, mlp_hidden, mlp_ensemble, mlp_seed, mlp_self_rounds, explained, initial_score, no_mlp } => {
            let t = std::time::Instant::now();
            let cached = speclib::Cached::load(&lib)?;
            log::info!("library: {} precursors, loaded in {:.1} s", cached.library.precursors.len(), t.elapsed().as_secs_f64());
            let run = run::DiaRun::open(&raw)?;
            log::info!("run: {}", run.summary());
            let (cal, res) = pipeline::search(&run, &cached.library, &cached.speclib, &pipeline::SearchParams { rt_factor, rt_ridge, mlp_train, mlp_hidden, mlp_ensemble, mlp_seed, mlp_self_rounds, explained: !explained, initial_score, mlp: !no_mlp, ..Default::default() });
            let lib = &cached.library;
            let mut w = std::io::BufWriter::new(File::create(&out)?);
            use std::io::Write;
            writeln!(w, "precursor\tmodified_sequence\tcharge\tmz\tdecoy\tproteins\trt\trt_predicted\tscore\tq\tquantity\t{}", features::NAMES.join("\t"))?;
            for r in &res {
                let p = &lib.precursors[r.precursor as usize];
                let pep = &lib.peptides[p.peptide as usize];
                let prots: Vec<&str> = lib.peptide_proteins[p.peptide as usize].iter().map(|k| lib.protein_accessions[*k as usize].as_str()).collect();
                let f: Vec<String> = r.features.iter().map(|x| format!("{x:.4}")).collect();
                writeln!(
                    w,
                    "{}\t{}\t{}\t{:.5}\t{}\t{}\t{:.2}\t{:.2}\t{:.4}\t{:.5}\t{:.1}\t{}",
                    r.precursor,
                    pep.modified_sequence(&lib.modifications),
                    p.charge,
                    p.mz,
                    r.decoy as u8,
                    prots.join(";"),
                    r.rt,
                    cal.expected_rt(lib, &cached.speclib, r.precursor as usize),
                    r.score,
                    r.q,
                    r.quantity,
                    f.join("\t")
                )?;
            }
            let pgs = protein::groups(lib, &res, 0.01);
            let pg_path = out.with_extension("proteins.tsv");
            let mut w = std::io::BufWriter::new(File::create(&pg_path)?);
            writeln!(w, "proteins\tdecoy\tscore\tq\tprecursors\tquantity")?;
            for g in &pgs {
                let names: Vec<&str> = g.proteins.iter().map(|k| lib.protein_accessions[*k as usize].as_str()).collect();
                writeln!(w, "{}\t{}\t{:.4}\t{:.5}\t{}\t{:.1}", names.join(";"), g.decoy as u8, g.score, g.q, g.precursors.len(), g.quantity)?;
            }
            println!("{} target protein groups at 1% FDR", pgs.iter().filter(|g| !g.decoy && g.q <= 0.01).count());
            let ids = res.iter().filter(|r| !r.decoy && r.q <= 0.01).count();
            let emp = pipeline::empirical(&run, lib, &cached.speclib, &cal, &res, 0.01);
            let emp_path = out.with_extension("emp.bin");
            emp.save(&emp_path)?;
            println!(
                "{ids} target precursors at 1% FDR ({} scored); rt tolerance {:.1} s, fragment {:.2} +- {:.1} ppm, ms1 {:.2} +- {:.1} ppm; {:.1} s",
                res.len(),
                cal.rt_tolerance,
                cal.fragment_offset,
                cal.ppm,
                cal.ms1_offset,
                cal.ms1_ppm,
                t.elapsed().as_secs_f64()
            );
        }
        Command::Inspect { raw } => {
            let t = std::time::Instant::now();
            let run = run::DiaRun::open(&raw)?;
            println!("{}", run.summary());
            for (w, s) in run.windows.iter().zip(&run.ms2).take(5) {
                println!("  window {:.3}..{:.3}: {} scans", w.lower, w.upper, s.len());
            }
            println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
        }
    }
    Ok(())
}

/// FNV-1a 64 bit digest.
fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ *x as u64).wrapping_mul(0x0100_0000_01b3))
}
