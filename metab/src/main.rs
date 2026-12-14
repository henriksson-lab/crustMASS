use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use massrust_metab::{find_features, run::LcmsRun, FeatureParams};

#[derive(Parser)]
#[command(name = "massmetab", about = "Untargeted LC-MS/MS metabolomics")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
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
}

fn main() -> std::io::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    match Cli::parse().cmd {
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
            let runs = LcmsRun::open(&input)?;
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
            for run in &runs {
                log::info!("{}", run.summary());
                let t = Instant::now();
                let (f, s) = find_features(run, &p);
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
    }
    Ok(())
}
