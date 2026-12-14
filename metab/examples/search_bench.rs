//! Speed of Flash entropy search on a library: every `step`-th library
//! spectrum is cleaned and searched against the library of its polarity.
//!
//! Usage: cargo run --release --example search_bench -- library.msp [step]

use std::path::Path;
use std::time::Instant;

use massrust_metab::annotate::{AnnotateParams, LibraryIndex};
use massrust_metab::entropy::{clean_spectrum, CleanParams, Peaks, Scratch, SearchMode};
use massrust_metab::library::Library;
use rayon::prelude::*;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let step: usize = args.get(2).map_or(10, |s| s.parse().unwrap());
    let t = Instant::now();
    let lib = Library::open(Path::new(&args[1]))?;
    println!("{} entries read in {:.1} s", lib.len(), t.elapsed().as_secs_f64());
    let p = AnnotateParams::default();
    for pol in [1i8, -1] {
        let t = Instant::now();
        let idx = LibraryIndex::new(&lib, pol, &p);
        println!(
            "polarity {pol}: {} spectra, {} peaks indexed in {:.2} s",
            idx.index.len(),
            idx.index.n_peaks(),
            t.elapsed().as_secs_f64()
        );
        let queries: Vec<(usize, f64, Peaks)> = idx
            .entries
            .iter()
            .step_by(step)
            .map(|&i| {
                let e = &lib.entries[i];
                let prec = e.precursor_mz.unwrap();
                (i, prec, clean_spectrum(e.peaks(), &CleanParams::for_search(prec, 1.6)))
            })
            .collect();
        for mode in [SearchMode::Identity, SearchMode::Open, SearchMode::NeutralLoss, SearchMode::Hybrid] {
            let mut s = Scratch::default();
            let t = Instant::now();
            let mut self_top = 0;
            for (i, prec, q) in &queries {
                let tol = prec * 10e-6;
                idx.index.search(mode, *prec, (prec - tol, prec + tol), q, 0.02, &mut s);
                let h = idx.index.hits(&s, 0.5, 10);
                if h.first().is_some_and(|h| idx.entries[h.spectrum] == *i || h.similarity > 0.999) {
                    self_top += 1;
                }
            }
            let single = queries.len() as f64 / t.elapsed().as_secs_f64();
            let t = Instant::now();
            let n: usize = queries
                .par_iter()
                .map_init(Scratch::default, |s, (_, prec, q)| {
                    let tol = prec * 10e-6;
                    idx.index.search(mode, *prec, (prec - tol, prec + tol), q, 0.02, s);
                    idx.index.hits(s, 0.5, 10).len()
                })
                .sum();
            let multi = queries.len() as f64 / t.elapsed().as_secs_f64();
            println!(
                "  {mode:?}: {} queries, {single:.0} spectra/s on 1 thread, {multi:.0} spectra/s on {} threads; self (or score 1) top hit {:.1}%, {n} hits >= 0.5",
                queries.len(),
                rayon::current_num_threads(),
                100.0 * self_top as f64 / queries.len() as f64
            );
        }
    }
    Ok(())
}
