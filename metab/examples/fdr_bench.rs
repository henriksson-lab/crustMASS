//! Calibration of annotation q-values, library against library: the
//! MassBank contributors are split into two folds (balanced by record
//! count; one lab under several prefixes stays together). Each fold's
//! spectra are searched against the other fold plus decoys (identity
//! search, weighted entropy), so the same compound measured by different
//! labs is the correct match. Ground truth: first InChIKey block equal.
//! Estimated q-value thresholds are compared with the true false discovery
//! proportion, on all queries and on queries whose compound is in the
//! searched fold.
//!
//! Usage: cargo run --release --example fdr_bench -- library.msp [seed] [min_similarity]

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use massrust_metab::annotate::{AnnotateParams, LibraryIndex};
use massrust_metab::decoy::{DecoyMethod, FdrMethod, QValues, QueryScores};
use massrust_metab::entropy::Scratch;
use massrust_metab::library::Library;
use rayon::prelude::*;

/// Contributor group of a MassBank accession (`MSBNK-<contributor>-...`).
fn contributor(id: &str) -> String {
    let c = id
        .strip_prefix("MSBNK-")
        .and_then(|r| r.rsplit_once('-'))
        .map_or(id, |x| x.0)
        .to_ascii_lowercase();
    for lab in ["eawag", "riken"] {
        if c.starts_with(lab) {
            return lab.to_string();
        }
    }
    c
}

/// One query's outcome against one decoy method.
#[derive(Clone, Copy)]
struct Outcome {
    scores: QueryScores,
    /// Best target hit has the query's compound.
    correct: bool,
    /// The query's compound is in the searched fold (same polarity).
    present: bool,
    /// Best target hit has the query's molecular formula (an isomer when
    /// not correct).
    same_formula: bool,
    /// Library entry of the best target hit.
    hit: usize,
}

fn norm(f: &str) -> String {
    f.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

const ALPHAS: [f64; 4] = [0.01, 0.05, 0.1, 0.2];

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let seed: u64 = args.get(2).map_or(0x5EED_DEC0, |s| s.parse().unwrap());
    let min_sim: f32 = args.get(3).map_or(0.0, |s| s.parse().unwrap());
    let t = Instant::now();
    let lib = Library::open(Path::new(&args[1]))?;
    println!("{} entries read in {:.1} s", lib.len(), t.elapsed().as_secs_f64());
    let key: Vec<String> = lib
        .entries
        .iter()
        .map(|e| {
            if e.inchikey.len() >= 14 {
                e.inchikey[..14].to_string()
            } else {
                String::new()
            }
        })
        .collect();
    let group: Vec<String> = lib.entries.iter().map(|e| contributor(&e.id)).collect();
    // folds: groups by decreasing size, each to the smaller fold
    let mut size: HashMap<&str, usize> = HashMap::new();
    for (g, k) in group.iter().zip(&key) {
        if !k.is_empty() {
            *size.entry(g.as_str()).or_default() += 1;
        }
    }
    let mut groups: Vec<(&str, usize)> = size.into_iter().collect();
    groups.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let mut fold_of: HashMap<&str, usize> = HashMap::new();
    let mut tot = [0usize; 2];
    for (g, n) in &groups {
        let f = if tot[0] <= tot[1] { 0 } else { 1 };
        tot[f] += n;
        fold_of.insert(g, f);
    }
    for (f, n) in tot.iter().enumerate() {
        let mut gs: Vec<&str> = groups.iter().filter(|g| fold_of[g.0] == f).map(|g| g.0).collect();
        gs.sort();
        println!("fold {f}: {n} spectra with InChIKey from {}", gs.join(", "));
    }
    let fold: Vec<usize> = group.iter().map(|g| fold_of.get(g.as_str()).copied().unwrap_or(0)).collect();

    let methods = [DecoyMethod::Naive, DecoyMethod::Spectrum, DecoyMethod::Mirror];
    let mut out: Vec<Vec<Outcome>> = vec![Vec::new(); methods.len()];
    let mut queries_all: Vec<usize> = Vec::new();
    for pol in [1i8, -1] {
        for f in 0..2 {
            let in_lib = |i: usize| fold[i] != f && !key[i].is_empty();
            let queries: Vec<usize> = (0..lib.len())
                .filter(|&i| fold[i] == f && !key[i].is_empty() && lib.entries[i].polarity == pol && lib.entries[i].ms_level != 1)
                .filter(|&i| lib.entries[i].precursor_mz.is_some())
                .collect();
            for (mi, &method) in methods.iter().enumerate() {
                let p = AnnotateParams {
                    decoys: Some(method),
                    decoy_seed: seed,
                    min_similarity: min_sim,
                    ..Default::default()
                };
                let t = Instant::now();
                let idx = LibraryIndex::with_entries(&lib, pol, &p, in_lib);
                let present: HashSet<&str> = idx.entries.iter().map(|&i| key[i].as_str()).collect();
                let tb = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let res: Vec<Outcome> = queries
                    .par_iter()
                    .map_init(Scratch::default, |s, &q| {
                        let e = &lib.entries[q];
                        let prec = e.precursor_mz.unwrap();
                        let peaks = p.clean(prec, e.peaks());
                        let h = idx.search(prec, &peaks, &p, s);
                        let best = h.targets.first();
                        Outcome {
                            scores: QueryScores {
                                target: best.map_or(f32::NEG_INFINITY, |b| b.similarity),
                                decoy: h.decoy.map_or(f32::NEG_INFINITY, |d| d.similarity),
                            },
                            correct: best.is_some_and(|b| key[idx.entries[b.spectrum]] == key[q]),
                            present: present.contains(key[q].as_str()),
                            same_formula: best.is_some_and(|b| norm(&lib.entries[idx.entries[b.spectrum]].formula) == norm(&e.formula)),
                            hit: best.map_or(usize::MAX, |b| idx.entries[b.spectrum]),
                        }
                    })
                    .collect();
                if mi == 0 {
                    println!(
                        "polarity {pol}, queries fold {f}: {} queries ({} with compound in library), {} library spectra",
                        res.len(),
                        res.iter().filter(|r| r.present).count(),
                        idx.n_targets
                    );
                }
                println!("  {:8}: index with decoys {tb:.2} s, search {:.2} s", method.label(), t.elapsed().as_secs_f64());
                if mi == 0 {
                    queries_all.extend(queries.iter().copied());
                }
                out[mi].extend(res);
            }
        }
    }

    let o = &out[0];
    let with_hit = o.iter().filter(|r| r.scores.target > f32::NEG_INFINITY).count();
    let wrong = o.iter().filter(|r| r.scores.target > f32::NEG_INFINITY && !r.correct).count();
    println!(
        "\n{} queries, {} present; {} with a target hit, of which {:.1}% wrong ({:.1}% among present)",
        o.len(),
        o.iter().filter(|r| r.present).count(),
        with_hit,
        100.0 * wrong as f64 / with_hit as f64,
        100.0 * o.iter().filter(|r| r.present && r.scores.target > f32::NEG_INFINITY && !r.correct).count() as f64
            / o.iter().filter(|r| r.present && r.scores.target > f32::NEG_INFINITY).count() as f64
    );
    println!("\nWrong best target hits by score: share with the query's molecular formula (isomers)\n");
    println!("| score | wrong | same formula | wrong, query present | same formula |");
    println!("|---|---:|---:|---:|---:|");
    for (lo, hi) in [(0.0f32, 0.5f32), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)] {
        let w: Vec<&Outcome> = o.iter().filter(|r| r.scores.target >= lo && r.scores.target < hi && !r.correct).collect();
        let wp: Vec<&&Outcome> = w.iter().filter(|r| r.present).collect();
        println!(
            "| {lo:.1}-{:.1} | {} | {:.1}% | {} | {:.1}% |",
            hi.min(1.0),
            w.len(),
            100.0 * w.iter().filter(|r| r.same_formula).count() as f64 / w.len().max(1) as f64,
            wp.len(),
            100.0 * wp.iter().filter(|r| r.same_formula).count() as f64 / wp.len().max(1) as f64
        );
    }
    if std::env::var_os("FDR_DUMP").is_some() {
        let mut k = 0;
        for (r, &q) in o.iter().zip(&queries_all) {
            if r.scores.target >= 0.9 && !r.correct && r.present {
                k += 1;
                if k % 40 == 0 {
                    let (a, b) = (&lib.entries[q], &lib.entries[r.hit]);
                    println!(
                        "{:.3} {} {} {} {} | {} {} {} {}",
                        r.scores.target, a.id, a.name, a.formula, a.inchikey, b.id, b.name, b.formula, b.inchikey
                    );
                }
            }
        }
    }
    println!("\nFixed similarity thresholds without decoys (best target hit):\n");
    println!("| subset | threshold | accepted | correct | true FDP | FDP, formula |");
    println!("|---|---:|---:|---:|---:|---:|");
    for (name, sub) in [("all", false), ("present", true)] {
        for th in [0.5f32, 0.6, 0.7, 0.8, 0.9] {
            let acc: Vec<&Outcome> = o.iter().filter(|r| (!sub || r.present) && r.scores.target >= th).collect();
            let c = acc.iter().filter(|r| r.correct).count();
            let cf = acc.iter().filter(|r| r.correct || r.same_formula).count();
            let n = acc.len().max(1) as f64;
            println!(
                "| {name} | {th:.1} | {} | {c} | {:.3} | {:.3} |",
                acc.len(),
                1.0 - c as f64 / n,
                1.0 - cf as f64 / n
            );
        }
    }
    // oracle: most correct hits at a true FDP <= alpha
    println!("\nOracle (true FDP known), best target hit by score:\n");
    println!("| subset | true FDP <= | accepted | correct | threshold |");
    println!("|---|---:|---:|---:|---:|");
    for (name, sub) in [("all", false), ("present", true)] {
        let mut v: Vec<&Outcome> = o.iter().filter(|r| (!sub || r.present) && r.scores.target > f32::NEG_INFINITY).collect();
        v.sort_by(|a, b| b.scores.target.total_cmp(&a.scores.target));
        for a in ALPHAS {
            let (mut c, mut best) = (0usize, (0usize, 0usize, f32::NAN));
            for (k, r) in v.iter().enumerate() {
                c += r.correct as usize;
                let n = k + 1;
                let last = k + 1 == v.len() || v[k + 1].scores.target < r.scores.target;
                if last && (n - c) as f64 <= a * n as f64 && c > best.1 {
                    best = (n, c, r.scores.target);
                }
            }
            println!("| {name} | {a:.2} | {} | {} | {:.3} |", best.0, best.1, best.2);
        }
    }
    for fm in [FdrMethod::Concatenated, FdrMethod::Separate, FdrMethod::SeparateNoPi0] {
        println!("\n{} FDR: estimated q-value threshold vs true FDP\n", fm.label());
        println!("| decoys | subset | pi0 (true; formula) | q <= | accepted | correct | true FDP | FDP, formula | score threshold |");
        println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
        for (mi, method) in methods.iter().enumerate() {
            for (name, sub) in [("all", false), ("present", true)] {
                let v: Vec<&Outcome> = out[mi].iter().filter(|r| !sub || r.present).collect();
                let scores: Vec<QueryScores> = v.iter().map(|r| r.scores).collect();
                let qv = QValues::new(&scores, fm);
                // among queries with a target hit, as pi0 is estimated
                let hits = v.iter().filter(|r| r.scores.target > f32::NEG_INFINITY).count();
                let true_pi0 = v.iter().filter(|r| r.scores.target > f32::NEG_INFINITY && !r.correct).count() as f64 / hits.max(1) as f64;
                let true_pi0f = v
                    .iter()
                    .filter(|r| r.scores.target > f32::NEG_INFINITY && !r.correct && !r.same_formula)
                    .count() as f64
                    / hits.max(1) as f64;
                for a in ALPHAS {
                    // accepted: target hits with q <= a; in the competition only
                    // queries whose target beat the decoy
                    let acc: Vec<&&Outcome> = v
                        .iter()
                        .filter(|r| r.scores.target > f32::NEG_INFINITY && qv.q(r.scores.target) <= a)
                        .filter(|r| fm != FdrMethod::Concatenated || !r.scores.decoy_wins())
                        .collect();
                    let c = acc.iter().filter(|r| r.correct).count();
                    let cf = acc.iter().filter(|r| r.correct || r.same_formula).count();
                    println!(
                        "| {} | {name} | {:.3} ({:.3}; {:.3}) | {a:.2} | {} | {c} | {:.3} | {:.3} | {} |",
                        method.label(),
                        qv.pi0,
                        true_pi0,
                        true_pi0f,
                        acc.len(),
                        1.0 - c as f64 / acc.len().max(1) as f64,
                        1.0 - cf as f64 / acc.len().max(1) as f64,
                        qv.threshold(a).map_or("-".to_string(), |x| format!("{x:.3}"))
                    );
                }
            }
        }
    }
    Ok(())
}
