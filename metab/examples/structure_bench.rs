//! Structure ranking from predicted fingerprints on the ENTACT mixtures
//! (MassIVE MSV000091754): for each feature with MS2 whose m/z is the
//! [M+H]+ / [M-H]- of a mix compound (5 ppm), candidates within `ppm` of
//! the neutral mass are ranked by `structure::Candidates::rank` with the
//! logits averaged over the feature's MS2 scans. Reports the rank of the
//! best-ranked mix compound of that mass among the candidates.
//!
//! Usage: cargo run --release --example structure_bench -- model.bin candidates.mscand lists_dir ppm run.mzML...

use std::collections::HashSet;
use std::path::Path;

use massrust_metab::decoy::PROTON;
use massrust_metab::run::LcmsRun;
use massrust_metab::structure::{clean_query, Candidates, Instrument, Model};
use massrust_metab::{find_features, FeatureParams};
use rayon::prelude::*;

fn csv_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut q = false;
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if q && it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            '"' => q = !q,
            ',' if !q => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// Mix compounds: (first InChIKey block, neutral monoisotopic mass).
fn read_mix(path: &Path) -> std::io::Result<Vec<(String, f64)>> {
    let text = String::from_utf8_lossy(&std::fs::read(path)?).into_owned();
    let mut lines = text.lines();
    let head = csv_fields(lines.next().unwrap_or(""));
    let col = |n: &str| head.iter().position(|h| h.trim() == n);
    let (ki, mi) = (col("InChIKey").unwrap(), col("mz").or(col("MonoisotopicMass")).unwrap());
    Ok(lines
        .filter_map(|l| {
            let f = csv_fields(l);
            let k = f.get(ki)?.trim().to_ascii_uppercase();
            let m: f64 = f.get(mi)?.trim().parse().ok()?;
            (k.len() >= 14).then(|| (k[..14].to_string(), m))
        })
        .collect())
}

/// Per feature and mode: rank of the true compound (None if not ranked),
/// candidates, polarity, top-1 probability.
type Outcome = (Option<usize>, usize, i8, f32);
/// Per mode: rank, top-1 probability, candidates; and whether the true compound is a candidate.
type FeatureResult = ([(Option<usize>, f32, usize); 3], bool);

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let model = Model::open(Path::new(&a[1]))?;
    let cands = Candidates::open(Path::new(&a[2]))?;
    let lists = Path::new(&a[3]);
    let ppm: f64 = a[4].parse().unwrap();
    eprintln!("{} candidates, {} fingerprint bits", cands.len(), model.n_bits);
    let cand_keys: HashSet<String> = (0..cands.len()).map(|i| cands.get(i).inchikey.get(..14).unwrap_or("").to_string()).collect();
    let weights = cands.prior_weights(&model.prior_weights);
    let none = vec![0.0; weights.len()];
    eprintln!("score scale {}, prior weights {:?}", model.score_scale, weights);
    // per mode (fingerprint only, with prior): (rank or None, candidates, polarity, top-1 probability)
    // mode 2: with prior, only candidates of a mix compound's formula (oracle upper bound for a formula filter)
    let mut results: [Vec<Outcome>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let formula_of: std::collections::HashMap<String, String> = (0..cands.len())
        .map(|i| {
            let c = cands.get(i);
            (c.inchikey.get(..14).unwrap_or("").to_string(), c.formula.to_string())
        })
        .collect();
    let mut n_true_absent = 0;
    for path in &a[5..] {
        let name = Path::new(path).file_name().unwrap().to_string_lossy().to_ascii_lowercase();
        let Some(n) = name.split("mix").nth(1).map(|r| r.chars().take_while(|c| c.is_ascii_digit()).collect::<String>()) else { continue };
        let mix = read_mix(&lists.join(format!("Mix{n}_CmpdList.csv")))?;
        for run in LcmsRun::open(Path::new(path))? {
            let pol = run.polarity;
            let (f, _) = find_features(&run, &FeatureParams::new());
            let res: Vec<Option<FeatureResult>> = f
                .par_iter()
                .filter(|x| !x.ms2.is_empty())
                .map(|x| {
                    let mz = x.mz();
                    let neutral = mz - pol as f64 * PROTON;
                    let truth: Vec<&String> = mix.iter().filter(|(_, m)| (m - neutral).abs() <= neutral * 5e-6).map(|(k, _)| k).collect();
                    if truth.is_empty() {
                        return None;
                    }
                    let adduct = if pol > 0 { "[M+H]+" } else { "[M-H]-" };
                    let mut z = vec![0f32; model.n_bits];
                    let mut k = 0;
                    for &si in &x.ms2 {
                        let s = &run.ms2[si];
                        let q = clean_query(s.precursor_mz, s.mz.iter().copied().zip(s.intensity.iter().copied()));
                        if q.is_empty() {
                            continue;
                        }
                        let l = model.logits(s.precursor_mz, &q, adduct, Instrument::Orbitrap, pol);
                        for (a, b) in z.iter_mut().zip(&l) {
                            *a += b;
                        }
                        k += 1;
                    }
                    if k == 0 {
                        return None;
                    }
                    for v in z.iter_mut() {
                        *v /= k as f32;
                    }
                    let present = truth.iter().any(|t| cand_keys.contains(*t));
                    let mut out = [(None, 0f32, 0usize); 3];
                    let formulas: HashSet<&str> = truth.iter().filter_map(|t| formula_of.get(*t).map(|s| s.as_str())).collect();
                    for (m, w) in [&none, &weights, &weights].into_iter().enumerate() {
                        let mut ranked = cands.rank_with(neutral, ppm, &z, model.score_scale, w);
                        if m == 2 {
                            ranked.retain(|r| formulas.contains(cands.get(r.index).formula));
                            if let Some(top) = ranked.first().map(|r| r.total as f64) {
                                let sum: f64 = ranked.iter().map(|r| (r.total as f64 - top).exp()).sum();
                                for r in &mut ranked {
                                    r.probability = ((r.total as f64 - top).exp() / sum) as f32;
                                }
                            }
                        }
                        let rank = ranked.iter().position(|r| cands.get(r.index).inchikey.get(..14).is_some_and(|k| truth.iter().any(|t| *t == k)));
                        out[m] = (rank.map(|r| r + 1), ranked.first().map_or(0.0, |r| r.probability), ranked.len());
                    }
                    Some((out, present))
                })
                .collect();
            for (out, present) in res.into_iter().flatten() {
                if !present {
                    n_true_absent += 1;
                    continue;
                }
                for m in 0..3 {
                    results[m].push((out[m].0, out[m].2, pol, out[m].1));
                }
            }
            eprintln!("{name} polarity {pol}: {} features at mix masses with MS2 so far", results[0].len());
        }
    }
    println!("features at mix masses with MS2 and the true compound among the candidates: {} ({} without it)", results[0].len(), n_true_absent);
    for (m, results) in results.iter().enumerate() {
        println!(
            "\n### {}\n",
            ["fingerprint only", "fingerprint and prior", "fingerprint and prior, true formula only (oracle)"][m]
        );
        println!("| polarity | candidates | n | top-1 % | top-5 % | top-10 % | median rank | median candidates | random top-1 % |");
        println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
        for pol in [1i8, -1, 0] {
            for (label, lo) in [("all", 1usize), (">= 2", 2), (">= 10", 10)] {
                let v: Vec<&Outcome> = results.iter().filter(|r| (pol == 0 || r.2 == pol) && r.1 >= lo).collect();
                if v.is_empty() {
                    continue;
                }
                let n = v.len() as f64;
                let top = |k: usize| 100.0 * v.iter().filter(|r| r.0.is_some_and(|x| x <= k)).count() as f64 / n;
                let mut ranks: Vec<usize> = v.iter().map(|r| r.0.unwrap_or(usize::MAX)).collect();
                ranks.sort_unstable();
                let mut nc: Vec<usize> = v.iter().map(|r| r.1).collect();
                nc.sort_unstable();
                let rnd = 100.0 * v.iter().map(|r| 1.0 / r.1 as f64).sum::<f64>() / n;
                println!(
                    "| {} | {label} | {} | {:.1} | {:.1} | {:.1} | {} | {} | {:.1} |",
                    match pol {
                        1 => "+",
                        -1 => "-",
                        _ => "both",
                    },
                    v.len(),
                    top(1),
                    top(5),
                    top(10),
                    ranks[ranks.len() / 2],
                    nc[nc.len() / 2],
                    rnd
                );
            }
        }
        // calibration of the top-1 probability, and acceptance by estimated FDR
        let mut v: Vec<(f32, bool)> = results.iter().map(|r| (r.3, r.0 == Some(1))).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("\n| P(top-1) | n | mean P | observed top-1 |\n|---|---:|---:|---:|");
        for (lo, hi) in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)] {
            let b: Vec<&(f32, bool)> = v.iter().filter(|x| x.0 >= lo && x.0 < hi).collect();
            if !b.is_empty() {
                let n = b.len() as f64;
                println!(
                    "| {lo:.2}-{:.2} | {} | {:.3} | {:.3} |",
                    hi.min(1.0),
                    b.len(),
                    b.iter().map(|x| x.0 as f64).sum::<f64>() / n,
                    b.iter().filter(|x| x.1).count() as f64 / n
                );
            }
        }
        let mut est = 0.0;
        let mut wrong = 0;
        let mut rows = Vec::new();
        for (k, x) in v.iter().enumerate() {
            est += 1.0 - x.0 as f64;
            wrong += usize::from(!x.1);
            rows.push((est / (k + 1) as f64, wrong as f64 / (k + 1) as f64));
        }
        for t in [0.05, 0.1, 0.2, 0.3] {
            if let Some(k) = rows.iter().rposition(|r| r.0 <= t) {
                println!("estimated FDR <= {t}: {} accepted ({:.1}%), observed FDR {:.3}", k + 1, 100.0 * (k + 1) as f64 / v.len() as f64, rows[k].1);
            }
        }
    }
    Ok(())
}
