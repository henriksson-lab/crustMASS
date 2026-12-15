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

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let model = Model::open(Path::new(&a[1]))?;
    let cands = Candidates::open(Path::new(&a[2]))?;
    let lists = Path::new(&a[3]);
    let ppm: f64 = a[4].parse().unwrap();
    eprintln!("{} candidates, {} fingerprint bits", cands.len(), model.n_bits);
    let cand_keys: HashSet<String> = (0..cands.len()).map(|i| cands.get(i).inchikey.get(..14).unwrap_or("").to_string()).collect();
    // (rank or None if the true compound is not a candidate, candidates, polarity)
    let mut results: Vec<(Option<usize>, usize, i8)> = Vec::new();
    let mut n_true_absent = 0;
    for path in &a[5..] {
        let name = Path::new(path).file_name().unwrap().to_string_lossy().to_ascii_lowercase();
        let Some(n) = name.split("mix").nth(1).map(|r| r.chars().take_while(|c| c.is_ascii_digit()).collect::<String>()) else { continue };
        let mix = read_mix(&lists.join(format!("Mix{n}_CmpdList.csv")))?;
        for run in LcmsRun::open(Path::new(path))? {
            let pol = run.polarity;
            let (f, _) = find_features(&run, &FeatureParams::new());
            let res: Vec<Option<(Option<usize>, usize, bool)>> = f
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
                    let ranked = cands.rank(neutral, ppm, &z);
                    let present = truth.iter().any(|t| cand_keys.contains(*t));
                    let rank = ranked.iter().position(|(i, _)| cands.get(*i).inchikey.get(..14).is_some_and(|k| truth.iter().any(|t| *t == k)));
                    Some((rank.map(|r| r + 1), ranked.len(), present))
                })
                .collect();
            for (rank, nc, present) in res.into_iter().flatten() {
                if !present {
                    n_true_absent += 1;
                    continue;
                }
                results.push((rank, nc, pol));
            }
            eprintln!("{name} polarity {pol}: {} features at mix masses with MS2 so far", results.len());
        }
    }
    println!("features at mix masses with MS2 and the true compound among the candidates: {} ({} without it)", results.len(), n_true_absent);
    println!("\n| polarity | candidates | n | top-1 % | top-5 % | top-10 % | median rank | median candidates | random top-1 % |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    for pol in [1i8, -1, 0] {
        for (label, lo) in [("all", 1usize), (">= 2", 2), (">= 10", 10)] {
            let v: Vec<&(Option<usize>, usize, i8)> = results.iter().filter(|r| (pol == 0 || r.2 == pol) && r.1 >= lo).collect();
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
    Ok(())
}
