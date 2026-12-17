//! Candidate ranking components for library spectra, for fitting the
//! ranker (`tools/structure_model.py fit`): for each query (split, row of
//! spectra.tsv, true structure key) all candidates within `ppm` of the true
//! structure's mass are ranked by `structure::rank_query` with raw weights,
//! and their fingerprint log-likelihood and explained share are written.
//!
//! Usage: cargo run --release --example structure_eval -- model.bin candidates.mscand spectra.tsv queries.tsv ppm out.tsv
//!
//! Output columns: split, query, candidate index, true (0/1), fingerprint,
//! explained.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use massrust_metab::formula_score::IonType;
use massrust_metab::structure::{rank_query, Candidates, FragmentTolerance, Instrument, Model, Ranker};
use rayon::prelude::*;

/// Instrument class as `instrument_class` in the training script.
fn instrument_class(s: &str) -> Instrument {
    let s = s.to_lowercase();
    if s.contains("orbitrap") || s.contains("ft") || s.contains("q exactive") || s.contains("hcd") {
        Instrument::Orbitrap
    } else if s.contains("tof") {
        Instrument::Tof
    } else if s.contains("it") || s.contains("trap") {
        Instrument::IonTrap
    } else {
        Instrument::Other
    }
}

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: structure_eval model.bin candidates.mscand spectra.tsv queries.tsv ppm out.tsv");
        std::process::exit(2);
    }
    let model = Model::open(Path::new(&a[1]))?;
    let cands = Candidates::open(Path::new(&a[2]))?;
    let ppm: f64 = a[5].parse().expect("ppm");
    // queries: split, row (0-based data line), key
    let queries: Vec<(String, usize, String)> = std::fs::read_to_string(&a[4])?
        .lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split('\t').collect();
            Some((w.first()?.to_string(), w.get(1)?.parse().ok()?, w.get(2)?.to_string()))
        })
        .collect();
    let wanted: HashSet<usize> = queries.iter().map(|q| q.1).collect();
    let mut lines: HashMap<usize, String> = HashMap::new();
    for (i, l) in BufReader::new(File::open(&a[3])?).lines().skip(1).enumerate() {
        let l = l?;
        if wanted.contains(&i) {
            lines.insert(i, l);
        }
    }
    let mut key_index: HashMap<&str, usize> = HashMap::new();
    for i in 0..cands.len() {
        if let Some(k) = cands.get(i).inchikey.get(..14) {
            key_index.entry(k).or_insert(i);
        }
    }
    let raw = Ranker::raw(&cands);
    let tol = FragmentTolerance::default();
    let rows: Vec<String> = queries
        .par_iter()
        .enumerate()
        .flat_map_iter(|(qi, (split, row, key))| {
            let mut out = Vec::new();
            let (Some(line), Some(&t)) = (lines.get(row), key_index.get(key.as_str())) else { return out };
            let w: Vec<&str> = line.split('\t').collect();
            let (Some(prec), Some(ion)) = (w[2].parse::<f64>().ok(), IonType::parse(w[3])) else { return out };
            let pol: i8 = w[1].parse().unwrap_or(0);
            let peaks: Vec<(f32, f32)> = w[9]
                .split(';')
                .filter_map(|p| {
                    let (m, i) = p.split_once(':')?;
                    Some((m.parse().ok()?, i.parse().ok()?))
                })
                .collect();
            let ranked = rank_query(&model, &cands, &[(prec, peaks)], &ion, instrument_class(w[4]), pol, cands.get(t).mass, ppm, &raw, tol);
            for r in ranked {
                out.push(format!("{split}\t{qi}\t{}\t{}\t{:.4}\t{:.4}", r.index, u8::from(r.index == t), r.fingerprint, r.explained));
            }
            out
        })
        .collect();
    let mut f = BufWriter::new(File::create(&a[6])?);
    writeln!(f, "split\tquery\tcandidate\ttrue\tfingerprint\texplained")?;
    for r in rows {
        writeln!(f, "{r}")?;
    }
    eprintln!("{} queries ranked", queries.len());
    Ok(())
}
