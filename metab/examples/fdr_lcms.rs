//! Annotation q-values on LC-MS/MS runs of known standard mixtures, through
//! the code path of `massmetab search` (`LcmsRun::open`, `find_features`,
//! `search_features` and `assign_q_values` as in `annotate_with`). Written
//! for the EPA ENTACT mixtures (MassIVE MSV000091754): a run's file name
//! holds `mixNNN`, and `<lists>/MixNNN_CmpdList.csv` lists the compounds of
//! that mix (columns include `InChIKey`, `Formula` and the neutral
//! monoisotopic mass `mz`).
//!
//! A rank-1 hit is correct when its first InChIKey block is in the run's
//! mix, and correct by formula when its formula is. Hits to other compounds
//! include real background (solvents, plasticisers, surfactants): a
//! compound that is the rank-1 hit (similarity >= 0.5) outside its mix in
//! at least 3 runs of one polarity is counted as recurring background, and
//! the FDP is given with those hits counted as false (upper bound) and left
//! out (lower bound). "mix mass": features whose m/z is the [M+H]+ / [M-H]-
//! of a compound of the mix (5 ppm). q-values per run (as `massmetab
//! search`) and pooled over all runs. Library records whose accession
//! starts with `exclude` (those made from these runs: `MSBNK-LCSB-`) are
//! dropped first.
//!
//! Usage: cargo run --release --example fdr_lcms -- library.msp lists_dir exclude min_similarity run.mzML...

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use massrust_metab::annotate::{assign_q_values, search_features, AnnotateParams, FeatureHits};
use massrust_metab::speclib::SpecLib;
use massrust_metab::decoy::{DecoyMethod, FdrMethod, PROTON};
use massrust_metab::library::Library;
use massrust_metab::run::LcmsRun;
use massrust_metab::{find_features, FeatureParams};

/// Split one CSV line (double quotes, `""` escapes).
fn csv_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if quoted && it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

struct Mix {
    keys: HashSet<String>,
    formulas: HashSet<String>,
    masses: Vec<f64>,
}

fn norm(f: &str) -> String {
    f.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

fn key14(k: &str) -> String {
    if k.trim().len() >= 14 {
        k.trim()[..14].to_ascii_uppercase()
    } else {
        String::new()
    }
}

fn read_mix(path: &Path) -> std::io::Result<Mix> {
    let text = String::from_utf8_lossy(&std::fs::read(path)?).into_owned();
    let mut lines = text.lines();
    let head = csv_fields(lines.next().unwrap_or("").trim_start_matches('\u{feff}'));
    let col = |name: &str| head.iter().position(|h| h.trim().eq_ignore_ascii_case(name));
    let (ki, fi, mi) = (col("InChIKey"), col("Formula"), col("mz"));
    let mut m = Mix {
        keys: HashSet::new(),
        formulas: HashSet::new(),
        masses: Vec::new(),
    };
    for l in lines {
        let f = csv_fields(l);
        if let Some(k) = ki.and_then(|i| f.get(i)).map(|s| key14(s)).filter(|s| !s.is_empty()) {
            m.keys.insert(k);
        }
        if let Some(x) = fi.and_then(|i| f.get(i)).map(|s| norm(s)).filter(|s| !s.is_empty()) {
            m.formulas.insert(x);
        }
        if let Some(x) = mi.and_then(|i| f.get(i)).and_then(|s| s.trim().parse::<f64>().ok()) {
            m.masses.push(x);
        }
    }
    m.masses.sort_by(f64::total_cmp);
    Ok(m)
}

/// A run's search results per decoy method.
struct RunResult {
    mix: String,
    polarity: i8,
    /// Per feature (index into the run's features): m/z is a mix mass.
    mix_mass: Vec<bool>,
    hits: Vec<Vec<FeatureHits>>,
}

/// Counts of accepted rank-1 hits.
#[derive(Default)]
struct Tally {
    acc: usize,
    correct: usize,
    formula: usize,
    background: usize,
}

impl Tally {
    fn frac(a: usize, n: usize) -> String {
        if n == 0 {
            "-".into()
        } else {
            format!("{:.3}", a as f64 / n as f64)
        }
    }

    fn upper(&self) -> String {
        Self::frac(self.acc - self.correct, self.acc)
    }

    fn lower(&self) -> String {
        Self::frac(self.acc - self.correct - self.background, self.acc - self.background)
    }

    fn formula_fdp(&self) -> String {
        Self::frac(self.acc - self.formula, self.acc)
    }
}

const ALPHAS: [f64; 4] = [0.01, 0.05, 0.1, 0.2];
const FDRS: [FdrMethod; 2] = [FdrMethod::Concatenated, FdrMethod::SeparateNoPi0];
const METHODS: [DecoyMethod; 3] = [DecoyMethod::Naive, DecoyMethod::Spectrum, DecoyMethod::Mirror];

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let lists = Path::new(&args[2]);
    let exclude = args[3].as_str();
    let min_sim: f32 = args[4].parse().unwrap();
    let t = Instant::now();
    let mut lib = Library::open(Path::new(&args[1]))?;
    let n0 = lib.len();
    if exclude != "-" {
        lib.entries.retain(|e| !e.id.starts_with(exclude));
    }
    println!(
        "{} library entries ({} dropped with prefix {exclude}) in {:.1} s",
        lib.len(),
        n0 - lib.len(),
        t.elapsed().as_secs_f64()
    );
    let lib_keys: HashMap<i8, HashSet<String>> = [1i8, -1]
        .into_iter()
        .map(|pol| (pol, lib.entries.iter().filter(|e| e.polarity == pol).map(|e| key14(&e.inchikey)).collect()))
        .collect();
    let mut mixes: HashMap<String, Mix> = HashMap::new();
    let mut runs: Vec<RunResult> = Vec::new();
    let fp = FeatureParams::new();
    let ap_of = |mi: usize| AnnotateParams {
        decoys: Some(METHODS[mi]),
        min_similarity: min_sim,
        top: 1,
        ..Default::default()
    };
    // identity search on precursor-sorted libraries, one per decoy method
    let t = Instant::now();
    let libs: Vec<SpecLib> = (0..METHODS.len()).map(|mi| SpecLib::build(&lib, &ap_of(mi), "", |_| true)).collect();
    println!("{} decoy libraries prepared in {:.1} s", libs.len(), t.elapsed().as_secs_f64());
    let parts: HashMap<(i8, usize), massrust_metab::speclib::Part> = [1i8, -1]
        .into_iter()
        .flat_map(|pol| (0..METHODS.len()).map(move |mi| (pol, mi)))
        .filter_map(|(pol, mi)| libs[mi].part(pol, None).map(|p| ((pol, mi), p)))
        .collect();
    let (mut n_mix, mut n_in_lib, mut n_ms2) = (0usize, 0usize, 0usize);
    for path in &args[5..] {
        let name = Path::new(path).file_name().unwrap().to_string_lossy().into_owned();
        let Some(n) = name
            .to_ascii_lowercase()
            .split("mix")
            .nth(1)
            .map(|r| r.chars().take_while(|c| c.is_ascii_digit()).collect::<String>())
        else {
            continue;
        };
        if !mixes.contains_key(&n) {
            mixes.insert(n.clone(), read_mix(&lists.join(format!("Mix{n}_CmpdList.csv")))?);
        }
        let mix = &mixes[&n];
        for run in LcmsRun::open(Path::new(path))? {
            let pol = run.polarity;
            let (f, s) = find_features(&run, &fp);
            let in_lib = mix.keys.iter().filter(|k| lib_keys[&pol].contains(*k)).count();
            n_mix += mix.keys.len();
            n_in_lib += in_lib;
            n_ms2 += s.with_ms2;
            println!(
                "{name}: polarity {pol}, {} features, {} with MS2; mix {n}: {} compounds, {in_lib} in the library at this polarity",
                s.features,
                s.with_ms2,
                mix.keys.len()
            );
            let ion = |m: f64| m + pol as f64 * PROTON;
            let mix_mass = f
                .iter()
                .map(|x| {
                    let mz = x.mz();
                    let k = mix.masses.partition_point(|&a| ion(a) < mz - mz * 5e-6);
                    k < mix.masses.len() && ion(mix.masses[k]) <= mz + mz * 5e-6
                })
                .collect();
            let hits = (0..METHODS.len())
                .map(|mi| {
                    let ap = ap_of(mi);
                    match parts.get(&(pol, mi)) {
                        Some(idx) => search_features(&f, &run, &lib, idx, &ap),
                        None => Vec::new(),
                    }
                })
                .collect();
            runs.push(RunResult {
                mix: n.clone(),
                polarity: pol,
                mix_mass,
                hits,
            });
        }
    }
    println!(
        "\n{} runs, {n_ms2} features with MS2; mix compounds summed over runs: {n_mix}, of which in the library at the run's polarity: {n_in_lib}",
        runs.len()
    );

    // recurring background: (polarity, compound) -> runs with that rank-1 hit outside the mix
    let mut seen: HashMap<(i8, String), HashSet<usize>> = HashMap::new();
    for (ri, r) in runs.iter().enumerate() {
        let mix = &mixes[&r.mix];
        for h in &r.hits[0] {
            if let Some(m) = h.matches.first().filter(|m| m.similarity >= 0.5) {
                let k = key14(&lib.entries[m.entry].inchikey);
                if !mix.keys.contains(&k) {
                    seen.entry((r.polarity, k)).or_default().insert(ri);
                }
            }
        }
    }
    let recurring: HashSet<(i8, String)> = seen.into_iter().filter(|(_, v)| v.len() >= 3).map(|(k, _)| k).collect();
    let mut rec_names: Vec<String> = recurring
        .iter()
        .filter_map(|(p, k)| lib.entries.iter().find(|e| key14(&e.inchikey) == *k).map(|e| format!("{} ({p:+})", e.name)))
        .collect();
    rec_names.sort();
    println!("\nrecurring background compounds ({}): {}", rec_names.len(), rec_names.join("; "));

    let tally = |hit: Option<(usize, &massrust_metab::annotate::Match)>, t: &mut Tally, found: &mut HashSet<(String, String)>| {
        let Some((ri, m)) = hit else { return };
        let r: &RunResult = &runs[ri];
        let mix = &mixes[&r.mix];
        let e = &lib.entries[m.entry];
        let k = key14(&e.inchikey);
        t.acc += 1;
        if mix.keys.contains(&k) {
            t.correct += 1;
            t.formula += 1;
            found.insert((r.mix.clone(), k));
        } else {
            if mix.formulas.contains(&norm(&e.formula)) {
                t.formula += 1;
            }
            if recurring.contains(&(r.polarity, k)) {
                t.background += 1;
            }
        }
    };

    for pooled in [false, true] {
        for &fdr in &FDRS {
            println!(
                "\n{} FDR, q-values {}; rank-1 hits with similarity >= {min_sim}\n",
                fdr.label(),
                if pooled { "pooled over all runs" } else { "per run" }
            );
            println!("| decoys | features | q <= | accepted | correct | FDP upper | FDP lower | FDP formula, upper | mix compounds found |");
            println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
            for (mi, method) in METHODS.iter().enumerate() {
                // (run, hits with q-values)
                let mut all: Vec<(usize, FeatureHits)> = Vec::new();
                if pooled {
                    let mut v: Vec<FeatureHits> = Vec::new();
                    let mut owner = Vec::new();
                    for (ri, r) in runs.iter().enumerate() {
                        v.extend(r.hits[mi].iter().cloned());
                        owner.extend(std::iter::repeat_n(ri, r.hits[mi].len()));
                    }
                    assign_q_values(&mut v, fdr);
                    all.extend(owner.into_iter().zip(v));
                } else {
                    for (ri, r) in runs.iter().enumerate() {
                        let mut v = r.hits[mi].clone();
                        assign_q_values(&mut v, fdr);
                        all.extend(v.into_iter().map(|h| (ri, h)));
                    }
                }
                for (sname, sub) in [("all", false), ("mix mass", true)] {
                    for a in ALPHAS {
                        let mut t = Tally::default();
                        let mut found = HashSet::new();
                        for (ri, h) in &all {
                            let hit = h.matches.first().filter(|m| m.q_value <= a && (!sub || runs[*ri].mix_mass[h.feature]));
                            tally(hit.map(|m| (*ri, m)), &mut t, &mut found);
                        }
                        println!(
                            "| {} | {sname} | {a:.2} | {} | {} | {} | {} | {} | {} |",
                            method.label(),
                            t.acc,
                            t.correct,
                            t.upper(),
                            t.lower(),
                            t.formula_fdp(),
                            found.len()
                        );
                    }
                }
            }
        }
    }
    // structural ambiguity of accepted hits: naive decoys, concatenated, pooled
    {
        let mut v: Vec<FeatureHits> = Vec::new();
        let mut owner = Vec::new();
        for (ri, r) in runs.iter().enumerate() {
            v.extend(r.hits[0].iter().cloned());
            owner.extend(std::iter::repeat_n(ri, r.hits[0].len()));
        }
        assign_q_values(&mut v, FdrMethod::Concatenated);
        println!("\nStructural ambiguity of accepted rank-1 hits (naive decoys, concatenated, pooled): margin = similarity - best similarity of another structure\n");
        println!("| features | q <= | stratum | accepted | correct | FDP upper | FDP lower | FDP formula, upper |");
        println!("|---|---:|---|---:|---:|---:|---:|---:|");
        type Stratum = (&'static str, fn(&massrust_metab::annotate::Match) -> bool);
        let strata: [Stratum; 4] = [
            ("one structure", |m| m.next_structure_similarity.is_nan()),
            ("margin >= 0.2", |m| m.similarity - m.next_structure_similarity >= 0.2),
            ("margin 0.05-0.2", |m| {
                let d = m.similarity - m.next_structure_similarity;
                (0.05..0.2).contains(&d)
            }),
            ("margin < 0.05", |m| m.similarity - m.next_structure_similarity < 0.05),
        ];
        for (sname, sub) in [("all", false), ("mix mass", true)] {
            for a in [0.01, 0.05] {
                for (label, pred) in strata {
                    let mut t = Tally::default();
                    let mut found = HashSet::new();
                    for (ri, h) in owner.iter().zip(&v) {
                        let hit = h.matches.first().filter(|m| m.q_value <= a && (!sub || runs[*ri].mix_mass[h.feature]) && pred(m));
                        tally(hit.map(|m| (*ri, m)), &mut t, &mut found);
                    }
                    println!("| {sname} | {a:.2} | {label} | {} | {} | {} | {} | {} |", t.acc, t.correct, t.upper(), t.lower(), t.formula_fdp());
                }
            }
        }
    }
    println!("\nFixed similarity thresholds, rank-1 hits\n");
    println!("| features | threshold | accepted | correct | FDP upper | FDP lower | FDP formula, upper | mix compounds found |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (sname, sub) in [("all", false), ("mix mass", true)] {
        for th in [0.5f32, 0.6, 0.7, 0.8, 0.9] {
            let mut t = Tally::default();
            let mut found = HashSet::new();
            for (ri, r) in runs.iter().enumerate() {
                for h in &r.hits[0] {
                    let hit = h.matches.first().filter(|m| m.similarity >= th && (!sub || r.mix_mass[h.feature]));
                    tally(hit.map(|m| (ri, m)), &mut t, &mut found);
                }
            }
            println!(
                "| {sname} | {th:.1} | {} | {} | {} | {} | {} | {} |",
                t.acc,
                t.correct,
                t.upper(),
                t.lower(),
                t.formula_fdp(),
                found.len()
            );
        }
    }
    Ok(())
}
