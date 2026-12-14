//! Formula annotation benchmarks (results in FORMULA.md).
//!
//! Usage:
//!   cargo run --release --example formula_bench -- timing
//!   cargo run --release --example formula_bench -- mtbls733 SA1.raw standards.tsv [calib.tsv]
//!   cargo run --release --example formula_bench -- prior library.msp standards.tsv [n_test] [n_tune]
//!   cargo run --release --example formula_bench -- massbank library.msp [n_test] [n_tune]
//!
//! - timing: candidate enumeration over random masses (single thread).
//! - mtbls733: features of one run (find_features with FeatureParams::new()),
//!   each standard matched to the feature nearest in RT within 5 ppm and
//!   15 s; rank of the true formula under several settings, with the raw
//!   m/z and with a -1.7 ppm correction.
//! - prior: train the formula prior weights (printed as Rust).
//! - massbank: [M+H]+ / [M-H]- QFT, ITFT and QTOF spectra, one per compound
//!   (first InChIKey block), shuffled with a fixed seed; the first `n_tune`
//!   compounds are a tuning set (MS2 parameter grid; set
//!   FORMULA_BENCH_NO_TUNING to skip it), the next `n_test` the reported
//!   set (below 1000 Da). Rank of the true formula from precursor m/z and
//!   MS2.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use massrust_metab::features::Feature;
use massrust_metab::formula::{candidates, ElementSet, Formula, Rules};
use massrust_metab::formula_score::{self, feature_query, score_query, FormulaParams, IonType, IsotopeSource, Query};
use massrust_metab::library::Library;
use massrust_metab::run::LcmsRun;
use massrust_metab::{find_features, FeatureParams};
use rayon::prelude::*;

/// splitmix64
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("timing") => timing(),
        Some("mtbls733") => mtbls733(Path::new(&args[2]), Path::new(&args[3]), args.get(4).map(Path::new)),
        Some("prior") => train_prior(
            Path::new(&args[2]),
            Path::new(&args[3]),
            args.get(4).map_or(2000, |s| s.parse().unwrap()),
            args.get(5).map_or(1000, |s| s.parse().unwrap()),
        ),
        Some("massbank") => massbank(
            Path::new(&args[2]),
            args.get(3).map_or(2000, |s| s.parse().unwrap()),
            args.get(4).map_or(1000, |s| s.parse().unwrap()),
        ),
        _ => {
            eprintln!("usage: formula_bench timing | mtbls733 run.raw standards.tsv [calib.tsv] | prior lib.msp standards.tsv [n_test] [n_tune] | massbank lib.msp [n_test] [n_tune]");
            Ok(())
        }
    }
}

fn timing() -> std::io::Result<()> {
    let rules = Rules::default();
    println!("| elements | mass range (Da) | ppm | queries | candidates/query (mean) | time/query (us) |");
    println!("|---|---|---|---|---|---|");
    for (name, el) in [("CHNOPS", ElementSet::chnops()), ("CHNOPSFClBrISi", ElementSet::all())] {
        for (lo, hi) in [(100.0, 300.0), (300.0, 500.0), (500.0, 800.0), (800.0, 1200.0)] {
            for ppm in [5.0, 10.0] {
                let mut rng = Rng(7);
                let n = if hi > 600.0 { 300 } else { 2000 };
                let masses: Vec<f64> = (0..n).map(|_| lo + (hi - lo) * rng.unit()).collect();
                let t = Instant::now();
                let mut total = 0;
                for &m in &masses {
                    total += candidates(m, ppm, &el, &rules).len();
                }
                let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
                println!("| {name} | {lo:.0}-{hi:.0} | {ppm} | {n} | {:.1} | {:.0} |", total as f64 / n as f64, us);
            }
        }
    }
    Ok(())
}

struct Standard {
    formula: Formula,
    ion: String,
    mz: f64,
    rt: f32,
}

fn read_standards(path: &Path) -> std::io::Result<Vec<Standard>> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let col = |n: &str| head.iter().position(|h| *h == n).unwrap();
    let (cf, ci, cm, cr) = (col("formula"), col("ion"), col("mz"), col("rt_s"));
    Ok(lines
        .filter_map(|l| {
            let w: Vec<&str> = l.split('\t').collect();
            Some(Standard {
                formula: Formula::parse(w[cf])?,
                ion: w[ci].to_string(),
                mz: w[cm].parse().ok()?,
                rt: w[cr].parse().ok()?,
            })
        })
        .collect())
}

const BINS: [(f64, f64, &str); 5] = [
    (0.0, 200.0, "<200"),
    (200.0, 300.0, "200-300"),
    (300.0, 400.0, "300-400"),
    (400.0, 500.0, "400-500"),
    (500.0, 1e9, ">=500"),
];

/// Ranks (None: true formula not among the candidates) and neutral masses.
fn table_rows(label: &str, ranks: &[(Option<usize>, f64, usize)]) {
    let row = |bin: &str, sel: Vec<&(Option<usize>, f64, usize)>| {
        let n = sel.len();
        if n == 0 {
            return;
        }
        let top = |k: usize| sel.iter().filter(|x| x.0.is_some_and(|r| r <= k)).count() as f64 / n as f64 * 100.0;
        let missing = sel.iter().filter(|x| x.0.is_none()).count();
        let mut nc: Vec<usize> = sel.iter().map(|x| x.2).collect();
        nc.sort_unstable();
        println!(
            "| {label} | {bin} | {n} | {:.1} | {:.1} | {:.1} | {} | {} |",
            top(1),
            top(3),
            top(10),
            missing,
            nc[nc.len() / 2]
        );
    };
    for (lo, hi, name) in BINS {
        row(name, ranks.iter().filter(|x| x.1 >= lo && x.1 < hi).collect());
    }
    row("all", ranks.iter().collect());
}

fn rank_of(hits: &[formula_score::FormulaHit], truth: &Formula) -> Option<usize> {
    let mut seen: Vec<Formula> = Vec::new();
    for h in hits {
        if !seen.contains(&h.formula) {
            seen.push(h.formula);
        }
        if h.formula == *truth {
            return Some(seen.len());
        }
    }
    None
}

fn shifted(f: &Feature, ppm: f64) -> Feature {
    let mut g = f.clone();
    let k = 1.0 + ppm * 1e-6;
    g.mono.mz *= k;
    for q in g.isotopes.iter_mut() {
        q.mz *= k;
    }
    g
}

fn mtbls733(raw: &Path, standards: &Path, calib: Option<&Path>) -> std::io::Result<()> {
    let t = Instant::now();
    let run = LcmsRun::open(raw)?.into_iter().next().unwrap();
    eprintln!("{} read in {:.1} s: {}", raw.display(), t.elapsed().as_secs_f64(), run.summary());
    let t = Instant::now();
    let (features, stats) = find_features(&run, &FeatureParams::new());
    eprintln!("{} features in {:.1} s", stats.features, t.elapsed().as_secs_f64());
    let stds = read_standards(standards)?;
    // match: nearest RT within 5 ppm and 15 s
    let mut matched: Vec<(usize, usize)> = Vec::new();
    for (si, s) in stds.iter().enumerate() {
        let best = features
            .iter()
            .enumerate()
            .filter(|(_, f)| (f.mz() - s.mz).abs() <= s.mz * 5e-6 && (f.rt() - s.rt).abs() <= 15.0)
            .min_by(|a, b| (a.1.rt() - s.rt).abs().total_cmp(&(b.1.rt() - s.rt).abs()));
        if let Some((fi, _)) = best {
            matched.push((si, fi));
        }
    }
    let n_adduct = matched.iter().filter(|(_, fi)| features[*fi].adduct.is_some()).count();
    let adduct_ok = matched
        .iter()
        .filter(|(si, fi)| features[*fi].adduct.as_ref().is_some_and(|a| a.adduct.name == stds[*si].ion))
        .count();
    let n_iso = matched.iter().filter(|(_, fi)| !features[*fi].isotopes.is_empty()).count();
    eprintln!(
        "{} of {} standards matched; {} with isotopes in the feature, {} with an adduct from grouping ({} the true ion)",
        matched.len(),
        stds.len(),
        n_iso,
        n_adduct,
        adduct_ok
    );
    let el = ElementSet::all();
    let pass_rules = matched
        .iter()
        .filter(|(si, _)| massrust_metab::formula::passes(&stds[*si].formula, &Rules::default()))
        .count();
    eprintln!("{} of the matched true formulas pass the rules (extended ratios)", pass_rules);

    if let Some(path) = calib {
        // per standard: theoretical and observed isotope ratios and spacings
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(
            w,
            "standard\tformula\tmz\theight\tsnr\tsource\tk\tt_ratio\tobs_ratio\tt_spacing\tobs_spacing\tfloor\tlimit"
        )?;
        for &(si, fi) in &matched {
            let s = &stds[si];
            let ion = IonType::parse(&s.ion).unwrap();
            let fion = ion.ion_formula(&s.formula);
            let pat = massrust_metab::formula::isotope_pattern(&fion, 5);
            let r = pat.ratios();
            let mz = pat.mz(1);
            let f = &features[fi];
            for (src, obs) in [
                ("raw", formula_score::isotopes_from_run(f, &run, 4)),
                ("feature", formula_score::isotopes_from_feature(f, 4, false)),
            ] {
                let Some(o) = obs else { continue };
                for (k, pk) in o.peaks.iter().enumerate() {
                    writeln!(
                        w,
                        "{si}\t{}\t{:.5}\t{:.4e}\t{:.1}\t{src}\t{}\t{:.6}\t{}\t{:.6}\t{}\t{:.3e}\t{:.3e}",
                        s.formula,
                        f.mz(),
                        f.mono.height,
                        f.mono.snr,
                        k + 1,
                        r[k + 1],
                        pk.ratio.map_or("NA".into(), |x| format!("{x:.6}")),
                        mz[k + 1] - mz[0],
                        pk.spacing.map_or("NA".into(), |x| format!("{x:.6}")),
                        o.floor,
                        o.limit
                    )?;
                }
            }
        }
    }

    println!("| setting | neutral mass (Da) | n | top-1 % | top-3 % | top-10 % | not in list | median candidates |");
    println!("|---|---|---|---|---|---|---|---|");
    let base = FormulaParams {
        elements: el.clone(),
        top_k: usize::MAX,
        ..Default::default()
    };
    // observed / theoretical isotope ratios fitted on run SB1 (medians over
    // the matched standards); applied here to other runs
    let qehf = FormulaParams {
        iso_bias: vec![0.91, 0.81, 0.80],
        ..base.clone()
    };
    let np = |p: &FormulaParams| FormulaParams { prior: None, ..p.clone() };
    let mass = FormulaParams {
        isotopes: false,
        ..base.clone()
    };
    let fh = FormulaParams {
        isotope_source: IsotopeSource::FeatureHeight,
        iso_mz: false,
        ..qehf.clone()
    };
    let nogroup = |p: &FormulaParams| FormulaParams { group: false, ..p.clone() };
    let readings_only = FormulaParams { group_weight: 0.0, ..qehf.clone() };
    // mode 0: the grouped adduct only; 1: the true ion; 2: adduct group readings and partners
    let settings: Vec<(&str, FormulaParams, u8)> = vec![
        ("mass", np(&mass), 0),
        ("mass + prior", mass.clone(), 0),
        ("mass + isotopes", np(&qehf), 0),
        ("mass + isotopes (bias 1)", np(&base), 0),
        ("mass + isotopes + prior", qehf.clone(), 0),
        ("mass + isotopes (bias 1) + prior", base.clone(), 0),
        ("mass + isotopes (feature heights) + prior", fh, 0),
        ("mass + isotopes + prior, group readings without partner term", readings_only, 2),
        ("mass + isotopes + prior + adduct group", qehf.clone(), 2),
        ("mass + prior + adduct group", mass.clone(), 2),
        ("mass + isotopes + prior, true ion", nogroup(&qehf), 1),
    ];
    for shift in [0.0, -1.7] {
        let shifted_all: Vec<Feature> = features.iter().map(|f| shifted(f, shift)).collect();
        for (label, p, mode) in &settings {
            if shift == 0.0 && *mode == 1 {
                continue;
            }
            let t = Instant::now();
            let group_q = if *mode == 2 { formula_score::group_queries(&shifted_all, &run, p) } else { Vec::new() };
            let ranks: Vec<(Option<usize>, f64, usize)> = matched
                .par_iter()
                .map(|&(si, fi)| {
                    let s = &stds[si];
                    let f = &shifted_all[fi];
                    let mut q: Query = if *mode == 2 { group_q[fi].clone() } else { feature_query(f, &run, p) };
                    if *mode == 1 {
                        q.ions = vec![IonType::parse(&s.ion).unwrap()];
                    }
                    let h = score_query(&q, p);
                    (rank_of(&h, &s.formula), s.formula.mass(), h.len())
                })
                .collect();
            eprintln!("{label} ({shift} ppm): {:.2} s", t.elapsed().as_secs_f64());
            table_rows(&format!("{label}, {shift:+.1} ppm"), &ranks);
        }
    }
    // whole-run speed with the default setting
    let t = Instant::now();
    let p = FormulaParams {
        elements: el,
        ..Default::default()
    };
    let hits = formula_score::annotate_formulas(&features, &run, &p);
    eprintln!(
        "annotate_formulas on all {} features (CHNOPSFClBrISi, 5 ppm, raw isotopes, {} threads): {} hits in {:.1} s",
        features.len(),
        rayon::current_num_threads(),
        hits.len(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Library, compound keys (shuffled), spectra per key.
type Split = (Library, Vec<String>, HashMap<String, Vec<usize>>);

/// Eligible MassBank spectra grouped by compound, compounds shuffled with a
/// fixed seed.
fn massbank_split(msp: &Path) -> std::io::Result<Split> {
    let t = Instant::now();
    let lib = Library::open(msp)?;
    eprintln!("{} entries in {:.1} s", lib.len(), t.elapsed().as_secs_f64());
    let mut by_compound: HashMap<String, Vec<usize>> = HashMap::new();
    let mut theoretical = 0usize;
    let mut eligible = 0usize;
    for (i, e) in lib.entries.iter().enumerate() {
        if e.adduct != "[M+H]+" && e.adduct != "[M-H]-" {
            continue;
        }
        let it = e.instrument_type.to_ascii_uppercase();
        if !(it.contains("QFT") || it.contains("ITFT") || it.contains("QTOF")) {
            continue;
        }
        if e.formula.contains(['+', '-', '[', '(', '.']) {
            continue;
        }
        let (Some(f), Some(pmz)) = (Formula::parse(&e.formula), e.precursor_mz) else {
            continue;
        };
        let ion = IonType::parse(&e.adduct).unwrap();
        let th = ion.ion_formula(&f).ion_mz(ion.charge);
        let ppm = (pmz - th) / th * 1e6;
        if ppm.abs() > 10.0 {
            continue;
        }
        if ppm.abs() < 0.5 {
            theoretical += 1;
        }
        eligible += 1;
        let key = e
            .inchikey
            .split('-')
            .next()
            .filter(|k| !k.is_empty())
            .map(String::from)
            .unwrap_or_else(|| format!("{}|{}", e.formula, e.name));
        by_compound.entry(key).or_default().push(i);
    }
    let mut keys: Vec<String> = by_compound.keys().cloned().collect();
    keys.sort();
    Rng(20261214).shuffle(&mut keys);
    eprintln!(
        "{eligible} eligible spectra (precursor within 10 ppm of the formula; {theoretical} within 0.5 ppm), {} compounds",
        keys.len()
    );
    Ok((lib, keys, by_compound))
}

/// Train the formula prior: softmax ranking of each training formula
/// against up to 300 random other candidates within 5 ppm of its mass.
/// Training compounds: all eligible MassBank compounds except the MS2 test
/// set (keys n_tune..n_tune + n_test), CC0 / CC BY only, and no formula of
/// the MTBLS733 standards.
fn train_prior(msp: &Path, standards: &Path, n_test: usize, n_tune: usize) -> std::io::Result<()> {
    use massrust_metab::formula_score::{prior_features, N_PRIOR};
    use massrust_metab::library::{classify_licence, LicenceClass};
    let (lib, keys, by_compound) = massbank_split(msp)?;
    let excluded: Vec<Formula> = read_standards(standards)?.iter().map(|s| s.formula).collect();
    let mut formulas: Vec<Formula> = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        if i >= n_tune && i < n_tune + n_test {
            continue;
        }
        let Some(&e) = by_compound[k].iter().find(|&&e| {
            matches!(
                classify_licence(&lib.entries[e].licence),
                LicenceClass::PublicDomain | LicenceClass::Attribution
            )
        }) else {
            continue;
        };
        let f = Formula::parse(&lib.entries[e].formula).unwrap();
        if !excluded.contains(&f) && !formulas.contains(&f) {
            formulas.push(f);
        }
    }
    let el = ElementSet::all();
    let rules = Rules::default();
    let t = Instant::now();
    // (features of the true formula, features of the others)
    let data: Vec<(Vec<f64>, Vec<Vec<f64>>)> = formulas
        .par_iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let mut c = candidates(f.mass(), 5.0, &el, &rules);
            if !c.contains(f) || c.len() < 2 {
                return None;
            }
            c.retain(|x| x != f);
            let mut rng = Rng(i as u64 + 1);
            rng.shuffle(&mut c);
            c.truncate(300);
            Some((prior_features(f).to_vec(), c.iter().map(|x| prior_features(x).to_vec()).collect()))
        })
        .collect();
    eprintln!(
        "{} training formulas ({} with the formula among >= 2 candidates) in {:.1} s",
        formulas.len(),
        data.len(),
        t.elapsed().as_secs_f64()
    );
    // full-batch Adam on the mean log-softmax, L2 1e-3
    let mut w = vec![0.0f64; N_PRIOR];
    let (mut m, mut v) = (vec![0.0; N_PRIOR], vec![0.0; N_PRIOR]);
    let (lr, b1, b2, l2) = (0.05, 0.9, 0.999, 1e-3);
    for it in 1..=1500 {
        let (ll, grad) = data
            .par_iter()
            .map(|(xt, xs)| {
                let st: f64 = xt.iter().zip(&w).map(|(a, b)| a * b).sum();
                let ss: Vec<f64> = xs.iter().map(|x| x.iter().zip(&w).map(|(a, b)| a * b).sum()).collect();
                let mx = ss.iter().copied().fold(st, f64::max);
                let z: f64 = (st - mx).exp() + ss.iter().map(|s| (s - mx).exp()).sum::<f64>();
                let mut g = vec![0.0; N_PRIOR];
                let pt = (st - mx).exp() / z;
                for j in 0..N_PRIOR {
                    g[j] = xt[j] * (1.0 - pt);
                }
                for (x, s) in xs.iter().zip(&ss) {
                    let p = (s - mx).exp() / z;
                    for j in 0..N_PRIOR {
                        g[j] -= p * x[j];
                    }
                }
                (st - mx - z.ln(), g)
            })
            .reduce(
                || (0.0, vec![0.0; N_PRIOR]),
                |a, b| (a.0 + b.0, a.1.iter().zip(&b.1).map(|(x, y)| x + y).collect()),
            );
        let n = data.len() as f64;
        for j in 0..N_PRIOR {
            let g = grad[j] / n - l2 * w[j];
            m[j] = b1 * m[j] + (1.0 - b1) * g;
            v[j] = b2 * v[j] + (1.0 - b2) * g * g;
            let mh = m[j] / (1.0 - b1.powi(it));
            let vh = v[j] / (1.0 - b2.powi(it));
            w[j] += lr * mh / (vh.sqrt() + 1e-8);
        }
        if it % 250 == 0 {
            let top1 = data
                .iter()
                .filter(|(xt, xs)| {
                    let st: f64 = xt.iter().zip(&w).map(|(a, b)| a * b).sum();
                    xs.iter().all(|x| x.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() < st)
                })
                .count();
            eprintln!(
                "iteration {it}: mean log-likelihood {:.4}, top-1 among sampled {:.1}%",
                ll / n,
                top1 as f64 / n * 100.0
            );
        }
    }
    println!("pub const PRIOR_WEIGHTS: [f64; N_PRIOR] = [");
    for (j, x) in w.iter().enumerate() {
        println!("    {x:.4}, // {j}");
    }
    println!("];");
    Ok(())
}

fn massbank(msp: &Path, n_test: usize, n_tune: usize) -> std::io::Result<()> {
    let (lib, keys, by_compound) = massbank_split(msp)?;
    let mut rng = Rng(20261215);
    let pick = |k: &String, rng: &mut Rng| {
        let v = &by_compound[k];
        v[(rng.next() % v.len() as u64) as usize]
    };
    let tune: Vec<usize> = keys.iter().take(n_tune).map(|k| pick(k, &mut rng)).collect();
    let test: Vec<usize> = keys.iter().skip(n_tune).take(n_test).map(|k| pick(k, &mut rng)).collect();
    // below 1000 Da (enumeration over all elements grows steeply above)
    let light = |v: Vec<usize>| -> Vec<usize> {
        v.into_iter()
            .filter(|&i| Formula::parse(&lib.entries[i].formula).unwrap().mass() < 1000.0)
            .collect()
    };
    let (n0, m0) = (tune.len(), test.len());
    let (tune, test) = (light(tune), light(test));
    eprintln!("below 1000 Da: {} of {n0} tuning and {} of {m0} test spectra", tune.len(), test.len());
    let near: usize = test
        .iter()
        .filter(|&&i| {
            let e = &lib.entries[i];
            let f = Formula::parse(&e.formula).unwrap();
            let ion = IonType::parse(&e.adduct).unwrap();
            let th = ion.ion_formula(&f).ion_mz(ion.charge);
            ((e.precursor_mz.unwrap() - th) / th * 1e6).abs() < 0.5
        })
        .count();
    let pos = test.iter().filter(|&&i| lib.entries[i].adduct == "[M+H]+").count();
    eprintln!(
        "test set: {} spectra ({} [M+H]+), {} with precursor m/z within 0.5 ppm of theory",
        test.len(),
        pos,
        near
    );

    let base = FormulaParams {
        ppm: 5.0,
        mass_sd_ppm: 2.0,
        elements: ElementSet::all(),
        isotopes: false,
        top_k: usize::MAX,
        max_candidates: 50_000,
        ..Default::default()
    };
    // sim_ppm > 0: the precursor m/z is replaced by the theoretical m/z with a
    // Gaussian error of this sd (library precursors are mostly computed)
    let run_set = |set: &[usize], p: &FormulaParams, sim_ppm: f64| -> Vec<(Option<usize>, f64, usize)> {
        set.par_iter()
            .map(|&i| {
                let e = &lib.entries[i];
                let f = Formula::parse(&e.formula).unwrap();
                let ion = IonType::parse(&e.adduct).unwrap();
                let mz = if sim_ppm > 0.0 {
                    let mut r = Rng(i as u64 * 7919 + 1);
                    let (u1, u2) = (r.unit().max(1e-12), r.unit());
                    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                    ion.ion_formula(&f).ion_mz(ion.charge) * (1.0 + z * sim_ppm * 1e-6)
                } else {
                    e.precursor_mz.unwrap()
                };
                let q = Query {
                    mz,
                    charge: ion.charge,
                    ions: vec![ion],
                    isotopes: None,
                    ms2: e.peaks().collect(),
                    partners: Vec::new(),
                };
                let h = score_query(&q, p);
                (rank_of(&h, &f), f.mass(), h.len())
            })
            .collect()
    };
    let top1 = |r: &[(Option<usize>, f64, usize)]| r.iter().filter(|x| x.0 == Some(1)).count() as f64 / r.len() as f64 * 100.0;
    let flat = FormulaParams {
        mass_sd_ppm: 1e6,
        ..base.clone()
    };
    if n_tune > 0 && std::env::var_os("FORMULA_BENCH_NO_TUNING").is_none() {
        eprintln!("tuning set ({} spectra), no mass score, MS2 + prior: top-1 %", tune.len());
        for sd in [3.0, 6.0] {
            for noise in [0.02, 0.1, 0.3] {
                for w in [0.5, 1.0, 2.0, 4.0] {
                    let p = FormulaParams {
                        ms2_sd_ppm: sd,
                        ms2_noise: noise,
                        ms2_weight: w,
                        ..flat.clone()
                    };
                    let t = Instant::now();
                    let r = top1(&run_set(&tune, &p, 0.0));
                    eprintln!(
                        "  ms2_sd_ppm {sd} ms2_noise {noise} ms2_weight {w}: {r:.1} ({:.1} s)",
                        t.elapsed().as_secs_f64()
                    );
                }
            }
        }
    }
    println!("| setting | neutral mass (Da) | n | top-1 % | top-3 % | top-10 % | not in list | median candidates |");
    println!("|---|---|---|---|---|---|---|---|");
    let np = |p: &FormulaParams| FormulaParams { prior: None, ..p.clone() };
    let settings: Vec<(&str, FormulaParams, f64)> = vec![
        ("prior only (no mass score)", FormulaParams { ms2: false, ..flat.clone() }, 0.0),
        ("MS2 only (no mass score, no prior)", np(&flat), 0.0),
        ("MS2 + prior (no mass score)", flat.clone(), 0.0),
        ("simulated 2 ppm: mass", FormulaParams { ms2: false, ..np(&base) }, 2.0),
        ("simulated 2 ppm: mass + prior", FormulaParams { ms2: false, ..base.clone() }, 2.0),
        ("simulated 2 ppm: mass + MS2", np(&base), 2.0),
        ("simulated 2 ppm: mass + MS2 + prior", base.clone(), 2.0),
        ("library m/z: mass + MS2 + prior", base.clone(), 0.0),
    ];
    for (label, p, sim) in &settings {
        let t = Instant::now();
        let r = run_set(&test, p, *sim);
        eprintln!("{label}: {:.1} s ({} threads)", t.elapsed().as_secs_f64(), rayon::current_num_threads());
        table_rows(label, &r);
    }
    Ok(())
}
