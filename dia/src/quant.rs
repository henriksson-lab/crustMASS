//! Multi-run quantification from per-run precursor tables (the `search`
//! output of runs searched with the same library).
//!
//! - Precursors: a precursor is reported in a run when its run q-value and
//!   its experiment-wide q-value (target-decoy on each precursor's best
//!   run-level q-value) are at most the FDR.
//! - Protein groups: greedy parsimony over the reported precursors'
//!   peptides; group q-values by picked target-decoy competition (the best
//!   run-level q-value of the group's target precursors against that of the
//!   decoy precursors of the same proteins).
//! - Protein quantities: MaxLFQ (Cox et al. 2014) on the group's razor
//!   precursors: median pairwise log ratios between runs, solved by least
//!   squares, scaled to the mean of the summed intensities. Precursors whose
//!   fragment correlation is at least `min_quality` in every run are used
//!   alone when they quantify the protein in as many runs as all would.

use std::collections::{BTreeSet, HashMap};
use std::io::{self, BufRead};

use crate::fdr::{qvalues, solve_spd};

#[derive(Debug, Clone)]
pub struct Row {
    pub precursor: u32,
    pub modified_sequence: String,
    pub charge: u8,
    pub decoy: bool,
    pub proteins: Vec<String>,
    pub score: f32,
    pub q: f32,
    pub quantity: f32,
    /// Quantity quality: the fragment trace correlation (feature
    /// `correlation`).
    pub quality: f32,
}

/// Read a `search` precursor table.
pub fn read_table(r: impl BufRead) -> io::Result<Vec<Row>> {
    let mut lines = r.lines();
    let header = lines.next().ok_or_else(|| io::Error::other("empty table"))??;
    let cols: Vec<&str> = header.split('\t').collect();
    let col = |n: &str| cols.iter().position(|c| *c == n).ok_or_else(|| io::Error::other(format!("no column {n}")));
    let (cp, cm, cc, cd, cpr, cs, cq, cqu) =
        (col("precursor")?, col("modified_sequence")?, col("charge")?, col("decoy")?, col("proteins")?, col("score")?, col("q")?, col("quantity")?);
    let cql = col("correlation")?;
    let bad = |e: String| io::Error::other(e);
    let mut out = Vec::new();
    for line in lines {
        let line = line?;
        let f: Vec<&str> = line.split('\t').collect();
        out.push(Row {
            precursor: f[cp].parse().map_err(|e| bad(format!("{e}")))?,
            modified_sequence: f[cm].to_string(),
            charge: f[cc].parse().map_err(|e| bad(format!("{e}")))?,
            decoy: f[cd] == "1",
            proteins: f[cpr].split(';').map(str::to_string).collect(),
            score: f[cs].parse().map_err(|e| bad(format!("{e}")))?,
            q: f[cq].parse().map_err(|e| bad(format!("{e}")))?,
            quantity: f[cqu].parse().map_err(|e| bad(format!("{e}")))?,
            quality: f[cql].parse().map_err(|e| bad(format!("{e}")))?,
        });
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct PrecursorQuant {
    pub precursor: u32,
    pub modified_sequence: String,
    pub charge: u8,
    pub proteins: Vec<String>,
    pub global_q: f32,
    /// Per run; None when not reported in that run.
    pub quantity: Vec<Option<f32>>,
    /// Lowest quantity quality over the runs where reported.
    pub quality: f32,
}

#[derive(Debug, Clone)]
pub struct ProteinQuant {
    pub proteins: Vec<String>,
    pub q: f32,
    /// Indices into the precursor list.
    pub precursors: Vec<usize>,
    pub quantity: Vec<Option<f32>>,
}

pub struct QuantParams {
    pub fdr: f32,
    /// Shared precursors needed for a MaxLFQ ratio between two runs.
    pub min_ratios: usize,
    /// Protein quantities use the precursors of at least this quality when
    /// they give the protein a ratio; otherwise all its precursors.
    pub min_quality: f32,
}

impl Default for QuantParams {
    fn default() -> Self {
        Self { fdr: 0.01, min_ratios: 1, min_quality: 0.0 }
    }
}

pub fn quantify(runs: &[Vec<Row>], p: &QuantParams) -> (Vec<PrecursorQuant>, Vec<ProteinQuant>) {
    let n = runs.len();
    // experiment-wide q-values from each precursor's best run-level
    // q-value (run scores come from separately trained models and are not
    // comparable across runs)
    let mut best: HashMap<u32, (f32, bool)> = HashMap::new();
    for r in runs.iter().flatten() {
        let e = best.entry(r.precursor).or_insert((f32::MAX, r.decoy));
        e.0 = e.0.min(r.q);
    }
    let keys: Vec<u32> = best.keys().copied().collect();
    let gq: HashMap<u32, f32> = keys.iter().copied().zip(qvalues(&keys.iter().map(|k| -best[k].0).collect::<Vec<_>>(), &keys.iter().map(|k| best[k].1).collect::<Vec<_>>())).collect();

    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut precs: Vec<PrecursorQuant> = Vec::new();
    for (ri, run) in runs.iter().enumerate() {
        for r in run.iter().filter(|r| !r.decoy && r.q <= p.fdr && gq[&r.precursor] <= p.fdr) {
            let k = *index.entry(r.precursor).or_insert_with(|| {
                precs.push(PrecursorQuant {
                    precursor: r.precursor,
                    modified_sequence: r.modified_sequence.clone(),
                    charge: r.charge,
                    proteins: r.proteins.clone(),
                    global_q: gq[&r.precursor],
                    quantity: vec![None; n],
                    quality: f32::MAX,
                });
                precs.len() - 1
            });
            if r.quantity > 0.0 {
                precs[k].quantity[ri] = Some(r.quantity);
                precs[k].quality = precs[k].quality.min(r.quality);
            }
        }
    }

    // parsimony over peptides (modified sequence without charge)
    let mut pep_precs: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, pq) in precs.iter().enumerate() {
        pep_precs.entry(pq.modified_sequence.as_str()).or_default().push(k);
    }
    let mut prot_peps: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    for (pep, ks) in &pep_precs {
        for pr in &precs[ks[0]].proteins {
            prot_peps.entry(pr.as_str()).or_default().insert(pep);
        }
    }
    let mut by_set: HashMap<BTreeSet<&str>, Vec<&str>> = HashMap::new();
    for (pr, peps) in prot_peps {
        by_set.entry(peps).or_default().push(pr);
    }
    let mut cands: Vec<(BTreeSet<&str>, Vec<&str>)> = by_set.into_iter().map(|(s, mut v)| {
        v.sort();
        (s, v)
    }).collect();
    cands.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
    let mut explained: BTreeSet<&str> = BTreeSet::new();
    let mut groups: Vec<(Vec<&str>, Vec<usize>)> = Vec::new();
    loop {
        let pick = cands
            .iter()
            .enumerate()
            .map(|(k, (s, v))| (k, s.difference(&explained).count(), v))
            .filter(|x| x.1 > 0)
            .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(a.2)));
        let Some((k, _, _)) = pick else { break };
        let (set, prots) = cands.swap_remove(k);
        let new: Vec<&str> = set.difference(&explained).copied().collect();
        explained.extend(new.iter().copied());
        let ks: Vec<usize> = new.iter().flat_map(|p| pep_precs[p].iter().copied()).collect();
        groups.push((prots, ks));
    }

    // picked protein q-values
    let mut t_best: HashMap<&str, f32> = HashMap::new();
    let mut d_best: HashMap<&str, f32> = HashMap::new();
    for r in runs.iter().flatten() {
        let m = if r.decoy { &mut d_best } else { &mut t_best };
        for pr in &r.proteins {
            let e = m.entry(pr.as_str()).or_insert(f32::MIN);
            // best run-level q-value, as scores are not comparable across runs
            *e = e.max(-r.q);
        }
    }
    let mut scores = Vec::new();
    let mut is_decoy = Vec::new();
    let mut owner = Vec::new();
    for (g, (prots, _)) in groups.iter().enumerate() {
        let t = prots.iter().filter_map(|p| t_best.get(p)).fold(f32::MIN, |a, b| a.max(*b));
        let d = prots.iter().filter_map(|p| d_best.get(p)).fold(f32::MIN, |a, b| a.max(*b));
        scores.push(t.max(d));
        is_decoy.push(d > t);
        owner.push(g);
    }
    // decoy groups that win stand for false groups; only target winners
    // are reported
    let q = qvalues(&scores, &is_decoy);
    let proteins = groups
        .into_iter()
        .zip(q)
        .zip(is_decoy)
        .filter(|(_, d)| !d)
        .map(|(((prots, ks), q), _)| {
            let good: Vec<Vec<Option<f32>>> = ks.iter().filter(|&&k| precs[k].quality >= p.min_quality).map(|&k| precs[k].quantity.clone()).collect();
            let all: Vec<Vec<Option<f32>>> = ks.iter().map(|&k| precs[k].quantity.clone()).collect();
            let qg = maxlfq(&good, n, p.min_ratios);
            let qa = maxlfq(&all, n, p.min_ratios);
            let quantity = if qg.iter().filter(|v| v.is_some()).count() >= qa.iter().filter(|v| v.is_some()).count() { qg } else { qa };
            ProteinQuant { proteins: prots.iter().map(|s| s.to_string()).collect(), q, precursors: ks, quantity }
        })
        .collect();
    (precs, proteins)
}

/// MaxLFQ protein quantities from precursor quantities (rows: precursors,
/// columns: runs). Runs without a ratio to any other run of the protein
/// get None, unless the protein is quantified in a single run only.
pub fn maxlfq(rows: &[Vec<Option<f32>>], n: usize, min_ratios: usize) -> Vec<Option<f32>> {
    let present: Vec<usize> = (0..n).filter(|&j| rows.iter().any(|r| r[j].is_some())).collect();
    let mut out = vec![None; n];
    if present.len() == 1 {
        let j = present[0];
        out[j] = Some(rows.iter().filter_map(|r| r[j]).sum());
        return out;
    }
    // pairwise median log2 ratios
    let mut ratio: HashMap<(usize, usize), f64> = HashMap::new();
    for (a, &j) in present.iter().enumerate() {
        for &k in &present[a + 1..] {
            let mut v: Vec<f64> = rows.iter().filter_map(|r| Some((r[j]? as f64).log2() - (r[k]? as f64).log2())).collect();
            if v.len() >= min_ratios.max(1) {
                v.sort_by(|a, b| a.total_cmp(b));
                let m = v.len();
                let med = if m % 2 == 1 { v[m / 2] } else { 0.5 * (v[m / 2 - 1] + v[m / 2]) };
                ratio.insert((j, k), med);
            }
        }
    }
    // connected components of the ratio graph
    let mut comp: HashMap<usize, usize> = HashMap::new();
    for &s in &present {
        if comp.contains_key(&s) {
            continue;
        }
        let mut stack = vec![s];
        comp.insert(s, s);
        while let Some(u) = stack.pop() {
            for (&(j, k), _) in ratio.iter() {
                let v = if j == u { k } else if k == u { j } else { continue };
                if let std::collections::hash_map::Entry::Vacant(e) = comp.entry(v) {
                    e.insert(s);
                    stack.push(v);
                }
            }
        }
    }
    let mut roots: Vec<usize> = comp.values().copied().collect();
    roots.sort();
    roots.dedup();
    for root in roots {
        let members: Vec<usize> = present.iter().copied().filter(|j| comp[j] == root).collect();
        if members.len() < 2 {
            continue;
        }
        let m = members.len();
        let pos: HashMap<usize, usize> = members.iter().enumerate().map(|(a, &j)| (j, a)).collect();
        // (L + J/m) x = b + mean_target
        let mut a = vec![1.0 / m as f64; m * m];
        let mut b = vec![0f64; m];
        for (&(j, k), &r) in &ratio {
            let (Some(&pj), Some(&pk)) = (pos.get(&j), pos.get(&k)) else { continue };
            a[pj * m + pj] += 1.0;
            a[pk * m + pk] += 1.0;
            a[pj * m + pk] -= 1.0;
            a[pk * m + pj] -= 1.0;
            b[pj] += r;
            b[pk] -= r;
        }
        let mean_target = members.iter().map(|&j| (rows.iter().filter_map(|r| r[j]).sum::<f32>() as f64).log2()).sum::<f64>() / m as f64;
        b.iter_mut().for_each(|v| *v += mean_target);
        if let Some(x) = solve_spd(&a, &b) {
            for (&j, xv) in members.iter().zip(x) {
                out[j] = Some(xv.exp2() as f32);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maxlfq_recovers_ratios() {
        // two precursors, three runs; run 1 has twice, run 2 half the
        // amount of run 0; precursor 1 is missing in run 2
        let rows = vec![vec![Some(100.0), Some(200.0), Some(50.0)], vec![Some(10.0), Some(20.0), None]];
        let q = maxlfq(&rows, 3, 1);
        let (a, b, c) = (q[0].unwrap(), q[1].unwrap(), q[2].unwrap());
        assert!((b / a - 2.0).abs() < 1e-4 && (c / a - 0.5).abs() < 1e-4, "{q:?}");
    }
}
