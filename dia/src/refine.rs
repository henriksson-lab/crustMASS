//! Library refinement from the empirical data of first-pass searches
//! (`pipeline::empirical`): the library keeps the target-decoy pairs whose
//! winner passed in some run, with observed retention times and fragment
//! intensities. Searching every run with it is a second search with
//! empirical spectra and, across runs, match-between-runs.
//!
//! Pairs are kept whether the target or the decoy won, so that selection
//! does not favour targets. A decoy mirrors its target: the target's
//! retention time, and the target's observed intensity on each fragment of
//! the same series, number and charge.

use std::collections::{HashMap, HashSet};

use crate::calibrate::median;
use crate::pipeline::EmpiricalRun;
use crate::speclib::{Cached, FragmentKind, SpecLib};

#[derive(Debug, Clone)]
pub struct RefineParams {
    /// Fragments that must be observed to replace the predicted spectrum.
    pub min_observed: usize,
    /// Experiment-wide FDR of the kept pairs.
    pub fdr: f32,
}

impl Default for RefineParams {
    fn default() -> Self {
        Self { min_observed: 4, fdr: 0.01 }
    }
}

/// The refined library, and the number of targets with observed spectra.
pub fn refine(c: &Cached, runs: &[EmpiricalRun], p: &RefineParams) -> (Cached, usize) {
    let lib = &c.library;
    let sl = &c.speclib;
    let pair = |i: u32| lib.precursors[i as usize].target.unwrap_or(i);
    // experiment-wide selection: each pair's best run-level q-value (run
    // scores come from separately trained models and are not comparable)
    // decides; pairs are kept up to the cutoff at which decoy winners make
    // up `p.fdr` of the target winners, so the library is not the union of
    // every run's false positives
    let mut best: HashMap<u32, (f32, bool)> = HashMap::new();
    for e in runs.iter().flat_map(|r| &r.entries) {
        let b = best.entry(pair(e.precursor)).or_insert((f32::MAX, e.decoy));
        if e.q < b.0 {
            *b = (e.q, e.decoy);
        }
    }
    let mut order: Vec<(u32, f32, bool)> = best.iter().map(|(&k, &(q, d))| (k, q, d)).collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let (mut t, mut d, mut cut) = (0usize, 0usize, 0usize);
    for (k, &(_, q, dec)) in order.iter().enumerate() {
        if dec { d += 1 } else { t += 1 }
        // cut only between distinct q-values
        if (d as f32) <= p.fdr * (t.max(1) as f32) && order.get(k + 1).is_none_or(|n| n.1 > q) {
            cut = k + 1;
        }
    }
    let keep: HashSet<u32> = order[..cut].iter().map(|x| x.0).collect();
    log::info!("refine: {} of {} pairs kept at experiment-wide FDR {}", keep.len(), order.len(), p.fdr);

    // targets' observations: summed max-normalised intensities, run count,
    // normalised retention times
    let mut obs: HashMap<u32, (Vec<f32>, usize, Vec<f32>)> = HashMap::new();
    for r in runs {
        let span = (r.rt_max - r.rt_min).max(1e-3);
        for e in r.entries.iter().filter(|e| !e.decoy) {
            let mx = e.intensity.iter().fold(0f32, |a, b| a.max(*b));
            if mx <= 0.0 {
                continue;
            }
            let o = obs.entry(e.precursor).or_insert_with(|| (vec![0.0; e.intensity.len()], 0, Vec::new()));
            for (s, v) in o.0.iter_mut().zip(&e.intensity) {
                *s += v / mx;
            }
            o.1 += 1;
            o.2.push((e.rt - r.rt_min) / span);
        }
    }
    let r0 = &runs[0];
    let span0 = (r0.rt_max - r0.rt_min).max(1e-3);
    let rt_of = |t: u32| -> f32 {
        match obs.get(&t) {
            Some(o) => median(&mut o.2.clone()),
            None => (r0.calibration.expected_rt(lib, sl, t as usize) - r0.rt_min) / span0,
        }
    };
    // refined intensity by fragment kind, for targets observed well enough
    let refined: HashMap<u32, HashMap<FragmentKind, f32>> = obs
        .iter()
        .filter_map(|(&t, (sum, n, _))| {
            let frags = sl.fragments(t as usize);
            let m: HashMap<FragmentKind, f32> = frags.zip(sum).filter(|(_, s)| **s > 0.0).map(|(k, s)| (sl.frag_kind[k], s / *n as f32)).collect();
            (m.len() >= p.min_observed).then_some((t, m))
        })
        .collect();

    let mut map = vec![u32::MAX; lib.precursors.len()];
    let mut precursors = Vec::new();
    let mut out = SpecLib { offsets: vec![0], ..Default::default() };
    for (i, pr) in lib.precursors.iter().enumerate() {
        let t = pair(i as u32);
        if !keep.contains(&t) {
            continue;
        }
        map[i] = precursors.len() as u32;
        let mut q = pr.clone();
        q.target = pr.target.map(|t| map[t as usize]);
        precursors.push(q);
        out.rt.push(rt_of(t));
        out.ccs.push(sl.ccs[i]);
        let predicted = || sl.fragments(i).map(|k| (sl.frag_mz[k], sl.frag_intensity[k], sl.frag_kind[k])).collect::<Vec<_>>();
        let mut frags = match refined.get(&t) {
            Some(m) => {
                let f: Vec<_> = sl.fragments(i).filter_map(|k| m.get(&sl.frag_kind[k]).map(|v| (sl.frag_mz[k], *v, sl.frag_kind[k]))).collect();
                if f.len() >= 3 { f } else { predicted() }
            }
            None => predicted(),
        };
        frags.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (mz, int, kind) in frags {
            out.frag_mz.push(mz);
            out.frag_intensity.push(int);
            out.frag_kind.push(kind);
        }
        out.offsets.push(out.frag_mz.len() as u32);
    }
    let mut library = lib.clone();
    library.precursors = precursors;
    (Cached { key: format!("{} refined", c.key), library, speclib: out }, refined.len())
}
