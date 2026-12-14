//! Protein inference: proteins with identical peptide sets are grouped,
//! groups are chosen by greedy parsimony (the group explaining most
//! unexplained peptides first), each peptide is assigned to its razor group,
//! and groups get q-values by target-decoy competition on their best
//! precursor score. Decoy groups are formed the same way from decoy
//! precursors (whose proteins are their targets' proteins).

use std::collections::{BTreeSet, HashMap};

use crate::fdr::qvalues;
use crate::library::Library;
use crate::pipeline::PrecursorResult;

#[derive(Debug, Clone)]
pub struct ProteinGroup {
    pub proteins: Vec<u32>,
    pub decoy: bool,
    /// Best precursor score.
    pub score: f32,
    pub q: f32,
    /// Precursors (indices into the results) assigned to the group.
    pub precursors: Vec<usize>,
    /// Sum of the three largest precursor quantities.
    pub quantity: f32,
}

fn infer(lib: &Library, res: &[PrecursorResult], members: &[usize], decoy: bool) -> Vec<ProteinGroup> {
    // peptide -> results; protein -> peptides
    let mut pep_results: HashMap<u32, Vec<usize>> = HashMap::new();
    for &i in members {
        pep_results.entry(lib.precursors[res[i].precursor as usize].peptide).or_default().push(i);
    }
    let mut prot_peps: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    for &pep in pep_results.keys() {
        for &pr in &lib.peptide_proteins[pep as usize] {
            prot_peps.entry(pr).or_default().insert(pep);
        }
    }
    // proteins with identical peptide sets form one candidate group
    let mut by_set: HashMap<BTreeSet<u32>, Vec<u32>> = HashMap::new();
    for (pr, peps) in prot_peps {
        by_set.entry(peps).or_default().push(pr);
    }
    let mut cands: Vec<(BTreeSet<u32>, Vec<u32>)> = by_set.into_iter().map(|(s, mut p)| {
        p.sort();
        (s, p)
    }).collect();
    cands.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
    // greedy parsimony
    let mut explained: BTreeSet<u32> = BTreeSet::new();
    let mut groups = Vec::new();
    loop {
        let best = cands
            .iter()
            .enumerate()
            .map(|(k, (s, p))| (k, s.difference(&explained).count(), p))
            .filter(|x| x.1 > 0)
            .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(a.2)));
        let Some((k, _, _)) = best else { break };
        let (set, proteins) = cands.swap_remove(k);
        let new: Vec<u32> = set.difference(&explained).copied().collect();
        explained.extend(new.iter().copied());
        let precursors: Vec<usize> = new.iter().flat_map(|p| pep_results[p].iter().copied()).collect();
        let score = precursors.iter().map(|&i| res[i].score).fold(f32::MIN, f32::max);
        let mut q: Vec<f32> = precursors.iter().map(|&i| res[i].quantity).collect();
        q.sort_by(|a, b| b.total_cmp(a));
        groups.push(ProteinGroup { proteins, decoy, score, q: 1.0, precursors, quantity: q.iter().take(3).sum() });
    }
    groups
}

/// Protein groups from the precursors passing `precursor_fdr`, with
/// group q-values.
pub fn groups(lib: &Library, res: &[PrecursorResult], precursor_fdr: f32) -> Vec<ProteinGroup> {
    let pass = |d: bool| -> Vec<usize> { (0..res.len()).filter(|&i| res[i].decoy == d && res[i].q <= precursor_fdr).collect() };
    let mut all = infer(lib, res, &pass(false), false);
    all.extend(infer(lib, res, &pass(true), true));
    let scores: Vec<f32> = all.iter().map(|g| g.score).collect();
    let decoy: Vec<bool> = all.iter().map(|g| g.decoy).collect();
    for (g, q) in all.iter_mut().zip(qvalues(&scores, &decoy)) {
        g.q = q;
    }
    all.sort_by(|a, b| b.score.total_cmp(&a.score));
    all
}
