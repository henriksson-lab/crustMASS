//! In-silico precursor library: digestion, modifications, charges, decoys.

use std::collections::HashMap;

use crate::chem::mz;
use crate::decoy;
use crate::digest::{trypsin, DigestParams};
use crate::fasta::Protein;
use crate::peptide::{Modification, Peptide, Site};

#[derive(Debug, Clone)]
pub struct LibraryParams {
    pub digest: DigestParams,
    pub fixed: Vec<Modification>,
    pub variable: Vec<Modification>,
    pub max_variable: usize,
    pub charges: (u8, u8),
    pub precursor_mz: (f64, f64),
}

impl Default for LibraryParams {
    /// The defaults of alphaDIA's library prediction.
    fn default() -> Self {
        Self {
            digest: DigestParams::default(),
            fixed: vec![Modification::parse("Carbamidomethyl@C").unwrap()],
            variable: vec![Modification::parse("Oxidation@M").unwrap(), Modification::parse("Acetyl@Protein_N-term").unwrap()],
            max_variable: 2,
            charges: (2, 4),
            precursor_mz: (400.0, 1200.0),
        }
    }
}

/// One precursor: a modified peptide at a charge.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Precursor {
    pub peptide: u32,
    pub charge: u8,
    pub mz: f64,
    /// For a decoy, the index of its target precursor (same modifications
    /// and charge); `None` for targets.
    pub target: Option<u32>,
}

impl Precursor {
    pub fn is_decoy(&self) -> bool {
        self.target.is_some()
    }
}

/// The library. Peptides index into `peptides`; `proteins[p]` lists the
/// protein indices of peptide `p` (decoys share their target's proteins).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Library {
    pub modifications: Vec<Modification>,
    pub peptides: Vec<Peptide>,
    pub peptide_proteins: Vec<Vec<u32>>,
    pub protein_accessions: Vec<String>,
    pub precursors: Vec<Precursor>,
}

impl Library {
    pub fn targets(&self) -> usize {
        self.precursors.iter().filter(|p| !p.is_decoy()).count()
    }
}

/// Variable modification placements: all subsets of at most `max` of the
/// candidate `(position, mod)` pairs, with at most one modification per
/// position.
fn placements(cands: &[(u16, u16)], max: usize) -> Vec<Vec<(u16, u16)>> {
    let mut out = vec![Vec::new()];
    fn rec(c: &[(u16, u16)], start: usize, max: usize, cur: &mut Vec<(u16, u16)>, out: &mut Vec<Vec<(u16, u16)>>) {
        if cur.len() == max {
            return;
        }
        for i in start..c.len() {
            if cur.iter().any(|x| x.0 == c[i].0) {
                continue;
            }
            cur.push(c[i]);
            out.push(cur.clone());
            rec(c, i + 1, max, cur, out);
            cur.pop();
        }
    }
    rec(cands, 0, max, &mut Vec::new(), &mut out);
    out
}

/// Build the library of targets and decoys. A decoy is made from every
/// target peptide whose decoy sequence is not itself a target; each decoy
/// precursor follows its target.
pub fn build(proteins: &[Protein], params: &LibraryParams) -> Library {
    let mut modifications = params.fixed.clone();
    let n_fixed = modifications.len();
    modifications.extend(params.variable.iter().cloned());

    // unmodified sequences -> (proteins, protein N-terminal)
    let mut seqs: HashMap<Vec<u8>, (Vec<u32>, bool)> = HashMap::new();
    for (pi, prot) in proteins.iter().enumerate() {
        for c in trypsin(&prot.sequence, &params.digest) {
            let e = seqs.entry(prot.sequence[c.start..c.end].to_vec()).or_default();
            if e.0.last() != Some(&(pi as u32)) {
                e.0.push(pi as u32);
            }
            e.1 |= c.protein_nterm;
        }
    }
    let mut seq_list: Vec<(Vec<u8>, (Vec<u32>, bool))> = seqs.into_iter().collect();
    seq_list.sort_by(|a, b| a.0.cmp(&b.0));

    let target_set: std::collections::HashSet<&[u8]> = seq_list.iter().map(|s| s.0.as_slice()).collect();
    let mut peptides = Vec::new();
    let mut peptide_proteins = Vec::new();
    let mut precursors: Vec<Precursor> = Vec::new();
    for (seq, (prots, nterm)) in &seq_list {
        let mut fixed = Vec::new();
        let mut cands = Vec::new();
        for (k, m) in modifications.iter().enumerate() {
            let positions: Vec<u16> = match m.site {
                Site::Residue(a) => seq.iter().enumerate().filter(|(_, x)| **x == a).map(|(i, _)| i as u16).collect(),
                Site::AnyNterm => vec![0],
                Site::ProteinNterm if *nterm => vec![0],
                Site::ProteinNterm => vec![],
            };
            for p in positions {
                if k < n_fixed {
                    fixed.push((p, k as u16));
                } else {
                    cands.push((p, k as u16));
                }
            }
        }
        let decoy_seq = decoy::diann(seq);
        let with_decoy = !target_set.contains(decoy_seq.as_slice());
        for var in placements(&cands, params.max_variable) {
            let mut mods = fixed.clone();
            mods.extend(var);
            mods.sort();
            let target = Peptide { sequence: seq.clone(), mods };
            let mass = target.neutral_mass(&modifications);
            let first = precursors.len();
            let id = peptides.len() as u32;
            for z in params.charges.0..=params.charges.1 {
                let m = mz(mass, z);
                if m >= params.precursor_mz.0 && m <= params.precursor_mz.1 {
                    precursors.push(Precursor { peptide: id, charge: z, mz: m, target: None });
                }
            }
            if precursors.len() == first {
                continue;
            }
            let last = precursors.len();
            let mods = target.mods.clone();
            peptides.push(target);
            peptide_proteins.push(prots.clone());
            if with_decoy {
                // the decoy carries the target's modifications at the same
                // positions and its charges (its m/z may then fall slightly
                // outside the precursor range)
                let decoy = Peptide { sequence: decoy_seq.clone(), mods };
                let dmass = decoy.neutral_mass(&modifications);
                let did = peptides.len() as u32;
                for t in first..last {
                    let z = precursors[t].charge;
                    precursors.push(Precursor { peptide: did, charge: z, mz: mz(dmass, z), target: Some(t as u32) });
                }
                peptides.push(decoy);
                peptide_proteins.push(prots.clone());
            }
        }
    }
    Library {
        modifications,
        peptides,
        peptide_proteins,
        protein_accessions: proteins.iter().map(|p| p.accession.clone()).collect(),
        precursors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_library() {
        let prots = vec![Protein { accession: "P1".into(), description: String::new(), sequence: b"MSAMPLECKPEPTIDEMSEQR".to_vec() }];
        let mut params = LibraryParams::default();
        params.digest.min_len = 5;
        params.precursor_mz = (0.0, 1e9);
        let lib = build(&prots, &params);
        let names: Vec<String> = lib.peptides.iter().map(|p| p.modified_sequence(&lib.modifications)).collect();
        // fixed carbamidomethyl, protein N-term acetyl, oxidation
        assert!(names.contains(&"[Acetyl]-SAMPLEC[Carbamidomethyl]K".to_string()), "{names:?}");
        assert!(names.contains(&"MSAM[Oxidation]PLEC[Carbamidomethyl]K".to_string()), "{names:?}");
        assert!(names.contains(&"PEPTIDEM[Oxidation]SEQR".to_string()), "{names:?}");
        // every peptide has 3 charges, and decoys mirror targets
        assert_eq!(lib.precursors.len(), 3 * lib.peptides.len());
        assert_eq!(lib.targets() * 2, lib.precursors.len());
    }

    #[test]
    fn placement_count() {
        // 3 sites, at most 2: 1 + 3 + 3
        assert_eq!(placements(&[(1, 0), (2, 0), (3, 0)], 2).len(), 7);
        // two mods on one position are not combined
        assert_eq!(placements(&[(0, 0), (0, 1)], 2).len(), 3);
    }
}
