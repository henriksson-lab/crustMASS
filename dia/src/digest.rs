//! In-silico digestion (as alphabase: `trypsin` cuts after every K or R,
//! also before P; the initiator methionine may be lost).

use crate::chem::residue_mass;

#[derive(Debug, Clone)]
pub struct DigestParams {
    pub missed_cleavages: usize,
    pub min_len: usize,
    pub max_len: usize,
}

impl Default for DigestParams {
    fn default() -> Self {
        Self { missed_cleavages: 1, min_len: 7, max_len: 35 }
    }
}

/// A peptide of a protein: `start..end` and whether it begins the protein
/// (position 0, or 1 after the loss of the initiator methionine).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cleaved {
    pub start: usize,
    pub end: usize,
    pub protein_nterm: bool,
}

/// Digest with trypsin. Peptides with residues of unknown mass (B, J, X,
/// Z, ...) are skipped.
pub fn trypsin(sequence: &[u8], p: &DigestParams) -> Vec<Cleaved> {
    let n = sequence.len();
    // cut positions: after K/R, plus both ends
    let mut cuts = vec![0];
    cuts.extend((0..n.saturating_sub(1)).filter(|&i| matches!(sequence[i], b'K' | b'R')).map(|i| i + 1));
    cuts.push(n);
    cuts.dedup();
    let valid = |s: usize, e: usize| {
        let len = e - s;
        len >= p.min_len && len <= p.max_len && sequence[s..e].iter().all(|a| residue_mass(*a).is_some())
    };
    let mut out = Vec::new();
    for i in 0..cuts.len() - 1 {
        for j in i + 1..cuts.len().min(i + 2 + p.missed_cleavages) {
            let (s, e) = (cuts[i], cuts[j]);
            if valid(s, e) {
                out.push(Cleaved { start: s, end: e, protein_nterm: s == 0 });
            }
            // the initiator methionine may be lost (alphabase keeps this
            // variant when the full peptide is longer than the minimum)
            if s == 0 && sequence.first() == Some(&b'M') && e - s > p.min_len && valid(1, e) {
                out.push(Cleaved { start: 1, end: e, protein_nterm: true });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleave() {
        let p = DigestParams { missed_cleavages: 1, min_len: 2, max_len: 50 };
        let seq = b"MAKPEKRGG";
        let got: Vec<&[u8]> = trypsin(seq, &p).iter().map(|c| &seq[c.start..c.end]).collect();
        assert_eq!(got, vec![&b"MAK"[..], b"AK", b"MAKPEK", b"AKPEK", b"PEK", b"PEKR", b"RGG", b"GG"]);
        assert!(trypsin(b"PEPXIDEK", &p).is_empty());
    }
}
