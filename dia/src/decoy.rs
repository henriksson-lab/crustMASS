//! Decoy sequences, as DIA-NN (and alphaDIA by default): the second and the
//! second to last residues are mutated; the termini are kept. Port of
//! alphabase `DIANNDecoyGenerator` (Apache-2.0).

const RAW: &[u8] = b"GAVLIFMPWSCTYHKRQENDBJOUXZ";
const MUTATED: &[u8] = b"LLLVVLLLLTSSSSLLNDQEVVVVVV";

fn mutate(a: u8) -> u8 {
    RAW.iter().position(|r| *r == a).map(|i| MUTATED[i]).unwrap_or(a)
}

/// The decoy of a target sequence (length at least 4 for both mutations to
/// fall on different residues; shorter sequences are mutated as far as
/// possible).
pub fn diann(sequence: &[u8]) -> Vec<u8> {
    let mut d = sequence.to_vec();
    let n = d.len();
    if n >= 3 {
        d[1] = mutate(sequence[1]);
        d[n - 2] = mutate(sequence[n - 2]);
    }
    d
}

#[cfg(test)]
mod tests {
    #[test]
    fn decoy() {
        // E -> D at both mutated positions
        assert_eq!(super::diann(b"PEPTIDEK"), b"PDPTIDDK");
        assert_eq!(super::diann(b"GAK"), b"GLK");
    }
}
