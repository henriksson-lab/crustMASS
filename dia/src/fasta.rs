//! FASTA reading.

use std::io::{self, BufRead};

#[derive(Debug, Clone, PartialEq)]
pub struct Protein {
    /// The header up to the first whitespace, without `>`.
    pub accession: String,
    pub description: String,
    pub sequence: Vec<u8>,
}

/// Read all records. Sequence letters are upper-cased; whitespace and `*`
/// are dropped.
pub fn read<R: BufRead>(r: R) -> io::Result<Vec<Protein>> {
    let mut out: Vec<Protein> = Vec::new();
    for line in r.lines() {
        let line = line?;
        if let Some(h) = line.strip_prefix('>') {
            let (acc, desc) = h.split_once(char::is_whitespace).unwrap_or((h, ""));
            out.push(Protein { accession: acc.to_string(), description: desc.trim().to_string(), sequence: Vec::new() });
        } else if let Some(p) = out.last_mut() {
            p.sequence.extend(line.bytes().filter(|b| b.is_ascii_alphabetic()).map(|b| b.to_ascii_uppercase()));
        } else if !line.trim().is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "FASTA: sequence before the first header"));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse() {
        let p = super::read(&b">sp|P1|A desc here\nMKR\nab*\n>P2\nGG\n"[..]).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].accession, "sp|P1|A");
        assert_eq!(p[0].description, "desc here");
        assert_eq!(p[0].sequence, b"MKRAB");
        assert_eq!(p[1].sequence, b"GG");
    }
}
