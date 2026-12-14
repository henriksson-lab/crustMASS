//! Modifications, modified peptides and their fragment ions.

use crate::chem::{mz, residue_mass, H2O};

/// Where a modification may sit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Site {
    /// On a residue of this amino acid.
    Residue(u8),
    /// On the peptide N-terminus, any residue.
    AnyNterm,
    /// On the peptide N-terminus when the peptide starts the protein (after
    /// the optional loss of the initiator methionine).
    ProteinNterm,
}

/// A modification in the alphabase notation `Name@Site`, e.g.
/// `Oxidation@M`, `Acetyl@Protein_N-term`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Modification {
    pub name: String,
    pub site: Site,
    pub mass: f64,
}

impl Modification {
    /// The modifications known by name (Unimod monoisotopic masses).
    pub fn parse(spec: &str) -> Result<Self, String> {
        let (name, site) = spec.split_once('@').ok_or_else(|| format!("modification {spec:?}: expected Name@Site"))?;
        let mass = match name {
            "Carbamidomethyl" => 57.021_464,
            "Oxidation" => 15.994_915,
            "Acetyl" => 42.010_565,
            "Phospho" => 79.966_331,
            "Deamidated" => 0.984_016,
            "Gln->pyro-Glu" => -17.026_549,
            "Glu->pyro-Glu" => -18.010_565,
            "GlyGly" => 114.042_927,
            "Carbamyl" => 43.005_814,
            _ => return Err(format!("modification {name:?} is not known")),
        };
        let site = match site {
            "Protein_N-term" => Site::ProteinNterm,
            "Any_N-term" => Site::AnyNterm,
            s if s.len() == 1 && residue_mass(s.as_bytes()[0]).is_some() => Site::Residue(s.as_bytes()[0]),
            s => return Err(format!("modification site {s:?} is not supported")),
        };
        Ok(Self { name: name.to_string(), site, mass })
    }

    pub fn label(&self) -> String {
        let site = match self.site {
            Site::Residue(a) => (a as char).to_string(),
            Site::AnyNterm => "Any_N-term".to_string(),
            Site::ProteinNterm => "Protein_N-term".to_string(),
        };
        format!("{}@{}", self.name, site)
    }
}

/// A modified peptide. `mods` holds `(position, index into the modification
/// table)`, position 0 being the N-terminal residue; N-terminal
/// modifications use position 0 too and are told apart by their site.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Peptide {
    pub sequence: Vec<u8>,
    pub mods: Vec<(u16, u16)>,
}

impl Peptide {
    /// Per-residue masses including modifications (N-terminal modifications
    /// added to the first residue).
    pub fn residue_masses(&self, table: &[Modification]) -> Vec<f64> {
        let mut m: Vec<f64> = self.sequence.iter().map(|a| residue_mass(*a).expect("checked on digestion")).collect();
        for &(pos, k) in &self.mods {
            m[pos as usize] += table[k as usize].mass;
        }
        m
    }

    pub fn neutral_mass(&self, table: &[Modification]) -> f64 {
        self.residue_masses(table).iter().sum::<f64>() + H2O
    }

    /// The modified sequence in a ProForma-like notation with mod names,
    /// e.g. `[Acetyl]-PEPM[Oxidation]TIDEK`.
    pub fn modified_sequence(&self, table: &[Modification]) -> String {
        let mut out = String::new();
        let mut nterm: Vec<&str> = Vec::new();
        let mut at: Vec<Vec<&str>> = vec![Vec::new(); self.sequence.len()];
        for &(pos, k) in &self.mods {
            let m = &table[k as usize];
            match m.site {
                Site::Residue(_) => at[pos as usize].push(&m.name),
                _ => nterm.push(&m.name),
            }
        }
        for n in nterm {
            out.push_str(&format!("[{n}]-"));
        }
        for (i, a) in self.sequence.iter().enumerate() {
            out.push(*a as char);
            for n in &at[i] {
                out.push_str(&format!("[{n}]"));
            }
        }
        out
    }
}

/// Fragment ion series.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum IonType {
    B,
    Y,
}

/// One fragment ion: series, number of residues, charge and m/z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fragment {
    pub ion: IonType,
    pub number: u8,
    pub charge: u8,
    pub mz: f64,
}

/// b and y ions `1..len` at charges `1..=max_charge`, sorted by series,
/// charge and number, keeping those inside `mz_range`.
pub fn fragments(residues: &[f64], max_charge: u8, mz_range: (f64, f64)) -> Vec<Fragment> {
    let n = residues.len();
    let mut out = Vec::with_capacity(4 * n);
    for ion in [IonType::B, IonType::Y] {
        for charge in 1..=max_charge {
            let mut acc = if ion == IonType::Y { H2O } else { 0.0 };
            for number in 1..n {
                acc += match ion {
                    IonType::B => residues[number - 1],
                    IonType::Y => residues[n - number],
                };
                let m = mz(acc, charge);
                if m >= mz_range.0 && m <= mz_range.1 {
                    out.push(Fragment { ion, number: number as u8, charge, mz: m });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifications_and_fragments() {
        let table = vec![Modification::parse("Carbamidomethyl@C").unwrap(), Modification::parse("Oxidation@M").unwrap()];
        let p = Peptide { sequence: b"PEPCMK".to_vec(), mods: vec![(3, 0), (4, 1)] };
        assert_eq!(p.modified_sequence(&table), "PEPC[Carbamidomethyl]M[Oxidation]K");
        let r = p.residue_masses(&table);
        let f = fragments(&r, 1, (0.0, 1e9));
        // y1 of K: 128.094963 + 18.010565 + 1.007276
        let y1 = f.iter().find(|f| f.ion == IonType::Y && f.number == 1).unwrap();
        assert!((y1.mz - 147.112_804).abs() < 1e-5, "{}", y1.mz);
        // b2 of PE
        let b2 = f.iter().find(|f| f.ion == IonType::B && f.number == 2).unwrap();
        assert!((b2.mz - 227.102_634).abs() < 1e-5, "{}", b2.mz);
        assert_eq!(f.len(), 10);
        assert!(Modification::parse("Foo@M").is_err());
    }
}
