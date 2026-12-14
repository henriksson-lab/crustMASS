//! Monoisotopic masses (Unimod values).

pub const PROTON: f64 = 1.007_276_466_812;
pub const H2O: f64 = 18.010_564_684;
/// Mass difference between the first isotope peak and the monoisotopic peak
/// for peptides (averagine approximation, 13C - 12C).
pub const ISOTOPE_SPACING: f64 = 1.003_354_835;

/// Monoisotopic residue mass of an amino acid, `None` for ambiguous or
/// unknown letters (B, J, X, Z, ...).
pub fn residue_mass(aa: u8) -> Option<f64> {
    Some(match aa {
        b'G' => 57.021_463_735,
        b'A' => 71.037_113_805,
        b'S' => 87.032_028_435,
        b'P' => 97.052_763_875,
        b'V' => 99.068_413_945,
        b'T' => 101.047_678_505,
        b'C' => 103.009_184_505,
        b'L' | b'I' => 113.084_064_015,
        b'N' => 114.042_927_470,
        b'D' => 115.026_943_065,
        b'Q' => 128.058_577_540,
        b'K' => 128.094_963_050,
        b'E' => 129.042_593_135,
        b'M' => 131.040_484_645,
        b'H' => 137.058_911_875,
        b'F' => 147.068_413_945,
        b'R' => 156.101_111_050,
        b'Y' => 163.063_328_575,
        b'W' => 186.079_312_980,
        b'U' => 150.953_633_405,
        b'O' => 237.147_726_925,
        _ => return None,
    })
}

/// m/z of a neutral mass at charge `z`.
pub fn mz(neutral: f64, z: u8) -> f64 {
    (neutral + z as f64 * PROTON) / z as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peptide_mass() {
        // PEPTIDE, monoisotopic neutral mass 799.359964
        let m: f64 = b"PEPTIDE".iter().map(|a| residue_mass(*a).unwrap()).sum::<f64>() + H2O;
        assert!((m - 799.359_964).abs() < 1e-5, "{m}");
        assert!((mz(m, 2) - 400.687_258).abs() < 1e-5);
    }
}

/// Coefficient of the Mason-Schamp equation as alphabase uses it for
/// Bruker 1/K0 (`CCS_IM_COEF`), and the drift gas mass (N2).
const CCS_IM_COEF: f64 = 1059.62245;
const IM_GAS_MASS: f64 = 28.0;

/// Ion mobility 1/K0 (Vs/cm^2, Bruker) of an ion with collision cross
/// section `ccs` (square angstrom), as alphabase `ccs_to_mobility_bruker`.
pub fn ccs_to_mobility(ccs: f64, charge: u8, mz: f64) -> f64 {
    let m = mz * charge as f64;
    let reduced = m * IM_GAS_MASS / (m + IM_GAS_MASS);
    ccs * reduced.sqrt() / charge as f64 / CCS_IM_COEF
}
