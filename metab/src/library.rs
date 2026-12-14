//! Spectral libraries: MassBank records and MSP files in, a curated MSP out.
//!
//! - MassBank record format (MassBank-data repository, one `.txt` file per
//!   spectrum): `ACCESSION`, `LICENSE`, `AUTHORS`, `CH$NAME`, `CH$FORMULA`,
//!   `CH$EXACT_MASS`, `CH$SMILES`, `CH$LINK: INCHIKEY`,
//!   `AC$INSTRUMENT(_TYPE)`, `AC$MASS_SPECTROMETRY: MS_TYPE / ION_MODE /
//!   COLLISION_ENERGY`, `MS$FOCUSED_ION: PRECURSOR_M/Z / PRECURSOR_TYPE` and
//!   the `PK$PEAK` table, ending with `//`.
//! - MSP (NIST style, as exported by MoNA and MassBank): `Key: value`
//!   headers, `Num Peaks:`, then peak lines (`mz intensity`, also several
//!   pairs per line separated by `;`), records separated by blank lines.
//!   `license=...` and other `key=value` items inside `Comments:` are read
//!   too (MoNA).
//!
//! The curated library is written as MSP with explicit `License` and
//! `Authors` fields, so that attribution travels with each spectrum and the
//! file can be read by other tools.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// One library spectrum.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LibraryEntry {
    /// Accession (MassBank) or DB# / name (MSP).
    pub id: String,
    pub name: String,
    pub formula: String,
    pub inchikey: String,
    pub smiles: String,
    pub exact_mass: Option<f64>,
    pub precursor_mz: Option<f64>,
    /// Precursor type, e.g. `[M+H]+`.
    pub adduct: String,
    /// +1, -1, or 0 when unknown.
    pub polarity: i8,
    /// 2 for MS2; 0 when unknown.
    pub ms_level: u8,
    /// e.g. `LC-ESI-QTOF`.
    pub instrument_type: String,
    pub instrument: String,
    pub collision_energy: String,
    /// Licence as given by the source, e.g. `CC BY`.
    pub licence: String,
    pub authors: String,
    /// Fragment m/z, ascending.
    pub mz: Vec<f64>,
    pub intensity: Vec<f32>,
}

impl LibraryEntry {
    pub fn peaks(&self) -> impl Iterator<Item = (f64, f32)> + '_ {
        self.mz.iter().copied().zip(self.intensity.iter().copied())
    }

    fn sort_peaks(&mut self) {
        if self.mz.windows(2).all(|w| w[0] <= w[1]) {
            return;
        }
        let mut p: Vec<(f64, f32)> = self.peaks().collect();
        p.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.mz = p.iter().map(|x| x.0).collect();
        self.intensity = p.iter().map(|x| x.1).collect();
    }
}

/// A spectral library.
#[derive(Debug, Clone, Default)]
pub struct Library {
    pub entries: Vec<LibraryEntry>,
}

/// Licence classes for curation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LicenceClass {
    /// CC0, public domain, dl-de/zero-2-0.
    PublicDomain,
    /// CC BY (any version), dl-de/by-2-0: commercial use with attribution.
    Attribution,
    /// CC BY-SA: commercial use, attribution, derived data under the same
    /// licence.
    ShareAlike,
    /// Any NC licence.
    NonCommercial,
    /// Any ND licence.
    NoDerivatives,
    /// Missing or not recognised.
    Unclear,
}

impl LicenceClass {
    /// Whether the curation policy keeps records under this class
    /// (see `LIBRARIES.md`).
    pub fn keep(self) -> bool {
        matches!(self, Self::PublicDomain | Self::Attribution | Self::ShareAlike)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PublicDomain => "public domain",
            Self::Attribution => "attribution",
            Self::ShareAlike => "share-alike",
            Self::NonCommercial => "non-commercial",
            Self::NoDerivatives => "no-derivatives",
            Self::Unclear => "unclear",
        }
    }
}

/// Classify a licence string as found in MassBank, MoNA or GNPS records.
pub fn classify_licence(s: &str) -> LicenceClass {
    let u = s.trim().to_ascii_uppercase().replace(['_', '-'], " ");
    let words: Vec<&str> = u.split(|c: char| c.is_whitespace() || c == '/' || c == ',').filter(|w| !w.is_empty()).collect();
    let has = |w: &str| words.contains(&w);
    if u.is_empty() {
        return LicenceClass::Unclear;
    }
    if has("NC") || u.contains("NONCOMMERCIAL") || u.contains("NON COMMERCIAL") {
        return LicenceClass::NonCommercial;
    }
    if has("ND") || u.contains("NODERIV") || u.contains("NO DERIV") {
        return LicenceClass::NoDerivatives;
    }
    if has("CC0") || u.contains("PUBLIC DOMAIN") || (has("DL") && has("DE") && has("ZERO")) {
        return LicenceClass::PublicDomain;
    }
    let cc = has("CC") || u.starts_with("CREATIVE COMMONS") || u.starts_with("CCBY");
    if cc && has("SA") {
        return LicenceClass::ShareAlike;
    }
    let version_ok = words.iter().all(|w| {
        matches!(
            *w,
            "CC" | "BY" | "CCBY" | "CREATIVE" | "COMMONS" | "ATTRIBUTION" | "1.0" | "2.0" | "2.5" | "3.0" | "4.0" | "INTERNATIONAL"
        )
    });
    if cc && (has("BY") || has("CCBY") || has("ATTRIBUTION")) && version_ok {
        return LicenceClass::Attribution;
    }
    if has("DL") && has("DE") && has("BY") {
        return LicenceClass::Attribution;
    }
    LicenceClass::Unclear
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// First number in `s` (e.g. `179.0697`, `179.07 (calc)`).
fn first_number(s: &str) -> Option<f64> {
    s.split(|c: char| c.is_whitespace() || c == ',' || c == '/' || c == ';')
        .find(|w| !w.is_empty())
        .and_then(|w| w.parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn polarity_of(s: &str) -> i8 {
    match s.trim().to_ascii_uppercase().as_str() {
        "POSITIVE" | "P" | "POS" | "+" => 1,
        "NEGATIVE" | "N" | "NEG" | "-" => -1,
        _ => 0,
    }
}

fn ms_level_of(s: &str) -> u8 {
    let u = s.trim().to_ascii_uppercase();
    match u.as_str() {
        "MS" | "MS1" => 1,
        _ => u.strip_prefix("MS").and_then(|x| x.parse().ok()).unwrap_or(0),
    }
}

/// Parse one MassBank record (text of one `.txt` file).
pub fn parse_massbank_record(text: &str) -> io::Result<LibraryEntry> {
    let mut e = LibraryEntry::default();
    let mut in_peaks = false;
    for line in text.lines() {
        if line.starts_with("//") {
            break;
        }
        if in_peaks {
            if let Some(rest) = line.strip_prefix("  ") {
                let mut w = rest.split_whitespace();
                let (Some(m), Some(i)) = (w.next(), w.next()) else { continue };
                let (Ok(m), Ok(i)) = (m.parse::<f64>(), i.parse::<f64>()) else {
                    return Err(bad(format!("{}: bad peak line {line:?}", e.id)));
                };
                e.mz.push(m);
                e.intensity.push(i as f32);
                continue;
            }
            in_peaks = false;
        }
        if line.starts_with("  ") {
            continue; // continuation of a multi-line field (annotations)
        }
        let Some((tag, value)) = line.split_once(": ") else { continue };
        let value = value.trim();
        match tag {
            "ACCESSION" => e.id = value.to_string(),
            "LICENSE" => e.licence = value.to_string(),
            "AUTHORS" => e.authors = value.to_string(),
            "CH$NAME" if e.name.is_empty() => e.name = value.to_string(),
            "CH$FORMULA" => e.formula = value.to_string(),
            "CH$EXACT_MASS" => e.exact_mass = first_number(value),
            "CH$SMILES" if value != "N/A" => e.smiles = value.to_string(),
            "CH$LINK" => {
                if let Some(k) = value.strip_prefix("INCHIKEY ") {
                    e.inchikey = k.trim().to_string();
                }
            }
            "AC$INSTRUMENT" => e.instrument = value.to_string(),
            "AC$INSTRUMENT_TYPE" => e.instrument_type = value.to_string(),
            "AC$MASS_SPECTROMETRY" => {
                let (k, v) = value.split_once(' ').unwrap_or((value, ""));
                match k {
                    "MS_TYPE" => e.ms_level = ms_level_of(v),
                    "ION_MODE" => e.polarity = polarity_of(v),
                    "COLLISION_ENERGY" => e.collision_energy = v.trim().to_string(),
                    _ => {}
                }
            }
            "MS$FOCUSED_ION" => {
                let (k, v) = value.split_once(' ').unwrap_or((value, ""));
                match k {
                    "PRECURSOR_M/Z" => e.precursor_mz = first_number(v),
                    "PRECURSOR_TYPE" => e.adduct = v.trim().to_string(),
                    _ => {}
                }
            }
            "PK$PEAK" => in_peaks = true,
            _ => {}
        }
    }
    if e.id.is_empty() {
        return Err(bad("no ACCESSION"));
    }
    e.sort_peaks();
    Ok(e)
}

/// All `.txt` files under `dir` whose names start with `MSBNK-` (MassBank-data
/// layout), sorted.
pub fn massbank_files(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for ent in std::fs::read_dir(&d)? {
            let ent = ent?;
            let p = ent.path();
            if ent.file_type()?.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "txt") && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("MSBNK-")) {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Lines with invalid UTF-8 replaced rather than rejected (some records
/// carry Latin-1 author names).
fn lossy_lines(r: impl BufRead) -> impl Iterator<Item = io::Result<String>> {
    r.split(b'\n').map(|l| {
        l.map(|mut b| {
            if b.last() == Some(&b'\r') {
                b.pop();
            }
            String::from_utf8(b).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
        })
    })
}

/// Split concatenated MassBank records (each ending with a `//` line), as
/// from `tar xzOf MassBank-data-<version>.tar.gz --wildcards '*/MSBNK-*.txt'`,
/// and call `f` with the text of each record.
pub fn for_each_massbank_record(r: impl BufRead, mut f: impl FnMut(String)) -> io::Result<()> {
    let mut cur = String::new();
    for line in lossy_lines(r) {
        let line = line?;
        if let Some(rest) = line.strip_prefix("//") {
            cur.push_str("//\n");
            f(std::mem::take(&mut cur));
            // a file without a final newline runs into the next record
            if !rest.trim().is_empty() {
                cur.push_str(rest);
                cur.push('\n');
            }
        } else {
            cur.push_str(&line);
            cur.push('\n');
        }
    }
    if !cur.trim().is_empty() {
        f(cur);
    }
    Ok(())
}

fn split_comment_items(s: &str) -> Vec<(String, String)> {
    // MoNA: "SMILES=..." "license=CC BY" ... ; also unquoted key=value
    let mut out = Vec::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        let item;
        if let Some(r) = rest.strip_prefix('"') {
            let end = r.find('"').unwrap_or(r.len());
            item = &r[..end];
            rest = r.get(end + 1..).unwrap_or("").trim_start();
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            item = &rest[..end];
            rest = rest[end..].trim_start();
        }
        if let Some((k, v)) = item.split_once('=') {
            out.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    out
}

impl Library {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Open a library: a MassBank-data directory (all `MSBNK-*.txt` records
    /// below it), one MassBank record (`.txt`), or an MSP file.
    pub fn open(path: &Path) -> io::Result<Self> {
        if path.is_dir() {
            let mut entries = Vec::new();
            for f in massbank_files(path)? {
                let text = String::from_utf8_lossy(&std::fs::read(&f)?).into_owned();
                entries.push(parse_massbank_record(&text).map_err(|e| bad(format!("{}: {e}", f.display())))?);
            }
            return Ok(Self { entries });
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext == "txt" {
            let text = String::from_utf8_lossy(&std::fs::read(path)?).into_owned();
            return Ok(Self {
                entries: vec![parse_massbank_record(&text)?],
            });
        }
        Self::read_msp(BufReader::new(File::open(path)?))
    }

    /// Read MSP.
    pub fn read_msp(r: impl BufRead) -> io::Result<Self> {
        let mut entries = Vec::new();
        let mut e = LibraryEntry::default();
        let mut in_peaks = false;
        let mut started = false;
        let finish = |e: &mut LibraryEntry, entries: &mut Vec<LibraryEntry>| {
            let mut x = std::mem::take(e);
            if x.id.is_empty() {
                x.id = x.name.clone();
            }
            x.sort_peaks();
            entries.push(x);
        };
        for line in lossy_lines(r) {
            let line = line?;
            let t = line.trim();
            if t.is_empty() {
                if started {
                    finish(&mut e, &mut entries);
                }
                started = false;
                in_peaks = false;
                continue;
            }
            started = true;
            if in_peaks && t.as_bytes()[0].is_ascii_digit() {
                for part in t.split(';') {
                    let mut w = part.split_whitespace();
                    let (Some(m), Some(i)) = (w.next(), w.next()) else { continue };
                    if let (Ok(m), Ok(i)) = (m.parse::<f64>(), i.parse::<f64>()) {
                        e.mz.push(m);
                        e.intensity.push(i as f32);
                    }
                }
                continue;
            }
            let Some((k, v)) = t.split_once(':') else { continue };
            let v = v.trim();
            match k.trim().to_ascii_lowercase().as_str() {
                "name" => e.name = v.to_string(),
                "db#" | "accession" | "spectrumid" => e.id = v.to_string(),
                "inchikey" => e.inchikey = v.to_string(),
                "formula" => e.formula = v.to_string(),
                "smiles" => e.smiles = v.to_string(),
                "exactmass" | "exact_mass" => e.exact_mass = first_number(v),
                "precursormz" | "precursor_mz" => e.precursor_mz = first_number(v),
                "precursor_type" | "precursortype" | "adduct" => e.adduct = v.to_string(),
                "ion_mode" | "ionmode" | "polarity" => e.polarity = polarity_of(v),
                "spectrum_type" | "spectrumtype" | "mslevel" | "ms_level" => {
                    e.ms_level = if v.chars().all(|c| c.is_ascii_digit()) {
                        v.parse().unwrap_or(0)
                    } else {
                        ms_level_of(v)
                    }
                }
                "instrument_type" | "instrumenttype" => e.instrument_type = v.to_string(),
                "instrument" => e.instrument = v.to_string(),
                "collision_energy" | "collisionenergy" => e.collision_energy = v.to_string(),
                "license" | "licence" => e.licence = v.to_string(),
                "authors" => e.authors = v.to_string(),
                "comments" | "comment" => {
                    for (ck, cv) in split_comment_items(v) {
                        match ck.as_str() {
                            "license" if e.licence.is_empty() => e.licence = cv,
                            "smiles" if e.smiles.is_empty() => e.smiles = cv,
                            "inchikey" if e.inchikey.is_empty() => e.inchikey = cv,
                            "authors" if e.authors.is_empty() => e.authors = cv,
                            _ => {}
                        }
                    }
                }
                "num peaks" | "num_peaks" | "numpeaks" => in_peaks = true,
                _ => {}
            }
        }
        if started {
            finish(&mut e, &mut entries);
        }
        Ok(Self { entries })
    }

    /// Write MSP: one record per entry with all fields this module reads.
    pub fn write_msp(&self, w: &mut impl Write) -> io::Result<()> {
        let clean = |s: &str| s.replace(['\n', '\r'], " ");
        for e in &self.entries {
            writeln!(w, "Name: {}", clean(&e.name))?;
            writeln!(w, "DB#: {}", clean(&e.id))?;
            writeln!(w, "InChIKey: {}", clean(&e.inchikey))?;
            writeln!(w, "Formula: {}", clean(&e.formula))?;
            if let Some(m) = e.exact_mass {
                writeln!(w, "ExactMass: {m}")?;
            }
            if !e.smiles.is_empty() {
                writeln!(w, "SMILES: {}", clean(&e.smiles))?;
            }
            if let Some(m) = e.precursor_mz {
                writeln!(w, "PrecursorMZ: {m}")?;
            }
            writeln!(w, "Precursor_type: {}", clean(&e.adduct))?;
            let pol = match e.polarity {
                1 => "Positive",
                -1 => "Negative",
                _ => "Unknown",
            };
            writeln!(w, "Ion_mode: {pol}")?;
            if e.ms_level > 0 {
                writeln!(w, "Spectrum_type: MS{}", e.ms_level)?;
            }
            writeln!(w, "Instrument_type: {}", clean(&e.instrument_type))?;
            writeln!(w, "Instrument: {}", clean(&e.instrument))?;
            writeln!(w, "Collision_energy: {}", clean(&e.collision_energy))?;
            writeln!(w, "License: {}", clean(&e.licence))?;
            writeln!(w, "Authors: {}", clean(&e.authors))?;
            writeln!(w, "Num Peaks: {}", e.mz.len())?;
            for (m, i) in e.peaks() {
                writeln!(w, "{m}\t{i}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORD: &str = "ACCESSION: MSBNK-TEST-AC000001
RECORD_TITLE: Mellein; LC-ESI-ITFT; MS2; CE: 10; R=17500; [M+H]+
LICENSE: CC BY-SA
AUTHORS: A. Author, B. Author
CH$NAME: Mellein
CH$NAME: Ochracin
CH$FORMULA: C10H10O3
CH$EXACT_MASS: 178.06299
CH$SMILES: CC1CC2=C(C(=CC=C2)O)C(=O)O1
CH$IUPAC: InChI=1S/C10H10O3/c1-6-5-7-3-2-4-8(11)9(7)10(12)13-6/h2-4,6,11H,5H2,1H3
CH$LINK: INCHIKEY KWILGNNWGSNMPA-UHFFFAOYSA-N
CH$LINK: CAS 17397-85-2
AC$INSTRUMENT: Q-Exactive Orbitrap Thermo Scientific
AC$INSTRUMENT_TYPE: LC-ESI-ITFT
AC$MASS_SPECTROMETRY: MS_TYPE MS2
AC$MASS_SPECTROMETRY: ION_MODE POSITIVE
AC$MASS_SPECTROMETRY: COLLISION_ENERGY 10(NCE)
MS$FOCUSED_ION: BASE_PEAK 161.0591
MS$FOCUSED_ION: PRECURSOR_M/Z 179.0697
MS$FOCUSED_ION: PRECURSOR_TYPE [M+H]+
PK$SPLASH: splash10-03fr-0900000000-035ec76d23650a15673b
PK$ANNOTATION: m/z tentative_formula mass_error(ppm)
  133.0643 C9H9O1+ -3.74
  151.0751 C9H11O2+ -1.72
PK$NUM_PEAK: 3
PK$PEAK: m/z int. rel.int.
  161.0597 96508.4375 999
  133.0648 21905.33203125 225
  179.0703 72563.875 750
//
";

    #[test]
    fn massbank_record() {
        let e = parse_massbank_record(RECORD).unwrap();
        assert_eq!(e.id, "MSBNK-TEST-AC000001");
        assert_eq!(e.name, "Mellein");
        assert_eq!(e.formula, "C10H10O3");
        assert_eq!(e.inchikey, "KWILGNNWGSNMPA-UHFFFAOYSA-N");
        assert_eq!(e.exact_mass, Some(178.06299));
        assert_eq!(e.precursor_mz, Some(179.0697));
        assert_eq!(e.adduct, "[M+H]+");
        assert_eq!(e.polarity, 1);
        assert_eq!(e.ms_level, 2);
        assert_eq!(e.collision_energy, "10(NCE)");
        assert_eq!(e.instrument_type, "LC-ESI-ITFT");
        assert_eq!(e.licence, "CC BY-SA");
        assert_eq!(e.mz, vec![133.0648, 161.0597, 179.0703]);
        assert_eq!(e.intensity[1], 96_508.44);
    }

    #[test]
    fn msp_round_trip() {
        let e = parse_massbank_record(RECORD).unwrap();
        let lib = Library { entries: vec![e.clone(), e] };
        let mut buf = Vec::new();
        lib.write_msp(&mut buf).unwrap();
        let back = Library::read_msp(&buf[..]).unwrap();
        assert_eq!(back.entries, lib.entries);
    }

    #[test]
    fn msp_mona_style() {
        let text = "Name: Caffeine\nPrecursor_type: [M+H]+\nSpectrum_type: MS2\nPrecursorMZ: 195.0877\nIon_mode: P\n\
Comments: \"SMILES=CN1C=NC2=C1C(=O)N(C(=O)N2C)C\" \"license=CC BY 4.0\" \"authors=X\"\nNum Peaks: 3\n\
138.0662 100; 110.0713 20\n195.0877 50\n\nName: Other\nIon_mode: Negative\nNum Peaks: 1\n100 1\n";
        let lib = Library::read_msp(text.as_bytes()).unwrap();
        assert_eq!(lib.len(), 2);
        let e = &lib.entries[0];
        assert_eq!(e.id, "Caffeine");
        assert_eq!(e.polarity, 1);
        assert_eq!(e.ms_level, 2);
        assert_eq!(e.licence, "CC BY 4.0");
        assert_eq!(e.authors, "X");
        assert_eq!(e.mz, vec![110.0713, 138.0662, 195.0877]);
        assert_eq!(lib.entries[1].polarity, -1);
    }

    #[test]
    fn licences() {
        use LicenceClass::*;
        for (s, c) in [
            ("CC BY", Attribution),
            ("CC BY 4.0", Attribution),
            ("CC-BY-4.0", Attribution),
            ("CC BY-SA", ShareAlike),
            ("CC BY-NC", NonCommercial),
            ("CC BY-NC-SA", NonCommercial),
            ("CC BY-ND", NoDerivatives),
            ("CC0", PublicDomain),
            ("CC0 1.0", PublicDomain),
            ("dl-de/zero-2-0", PublicDomain),
            ("dl-de/by-2-0", Attribution),
            ("", Unclear),
            ("Copyright Foo Inc.", Unclear),
            ("CC BY plus restrictions", Unclear),
        ] {
            assert_eq!(classify_licence(s), c, "{s}");
        }
    }
}
