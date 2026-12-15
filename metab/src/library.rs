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
//! - JSON exports of GNPS (one library per file, from
//!   external.gnps2.org/gnpslibrary) and MoNA (mona.fiehnlab.ucdavis.edu
//!   downloads): [`parse_gnps_json`] and [`parse_mona_json`] for one record,
//!   with [`json::for_each_array_element`] to stream a file.
//!
//! The curated library is written as MSP with explicit `License` and
//! `Authors` fields, so that attribution travels with each spectrum and the
//! file can be read by other tools.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use crate::json;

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
    /// Where the record was taken from (`massbank`, `gnps`, `mona`), or
    /// empty.
    pub source: String,
    /// Sub-library within the source (GNPS `library_membership`, MoNA
    /// `library`), or empty.
    pub library: String,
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
        Self::read_msp_file(path)
    }

    /// Read an MSP file in parallel: the memory-mapped file is cut at blank
    /// lines (record boundaries) into chunks that are parsed independently;
    /// the result equals [`Library::read_msp`] on the whole file.
    pub fn read_msp_file(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        if len < (1 << 22) {
            return Self::read_msp(BufReader::new(f));
        }
        // SAFETY: read-only mapping; the file must not be truncated while read
        let m = unsafe { memmap2::Mmap::map(&f)? };
        let b: &[u8] = &m;
        let n_chunks = (rayon::current_num_threads() * 4).max(1);
        let mut cuts = vec![0usize];
        for k in 1..n_chunks {
            let from = (len * k / n_chunks).max(*cuts.last().unwrap());
            // the next blank line: "\n\n" or "\n\r\n"
            let mut i = from;
            let cut = loop {
                match b[i..].iter().position(|&c| c == b'\n') {
                    None => break len,
                    Some(j) => {
                        let e = i + j + 1;
                        if b.get(e) == Some(&b'\n') {
                            break e + 1;
                        }
                        if b.get(e) == Some(&b'\r') && b.get(e + 1) == Some(&b'\n') {
                            break e + 2;
                        }
                        i = e;
                    }
                }
            };
            if cut > *cuts.last().unwrap() && cut < len {
                cuts.push(cut);
            }
        }
        cuts.push(len);
        use rayon::prelude::*;
        let parts: Vec<io::Result<Self>> = cuts.par_windows(2).map(|w| Self::read_msp(&b[w[0]..w[1]])).collect();
        let mut entries = Vec::new();
        for p in parts {
            entries.append(&mut p?.entries);
        }
        Ok(Self { entries })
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
                "source" => e.source = v.to_string(),
                "library" => e.library = v.to_string(),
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
            if !e.source.is_empty() {
                writeln!(w, "Source: {}", clean(&e.source))?;
            }
            if !e.library.is_empty() {
                writeln!(w, "Library: {}", clean(&e.library))?;
            }
            writeln!(w, "Num Peaks: {}", e.mz.len())?;
            for (m, i) in e.peaks() {
                writeln!(w, "{m}\t{i}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    }
}

/// A record from a JSON library export (GNPS or MoNA) with the fields
/// curation needs beyond [`LibraryEntry`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SourceRecord {
    pub entry: LibraryEntry,
    /// MoNA tags (e.g. `LC-MS`, `In-Silico`, library names).
    pub tags: Vec<String>,
    /// GNPS `Library_Class`: 1 gold, 2 silver, 3 bronze, 10 challenge; 0 when
    /// not given.
    pub quality: u8,
    /// Copyright statement, when the record has one (MoNA).
    pub copyright: String,
    /// Submitter (GNPS `submit_user`; MoNA submitter name and institution).
    pub submitter: String,
    /// Accession in the record's original source when it differs from
    /// `entry.id` (MoNA `accession`, e.g. a MassBank or GNPS accession).
    pub accession: String,
    /// MoNA `pepmass`, when given next to `precursor m/z`.
    pub pepmass: Option<f64>,
}

/// `[M+H]+` style precursor type from GNPS/MoNA styles such as `M+H`,
/// `[M+H]` or `M-H2O+H`; `charge` is the absolute charge (0 or 1 for
/// singly charged) and `polarity` the sign.
pub fn normalize_adduct(s: &str, charge: u32, polarity: i8) -> String {
    let s = s.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("n/a") || s.eq_ignore_ascii_case("unknown") {
        return String::new();
    }
    if s.starts_with('[') && (s.ends_with('+') || s.ends_with('-')) {
        return s.to_string();
    }
    let core = s.trim_start_matches('[');
    let core = match core.find(']') {
        Some(i) => &core[..i],
        None => core,
    };
    let sign = match polarity {
        1 => "+",
        -1 => "-",
        _ => return format!("[{core}]"),
    };
    if charge > 1 {
        format!("[{core}]{charge}{sign}")
    } else {
        format!("[{core}]{sign}")
    }
}

fn na(s: &str) -> &str {
    let t = s.trim();
    if t.eq_ignore_ascii_case("n/a") || t.eq_ignore_ascii_case("na") || t.eq_ignore_ascii_case("null") || t == "-" {
        ""
    } else {
        t
    }
}

/// Parse one record of a GNPS library JSON export (`<library>.json` from
/// external.gnps2.org/gnpslibrary). The licence is left empty: GNPS records
/// carry none, so it is assigned per library by the caller.
pub fn parse_gnps_json(v: &json::Value) -> io::Result<SourceRecord> {
    let mut e = LibraryEntry {
        id: v.str_of("spectrum_id").to_string(),
        source: "gnps".into(),
        library: v.str_of("library_membership").to_string(),
        name: na(v.str_of("Compound_Name")).to_string(),
        smiles: na(v.str_of("Smiles")).to_string(),
        precursor_mz: v.get("Precursor_MZ").and_then(json::Value::num).filter(|m| *m > 0.0),
        exact_mass: v.get("ExactMass").and_then(json::Value::num).filter(|m| *m > 0.0),
        polarity: polarity_of(v.str_of("Ion_Mode")),
        ms_level: v.str_of("ms_level").trim().parse().unwrap_or(0),
        instrument: na(v.str_of("Instrument")).to_string(),
        ..Default::default()
    };
    if e.id.is_empty() {
        e.id = v.str_of("SpectrumID").to_string();
    }
    if e.id.is_empty() {
        return Err(bad("GNPS record without spectrum_id"));
    }
    for k in ["InChIKey_smiles", "InChIKey_inchi", "INCHI_AUX"] {
        let x = na(v.str_of(k));
        if x.len() == 27 && x.as_bytes()[14] == b'-' {
            e.inchikey = x.to_string();
            break;
        }
    }
    e.formula = [v.str_of("Formula_smiles"), v.str_of("Formula_inchi")].into_iter().map(na).find(|x| !x.is_empty()).unwrap_or("").to_string();
    let charge = v.str_of("Charge").trim().trim_start_matches(['+', '-']).parse::<u32>().unwrap_or(1);
    e.adduct = normalize_adduct(v.str_of("Adduct"), charge, e.polarity);
    let source = na(v.str_of("Ion_Source"));
    e.instrument_type = match (source.is_empty(), e.instrument.is_empty()) {
        (false, false) => format!("{source}-{}", e.instrument),
        (false, true) => source.to_string(),
        _ => e.instrument.clone(),
    };
    let (pi, dc) = (na(v.str_of("PI")), na(v.str_of("Data_Collector")));
    e.authors = if dc.is_empty() || dc == pi { pi.to_string() } else if pi.is_empty() { dc.to_string() } else { format!("{pi}; {dc}") };
    let peaks = v.str_of("peaks_json");
    if !peaks.is_empty() {
        for p in json::parse(peaks.as_bytes())?.as_array() {
            let p = p.as_array();
            if let (Some(m), Some(i)) = (p.first().and_then(json::Value::num), p.get(1).and_then(json::Value::num)) {
                e.mz.push(m);
                e.intensity.push(i as f32);
            }
        }
    }
    e.sort_peaks();
    Ok(SourceRecord {
        entry: e,
        quality: v.str_of("Library_Class").trim().parse().unwrap_or(0),
        submitter: v.str_of("submit_user").to_string(),
        ..Default::default()
    })
}

/// Parse one record of a MoNA JSON export (mona.fiehnlab.ucdavis.edu
/// downloads). The licence is the record's `license` metadata, empty when
/// it has none.
pub fn parse_mona_json(v: &json::Value) -> io::Result<SourceRecord> {
    let mut r = SourceRecord::default();
    let e = &mut r.entry;
    e.id = v.str_of("id").to_string();
    if e.id.is_empty() {
        return Err(bad("MoNA record without id"));
    }
    e.source = "mona".into();
    e.library = v.get("library").map(|l| l.str_of("library")).unwrap_or("").to_string();
    let compounds = v.get("compound").map(json::Value::as_array).unwrap_or(&[]);
    let c = compounds.iter().find(|c| c.str_of("kind") == "biological").or(compounds.first());
    let mut formula_spec = "";
    if let Some(c) = c {
        e.name = c.get("names").and_then(|n| n.as_array().first()).map(|n| n.str_of("name")).unwrap_or("").to_string();
        e.inchikey = c.str_of("inchiKey").trim().to_string();
        for m in c.get("metaData").map(json::Value::as_array).unwrap_or(&[]) {
            let val = m.str_of("value").trim();
            match m.str_of("name").to_ascii_lowercase().as_str() {
                "molecular formula" if e.formula.is_empty() => e.formula = val.to_string(),
                "smiles" if e.smiles.is_empty() => e.smiles = val.to_string(),
                "inchikey" if e.inchikey.is_empty() => e.inchikey = val.to_string(),
                "total exact mass" if e.exact_mass.is_none() => e.exact_mass = first_number(val),
                _ => {}
            }
        }
    }
    let (mut adduct, mut charge) = (String::new(), 1u32);
    for m in v.get("metaData").map(json::Value::as_array).unwrap_or(&[]) {
        let val = m.get("value").and_then(json::Value::as_str).unwrap_or("").trim();
        match m.str_of("name").to_ascii_lowercase().as_str() {
            "precursor m/z" if e.precursor_mz.is_none() => e.precursor_mz = first_number(val),
            "pepmass" => r.pepmass = first_number(val),
            "precursor type" => adduct = val.to_string(),
            "charge state" => charge = val.trim_matches(['+', '-']).parse().unwrap_or(1),
            "ionization mode" | "ion mode" => e.polarity = polarity_of(val),
            "ms level" => e.ms_level = ms_level_of(val),
            "instrument type" => e.instrument_type = val.to_string(),
            "instrument" => e.instrument = val.to_string(),
            "collision energy" => e.collision_energy = val.to_string(),
            "license" | "licence" => e.licence = val.to_string(),
            "author" | "authors" => e.authors = val.to_string(),
            "copyright" => r.copyright = val.to_string(),
            "accession" => r.accession = val.to_string(),
            "molecular formula" => formula_spec = m.str_of("value"),
            "smiles" if e.smiles.is_empty() => e.smiles = val.to_string(),
            "inchikey" if e.inchikey.is_empty() => e.inchikey = val.to_string(),
            _ => {}
        }
    }
    if e.formula.is_empty() {
        e.formula = formula_spec.trim().to_string();
    }
    e.adduct = normalize_adduct(&adduct, charge, e.polarity);
    if let Some(s) = v.get("submitter") {
        let name = format!("{} {}", s.str_of("firstName").trim(), s.str_of("lastName").trim());
        let inst = s.str_of("institution").trim();
        r.submitter = match (name.trim(), inst) {
            ("", i) => i.to_string(),
            (n, "") => n.to_string(),
            (n, i) => format!("{n} ({i})"),
        };
    }
    if e.authors.is_empty() {
        e.authors = r.submitter.clone();
    }
    r.tags = v.get("tags").map(json::Value::as_array).unwrap_or(&[]).iter().map(|t| t.str_of("text").to_string()).collect();
    for p in v.str_of("spectrum").split_whitespace() {
        let Some((m, i)) = p.split_once(':') else { continue };
        if let (Ok(m), Ok(i)) = (m.parse::<f64>(), i.parse::<f64>()) {
            e.mz.push(m);
            e.intensity.push(i as f32);
        }
    }
    e.sort_peaks();
    if r.accession == e.id {
        r.accession.clear();
    }
    Ok(r)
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
    fn parallel_msp_equals_sequential() {
        let entries: Vec<LibraryEntry> = (0..20000)
            .map(|i| LibraryEntry {
                id: format!("X{i}"),
                name: format!("n{i}"),
                precursor_mz: Some(100.0 + i as f64 * 0.01),
                polarity: if i % 3 == 0 { -1 } else { 1 },
                ms_level: 2,
                licence: "CC0".into(),
                mz: (0..30).map(|k| 50.0 + k as f64).collect(),
                intensity: (0..30).map(|k| (k * i % 97) as f32 + 1.0).collect(),
                ..Default::default()
            })
            .collect();
        let lib = Library { entries };
        let path = std::env::temp_dir().join(format!("msp-par-{}.msp", std::process::id()));
        lib.write_msp(&mut std::io::BufWriter::new(File::create(&path).unwrap())).unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > 1 << 22);
        let a = Library::read_msp(BufReader::new(File::open(&path).unwrap())).unwrap();
        let b = Library::read_msp_file(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(a.entries.len(), 20000);
        assert_eq!(a.entries, b.entries);
    }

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

    #[test]
    fn adducts() {
        assert_eq!(normalize_adduct("M+H", 1, 1), "[M+H]+");
        assert_eq!(normalize_adduct("M-H", 1, -1), "[M-H]-");
        assert_eq!(normalize_adduct("[M+H]+", 1, 1), "[M+H]+");
        assert_eq!(normalize_adduct("[M+2H]", 2, 1), "[M+2H]2+");
        assert_eq!(normalize_adduct("M+Na", 1, 0), "[M+Na]");
        assert_eq!(normalize_adduct("N/A", 1, 1), "");
    }

    #[test]
    fn gnps_json() {
        let text = br#"[{"spectrum_id": "CCMSLIB00000001547", "ms_level": "2", "library_membership": "GNPS-LIBRARY",
"peaks_json": "[[289.286377,8068.0],[95.0, 12.5]]", "submit_user": "mwang87", "Compound_Name": "3-Des-Microcystein_LR",
"Ion_Source": "LC-ESI", "Instrument": "qTof", "PI": "Gerwick", "Data_Collector": "Amina", "Adduct": "M+H",
"Precursor_MZ": "981.54", "ExactMass": "0.0", "Charge": "0", "Smiles": "N/A", "INCHI_AUX": "N/A", "Library_Class": "1",
"Ion_Mode": "Positive", "InChIKey_smiles": "IYDKWWDUBYWQGF-NNAZGLEUSA-N", "Formula_smiles": "C48H72N10O12"}]"#;
        let mut recs = Vec::new();
        json::for_each_array_element(&text[..], |b| recs.push(parse_gnps_json(&json::parse(b).unwrap()).unwrap())).unwrap();
        let r = &recs[0];
        let e = &r.entry;
        assert_eq!(e.id, "CCMSLIB00000001547");
        assert_eq!((e.source.as_str(), e.library.as_str()), ("gnps", "GNPS-LIBRARY"));
        assert_eq!(e.precursor_mz, Some(981.54));
        assert_eq!(e.exact_mass, None);
        assert_eq!((e.polarity, e.ms_level), (1, 2));
        assert_eq!(e.adduct, "[M+H]+");
        assert_eq!(e.inchikey, "IYDKWWDUBYWQGF-NNAZGLEUSA-N");
        assert_eq!(e.formula, "C48H72N10O12");
        assert_eq!(e.smiles, "");
        assert_eq!(e.instrument_type, "LC-ESI-qTof");
        assert_eq!(e.authors, "Gerwick; Amina");
        assert_eq!(e.mz, vec![95.0, 289.286377]);
        assert_eq!((r.quality, r.submitter.as_str()), (1, "mwang87"));
        assert!(e.licence.is_empty());
    }

    #[test]
    fn mona_json() {
        let text = br#"[{"compound":[{"kind":"biological","names":[{"name":"Caffeine"}],"inchiKey":"RYYVLZVUVIJVGH-UHFFFAOYSA-N",
"metaData":[{"name":"molecular formula","value":"C8H10N4O2"},{"name":"total exact mass","value":194.08038}]}],
"id":"XY000001","metaData":[{"name":"accession","value":"MSBNK-X-XY000001"},{"name":"license","value":"CC BY"},
{"name":"author","value":"A. Author"},{"name":"precursor m/z","value":"195.0877"},{"name":"precursor type","value":"[M+H]+"},
{"name":"ionization mode","value":"positive"},{"name":"ms level","value":"MS2"},{"name":"instrument type","value":"LC-ESI-QTOF"}],
"spectrum":"138.0662:100 110.0713:20.5","submitter":{"firstName":"B","lastName":"Sub","institution":"Inst"},
"tags":[{"text":"MassBank"},{"text":"LC-MS"}],"library":{"library":"MassBank"}}]"#;
        let mut recs = Vec::new();
        json::for_each_array_element(&text[..], |b| recs.push(parse_mona_json(&json::parse(b).unwrap()).unwrap())).unwrap();
        let r = &recs[0];
        let e = &r.entry;
        assert_eq!((e.id.as_str(), r.accession.as_str()), ("XY000001", "MSBNK-X-XY000001"));
        assert_eq!((e.source.as_str(), e.library.as_str()), ("mona", "MassBank"));
        assert_eq!(e.name, "Caffeine");
        assert_eq!(e.inchikey, "RYYVLZVUVIJVGH-UHFFFAOYSA-N");
        assert_eq!(e.formula, "C8H10N4O2");
        assert_eq!(e.exact_mass, Some(194.08038));
        assert_eq!(e.precursor_mz, Some(195.0877));
        assert_eq!((e.polarity, e.ms_level), (1, 2));
        assert_eq!(e.adduct, "[M+H]+");
        assert_eq!((e.licence.as_str(), e.authors.as_str()), ("CC BY", "A. Author"));
        assert_eq!(r.submitter, "B Sub (Inst)");
        assert_eq!(r.tags, vec!["MassBank", "LC-MS"]);
        assert_eq!(e.mz, vec![110.0713, 138.0662]);
    }

    #[test]
    fn msp_source_fields_round_trip() {
        let mut e = parse_massbank_record(RECORD).unwrap();
        e.source = "gnps".into();
        e.library = "GNPS-LIBRARY".into();
        let lib = Library { entries: vec![e] };
        let mut buf = Vec::new();
        lib.write_msp(&mut buf).unwrap();
        assert_eq!(Library::read_msp(&buf[..]).unwrap().entries, lib.entries);
    }
}
