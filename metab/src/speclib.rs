//! A spectral library prepared for identity search, as one flat binary
//! file (`.mslib`) that is memory-mapped.
//!
//! Identity search compares a query only with the library spectra whose
//! precursor m/z is within a few ppm, so it needs no fragment index: the
//! spectra sorted by precursor m/z, with their peaks cleaned and weighted
//! ahead of time, are enough. A binary search finds the precursor window
//! and each candidate is merged with the query. Opening a file costs
//! milliseconds whatever the library size, and only the pages of the
//! candidates are read.
//!
//! Scores are identical to identity search with [`FlashIndex`]: the same
//! cleaning, weighting and halving of intensities, the same merge and the
//! same order of summation, and the decoys are made by
//! [`make_decoys`] from the same spectra in the same order.
//!
//! # File layout
//!
//! All numbers little-endian. 8 bytes of magic `MSLIB001`, a `u64` header
//! length, then the header: ASCII lines `key value`, among them one line
//! `section <name> <offset> <bytes>` per data section. Sections start at
//! multiples of 64 bytes. For each polarity `p` (`pos`, `neg`) present:
//!
//! | section | type | content |
//! |---|---|---|
//! | `p.precursor` | f64 | precursor m/z of each spectrum, ascending; targets and decoys together |
//! | `p.ids` | u32 | spectrum number: `k < n_targets` is target `k`, `n_targets + k` its decoy |
//! | `p.start` | u64 | peaks of position `i`: `start[i]..start[i + 1]` |
//! | `p.mz` | f32 | peak m/z |
//! | `p.int` | f32 | peak intensity, cleaned, weighted (when `weighted`) and halved |
//! | `p.entry` | u32 | library entry of target `k` |
//!
//! and once, for every library entry: `meta.precursor` (f64, NaN when
//! unknown), `meta.offsets` (u64, `n_entries * N_FIELDS + 1` offsets into
//! `meta.strings`) and `meta.strings` (UTF-8, the fields of [`Meta`] in
//! order).
//!
//! The header records the parameters that shape the content (cleaning,
//! weighting, decoy method and seed); [`SpecLib::check`] refuses search
//! parameters that disagree.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::annotate::{AnnotateParams, EntryMeta, LibraryIndex, Meta, QueryHits, SpectrumSearch};
use crate::decoy::{compound_ids, compound_key, make_decoys, DecoyMethod};
use crate::entropy::{FlashIndex, Hit, Peaks, Scratch, SearchMode};
use crate::library::{Library, LibraryEntry};

const MAGIC: &[u8; 8] = b"MSLIB001";
const ALIGN: usize = 64;
/// String fields per entry: id, name, adduct, formula, InChIKey, instrument
/// type, licence, source, library.
pub const N_FIELDS: usize = 9;

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// Bytes of a library: a memory-mapped file or an owned buffer (u64 words,
/// so 8-byte aligned).
enum Bytes {
    Mapped(memmap2::Mmap),
    Owned(Vec<u64>, usize),
}

impl Bytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            Bytes::Mapped(m) => m,
            Bytes::Owned(v, n) => &bytemuck::cast_slice(v)[..*n],
        }
    }
}

/// Parameters that shape a library file.
#[derive(Debug, Clone, PartialEq)]
pub struct BuildParams {
    pub weighted: bool,
    pub precursor_removal_da: f64,
    pub noise: f32,
    pub min_diff_da: f64,
    pub decoys: Option<DecoyMethod>,
    pub decoy_seed: u64,
}

impl BuildParams {
    pub fn of(p: &AnnotateParams) -> Self {
        Self {
            weighted: p.weighted,
            precursor_removal_da: p.precursor_removal_da,
            noise: p.noise,
            min_diff_da: p.min_diff_da,
            decoys: p.decoys,
            decoy_seed: p.decoy_seed,
        }
    }
}

/// Byte range of a section.
#[derive(Debug, Clone, Copy, Default)]
struct Sec {
    off: usize,
    len: usize,
}

/// One polarity of a library.
#[derive(Debug, Clone, Copy, Default)]
struct PartSecs {
    n_targets: usize,
    precursor: Sec,
    ids: Sec,
    start: Sec,
    mz: Sec,
    int: Sec,
    entry: Sec,
}

/// A library prepared for identity search; see the module documentation.
pub struct SpecLib {
    bytes: Bytes,
    pub params: BuildParams,
    /// Free-form description of the source (header `source`).
    pub source: String,
    n_entries: usize,
    meta_precursor: Sec,
    meta_offsets: Sec,
    meta_strings: Sec,
    parts: Vec<(i8, PartSecs)>,
}

/// Writer of the sections of a library into a buffer.
struct Builder {
    buf: Vec<u8>,
    secs: Vec<(String, Sec)>,
}

impl Builder {
    fn push<T: bytemuck::Pod>(&mut self, name: &str, data: &[T]) {
        while !self.buf.len().is_multiple_of(ALIGN) {
            self.buf.push(0);
        }
        let off = self.buf.len();
        self.buf.extend_from_slice(bytemuck::cast_slice(data));
        self.secs.push((name.to_string(), Sec { off, len: self.buf.len() - off }));
    }
}

/// Cleaned target spectra of one polarity: (library entry, precursor, peaks).
fn targets(library: &Library, polarity: i8, p: &AnnotateParams, keep: &(dyn Fn(usize) -> bool + Sync)) -> Vec<(usize, f64, Peaks)> {
    library
        .entries
        .par_iter()
        .enumerate()
        .filter(|(i, e)| e.polarity == polarity && e.ms_level != 1 && keep(*i))
        .filter_map(|(i, e)| {
            let prec = e.precursor_mz?;
            let peaks = p.clean(prec, e.peaks());
            (!peaks.is_empty()).then_some((i, prec, peaks))
        })
        .collect()
}

fn fields(e: &LibraryEntry) -> [&str; N_FIELDS] {
    [
        &e.id,
        &e.name,
        &e.adduct,
        &e.formula,
        &e.inchikey,
        &e.instrument_type,
        &e.licence,
        &e.source,
        &e.library,
    ]
}

impl SpecLib {
    /// Prepare `library` for identity search with the cleaning, weighting
    /// and decoys of `p`, keeping the entries that `keep` accepts. The
    /// spectra of each polarity are the same, in the same order, as
    /// [`crate::annotate::LibraryIndex::with_entries`] indexes.
    pub fn build(library: &Library, p: &AnnotateParams, source: &str, keep: impl Fn(usize) -> bool + Sync) -> Self {
        let mut b = Builder { buf: Vec::new(), secs: Vec::new() };
        let mut parts: Vec<(i8, usize)> = Vec::new();
        for (pol, tag) in [(1i8, "pos"), (-1i8, "neg")] {
            let t = targets(library, pol, p, &keep);
            if t.is_empty() {
                continue;
            }
            let entries: Vec<u32> = t.iter().map(|x| x.0 as u32).collect();
            let mut spectra: Vec<(f64, Peaks)> = t.into_iter().map(|x| (x.1, x.2)).collect();
            let n_targets = spectra.len();
            if let Some(method) = p.decoys {
                let keys: Vec<String> = entries
                    .iter()
                    .map(|&i| compound_key(&library.entries[i as usize].inchikey, &library.entries[i as usize].name))
                    .collect();
                let comp = compound_ids(keys.iter().map(|s| s.as_str()));
                let dec = make_decoys(&spectra, &comp, &p.decoy_params(method, pol));
                spectra.extend(dec);
            }
            // as FlashIndex::build: stable sort by precursor
            let mut order: Vec<u32> = (0..spectra.len() as u32).collect();
            order.sort_by(|&a, &b| spectra[a as usize].0.total_cmp(&spectra[b as usize].0));
            let prepared: Vec<Peaks> = order
                .par_iter()
                .map(|&i| FlashIndex::prepare(&spectra[i as usize].1, p.weighted))
                .collect();
            let mut start: Vec<u64> = Vec::with_capacity(order.len() + 1);
            start.push(0);
            for q in &prepared {
                start.push(start.last().unwrap() + q.len() as u64);
            }
            let mz: Vec<f32> = prepared.iter().flat_map(|q| q.iter().map(|x| x.0)).collect();
            let int: Vec<f32> = prepared.iter().flat_map(|q| q.iter().map(|x| x.1)).collect();
            let precursor: Vec<f64> = order.iter().map(|&i| spectra[i as usize].0).collect();
            b.push(&format!("{tag}.precursor"), &precursor);
            b.push(&format!("{tag}.ids"), &order);
            b.push(&format!("{tag}.start"), &start);
            b.push(&format!("{tag}.mz"), &mz);
            b.push(&format!("{tag}.int"), &int);
            b.push(&format!("{tag}.entry"), &entries);
            parts.push((pol, n_targets));
        }
        // metadata of all entries
        let n = library.entries.len();
        let prec: Vec<f64> = library.entries.iter().map(|e| e.precursor_mz.unwrap_or(f64::NAN)).collect();
        let mut offsets: Vec<u64> = Vec::with_capacity(n * N_FIELDS + 1);
        let mut strings: Vec<u8> = Vec::new();
        offsets.push(0);
        for e in &library.entries {
            for f in fields(e) {
                strings.extend_from_slice(f.as_bytes());
                offsets.push(strings.len() as u64);
            }
        }
        b.push("meta.precursor", &prec);
        b.push("meta.offsets", &offsets);
        b.push("meta.strings", &strings);

        let params = BuildParams::of(p);
        // the header goes in front: shift section offsets by its padded
        // size, which depends on the offsets' digits (a fixed point)
        let mut head_len = pad(16 + header_text(&params, source, n, &parts, &b.secs, 0).len());
        let header = loop {
            let h = header_text(&params, source, n, &parts, &b.secs, head_len);
            let need = pad(16 + h.len());
            if need == head_len {
                break h;
            }
            head_len = need;
        };
        let mut bytes: Vec<u8> = Vec::with_capacity(head_len + b.buf.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        assert!(bytes.len() <= head_len);
        bytes.resize(head_len, 0);
        bytes.extend_from_slice(&b.buf);
        let n_bytes = bytes.len();
        let mut words = vec![0u64; n_bytes.div_ceil(8)];
        bytemuck::cast_slice_mut::<u64, u8>(&mut words)[..n_bytes].copy_from_slice(&bytes);
        drop(bytes);
        Self::parse(Bytes::Owned(words, n_bytes)).expect("library built in memory parses")
    }

    /// Write the library to a file.
    pub fn write(&self, path: &Path) -> io::Result<()> {
        let mut f = io::BufWriter::new(File::create(path)?);
        f.write_all(self.bytes.as_slice())?;
        f.flush()
    }

    /// Memory-map a library file.
    pub fn open(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        // SAFETY: the file is opened read-only; it must not be truncated
        // while mapped (as with any mapped file).
        let m = unsafe { memmap2::Mmap::map(&f)? };
        Self::parse(Bytes::Mapped(m)).map_err(|e| bad(format!("{}: {e}", path.display())))
    }

    /// Whether `path` looks like a library file (by its magic).
    pub fn is_speclib(path: &Path) -> bool {
        let mut m = [0u8; 8];
        File::open(path).and_then(|mut f| io::Read::read_exact(&mut f, &mut m)).is_ok() && &m == MAGIC
    }

    fn parse(bytes: Bytes) -> io::Result<Self> {
        let b = bytes.as_slice();
        if b.len() < 16 || &b[..8] != MAGIC {
            return Err(bad("not a massmetab spectral library (bad magic)"));
        }
        let hl = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let head = std::str::from_utf8(b.get(16..16 + hl).ok_or_else(|| bad("truncated header"))?).map_err(|_| bad("header not UTF-8"))?;
        let mut kv: std::collections::HashMap<&str, &str> = Default::default();
        let mut secs: std::collections::HashMap<&str, Sec> = Default::default();
        let mut n_targets: std::collections::HashMap<&str, usize> = Default::default();
        for line in head.lines() {
            let (k, v) = line.split_once(' ').unwrap_or((line, ""));
            match k {
                "section" => {
                    let w: Vec<&str> = v.split(' ').collect();
                    if w.len() != 3 {
                        return Err(bad(format!("bad section line: {line}")));
                    }
                    let off: usize = w[1].parse().map_err(|_| bad("bad section offset"))?;
                    let len: usize = w[2].parse().map_err(|_| bad("bad section length"))?;
                    if !off.is_multiple_of(8) || off + len > b.len() {
                        return Err(bad(format!("section {} out of range", w[0])));
                    }
                    secs.insert(w[0], Sec { off, len });
                }
                "targets" => {
                    let (t, n) = v.split_once(' ').ok_or_else(|| bad("bad targets line"))?;
                    n_targets.insert(t, n.parse().map_err(|_| bad("bad target count"))?);
                }
                _ => {
                    kv.insert(k, v);
                }
            }
        }
        let get = |k: &str| kv.get(k).copied().ok_or_else(|| bad(format!("header lacks {k}")));
        let num = |k: &str| -> io::Result<f64> { get(k)?.parse().map_err(|_| bad(format!("bad {k}"))) };
        let decoys = match get("decoys")? {
            "none" => None,
            d => Some(DecoyMethod::parse(d).ok_or_else(|| bad(format!("unknown decoy method {d}")))?),
        };
        let params = BuildParams {
            weighted: get("weighted")? == "true",
            precursor_removal_da: num("precursor_removal_da")?,
            noise: num("noise")? as f32,
            min_diff_da: num("min_diff_da")?,
            decoys,
            decoy_seed: get("decoy_seed")?.parse().map_err(|_| bad("bad decoy_seed"))?,
        };
        let sec = |name: &str| secs.get(name).copied().ok_or_else(|| bad(format!("missing section {name}")));
        let mut parts = Vec::new();
        for (pol, tag) in [(1i8, "pos"), (-1i8, "neg")] {
            let Some(&nt) = n_targets.get(tag) else { continue };
            parts.push((
                pol,
                PartSecs {
                    n_targets: nt,
                    precursor: sec(&format!("{tag}.precursor"))?,
                    ids: sec(&format!("{tag}.ids"))?,
                    start: sec(&format!("{tag}.start"))?,
                    mz: sec(&format!("{tag}.mz"))?,
                    int: sec(&format!("{tag}.int"))?,
                    entry: sec(&format!("{tag}.entry"))?,
                },
            ));
        }
        let lib = Self {
            params,
            source: get("source").unwrap_or("").to_string(),
            n_entries: get("entries")?.parse().map_err(|_| bad("bad entries"))?,
            meta_precursor: sec("meta.precursor")?,
            meta_offsets: sec("meta.offsets")?,
            meta_strings: sec("meta.strings")?,
            parts,
            bytes,
        };
        // consistency of section sizes
        if lib.f64s(lib.meta_precursor).len() != lib.n_entries || lib.u64s(lib.meta_offsets).len() != lib.n_entries * N_FIELDS + 1 {
            return Err(bad("metadata sections do not match the entry count"));
        }
        for &(_, ps) in &lib.parts {
            let n = lib.f64s(ps.precursor).len();
            let start = lib.u64s(ps.start);
            if lib.u32s(ps.ids).len() != n || start.len() != n + 1 || lib.u32s(ps.entry).len() != ps.n_targets {
                return Err(bad("spectrum sections do not match"));
            }
            let np = *start.last().unwrap() as usize;
            if lib.f32s(ps.mz).len() != np || lib.f32s(ps.int).len() != np {
                return Err(bad("peak sections do not match"));
            }
        }
        Ok(lib)
    }

    fn raw(&self, s: Sec) -> &[u8] {
        &self.bytes.as_slice()[s.off..s.off + s.len]
    }
    fn f64s(&self, s: Sec) -> &[f64] {
        bytemuck::cast_slice(self.raw(s))
    }
    fn f32s(&self, s: Sec) -> &[f32] {
        bytemuck::cast_slice(self.raw(s))
    }
    fn u64s(&self, s: Sec) -> &[u64] {
        bytemuck::cast_slice(self.raw(s))
    }
    fn u32s(&self, s: Sec) -> &[u32] {
        bytemuck::cast_slice(self.raw(s))
    }

    /// Size in bytes.
    pub fn n_bytes(&self) -> usize {
        self.bytes.as_slice().len()
    }

    pub fn n_entries(&self) -> usize {
        self.n_entries
    }

    /// Polarities present.
    pub fn polarities(&self) -> Vec<i8> {
        self.parts.iter().map(|x| x.0).collect()
    }

    /// Error unless `p` asks for the cleaning, weighting and decoys the
    /// library was built with.
    pub fn check(&self, p: &AnnotateParams) -> Result<(), String> {
        let want = BuildParams::of(p);
        let have = &self.params;
        let mut diff = Vec::new();
        if want.weighted != have.weighted {
            diff.push(format!("weighted {} (library {})", want.weighted, have.weighted));
        }
        if want.decoys != have.decoys {
            let l = |d: Option<DecoyMethod>| d.map_or("none", |d| d.label());
            diff.push(format!("decoys {} (library {})", l(want.decoys), l(have.decoys)));
        } else if want.decoys.is_some() && want.decoy_seed != have.decoy_seed {
            diff.push(format!("decoy seed {} (library {})", want.decoy_seed, have.decoy_seed));
        }
        if want.precursor_removal_da != have.precursor_removal_da || want.noise != have.noise || want.min_diff_da != have.min_diff_da {
            diff.push("spectrum cleaning differs".into());
        }
        if diff.is_empty() {
            Ok(())
        } else {
            Err(format!("search parameters do not match the library file: {}", diff.join("; ")))
        }
    }

    /// The identity searcher of one polarity, for all targets or those that
    /// `keep` accepts (by library entry; a target's decoy goes with it).
    pub fn part(&self, polarity: i8, keep: Option<&(dyn Fn(usize) -> bool + Sync)>) -> Option<Part<'_>> {
        let &(pol, ps) = self.parts.iter().find(|x| x.0 == polarity)?;
        let entry = self.u32s(ps.entry);
        let allowed = keep.map(|k| entry.par_iter().map(|&e| k(e as usize)).collect());
        Some(Part {
            lib: self,
            polarity: pol,
            n_targets: ps.n_targets,
            precursor: self.f64s(ps.precursor),
            ids: self.u32s(ps.ids),
            start: self.u64s(ps.start),
            mz: self.f32s(ps.mz),
            int: self.f32s(ps.int),
            entry,
            allowed,
        })
    }
}

fn pad(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

fn header_text(params: &BuildParams, source: &str, n: usize, parts: &[(i8, usize)], secs: &[(String, Sec)], shift: usize) -> String {
    let mut h = String::new();
    let clean = |s: &str| s.replace(['\n', '\r'], " ");
    h.push_str("format massmetab-speclib 1\n");
    h.push_str(&format!("source {}\n", clean(source)));
    h.push_str(&format!("entries {n}\n"));
    h.push_str(&format!("weighted {}\n", params.weighted));
    h.push_str(&format!("precursor_removal_da {}\n", params.precursor_removal_da));
    h.push_str(&format!("noise {}\n", params.noise));
    h.push_str(&format!("min_diff_da {}\n", params.min_diff_da));
    h.push_str(&format!("decoys {}\n", params.decoys.map_or("none", |d| d.label())));
    h.push_str(&format!("decoy_seed {}\n", params.decoy_seed));
    for &(pol, nt) in parts {
        h.push_str(&format!("targets {} {nt}\n", if pol > 0 { "pos" } else { "neg" }));
    }
    for (name, s) in secs {
        h.push_str(&format!("section {name} {} {}\n", s.off + shift, s.len));
    }
    h
}

/// A subset of library entries by source, sub-library and licence.
#[derive(Debug, Clone, Default)]
pub struct LibFilter {
    /// Keep only these sources (`massbank`, `gnps`, `mona`; empty: all).
    pub sources: Vec<String>,
    /// Keep only these sub-libraries (empty: all).
    pub libraries: Vec<String>,
    /// Drop these sub-libraries.
    pub exclude_libraries: Vec<String>,
    /// Drop share-alike (CC BY-SA) spectra.
    pub no_share_alike: bool,
}

impl LibFilter {
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty() && self.libraries.is_empty() && self.exclude_libraries.is_empty() && !self.no_share_alike
    }

    /// Whether an entry passes. An entry without a source field counts as
    /// `massbank` when its accession starts with `MSBNK-`. Names compare
    /// case-insensitively.
    pub fn keep(&self, m: &Meta) -> bool {
        let src = if !m.source.is_empty() {
            m.source
        } else if m.id.starts_with("MSBNK-") {
            "massbank"
        } else {
            ""
        };
        let has = |v: &[String], x: &str| v.iter().any(|s| s.eq_ignore_ascii_case(x));
        (self.sources.is_empty() || has(&self.sources, src))
            && (self.libraries.is_empty() || has(&self.libraries, m.library))
            && !has(&self.exclude_libraries, m.library)
            && !(self.no_share_alike && crate::library::classify_licence(m.licence) == crate::library::LicenceClass::ShareAlike)
    }
}

impl EntryMeta for SpecLib {
    fn meta(&self, entry: usize) -> Meta<'_> {
        let off = self.u64s(self.meta_offsets);
        let strings = self.raw(self.meta_strings);
        let f = |k: usize| {
            let a = off[entry * N_FIELDS + k] as usize;
            let b = off[entry * N_FIELDS + k + 1] as usize;
            std::str::from_utf8(&strings[a..b]).unwrap_or("")
        };
        let p = self.f64s(self.meta_precursor)[entry];
        Meta {
            id: f(0),
            name: f(1),
            adduct: f(2),
            formula: f(3),
            inchikey: f(4),
            instrument_type: f(5),
            licence: f(6),
            source: f(7),
            library: f(8),
            precursor_mz: (!p.is_nan()).then_some(p),
        }
    }
}

/// Identity search over one polarity of a [`SpecLib`].
pub struct Part<'a> {
    lib: &'a SpecLib,
    pub polarity: i8,
    pub n_targets: usize,
    precursor: &'a [f64],
    ids: &'a [u32],
    start: &'a [u64],
    mz: &'a [f32],
    int: &'a [f32],
    entry: &'a [u32],
    /// Per target: searched or not (`None`: all).
    allowed: Option<Vec<bool>>,
}

#[inline]
fn xlog2x(x: f32) -> f32 {
    x * x.log2()
}

impl Part<'_> {
    /// Spectra (targets and decoys).
    pub fn len(&self) -> usize {
        self.precursor.len()
    }

    pub fn is_empty(&self) -> bool {
        self.precursor.is_empty()
    }

    pub fn n_peaks(&self) -> usize {
        self.mz.len()
    }

    /// Targets searched (after `keep`).
    pub fn n_searched(&self) -> usize {
        self.allowed.as_ref().map_or(self.n_targets, |a| a.iter().filter(|&&x| x).count())
    }

    fn searched(&self, spectrum: usize) -> bool {
        match &self.allowed {
            None => true,
            Some(a) => a[if spectrum >= self.n_targets { spectrum - self.n_targets } else { spectrum }],
        }
    }

    /// Hits of a cleaned query against the spectra with precursor in
    /// `lo..=hi`: (similarity, matched peaks) of every spectrum with a
    /// matched peak, as `Hit`s (spectrum numbers as in `p.ids`), best first
    /// (ties by spectrum number), with similarity >= `min_similarity`.
    pub fn identity_hits(&self, lo: f64, hi: f64, peaks: &[(f32, f32)], tol: f32, min_similarity: f32) -> Vec<Hit> {
        let a = self.precursor.partition_point(|&m| m < lo);
        let b = self.precursor.partition_point(|&m| m <= hi);
        if a >= b || peaks.is_empty() {
            return Vec::new();
        }
        let q = FlashIndex::prepare(peaks, self.lib.params.weighted);
        let qx: Vec<f32> = q.iter().map(|x| xlog2x(x.1)).collect();
        let mut out = Vec::new();
        for pos in a..b {
            let spectrum = self.ids[pos] as usize;
            if !self.searched(spectrum) {
                continue;
            }
            let r = self.start[pos] as usize..self.start[pos + 1] as usize;
            let (lm, li) = (&self.mz[r.clone()], &self.int[r]);
            let mut j = 0;
            let mut score = 0f32;
            let mut matched = 0u16;
            for (k, &(m, i)) in q.iter().enumerate() {
                let lo = m - tol;
                while j < lm.len() && lm[j] < lo {
                    j += 1;
                }
                if j == lm.len() {
                    break;
                }
                if lm[j] <= m + tol {
                    score += xlog2x(i + li[j]) - xlog2x(li[j]) - qx[k];
                    matched = matched.saturating_add(1);
                    j += 1;
                }
            }
            if matched > 0 && score >= min_similarity {
                out.push(Hit { spectrum, similarity: score, matched });
            }
        }
        out.sort_by(|a, b| b.similarity.total_cmp(&a.similarity).then(a.spectrum.cmp(&b.spectrum)));
        out
    }

    /// A Flash index over the same spectra (targets searched and their
    /// decoys), for open, neutral-loss and hybrid search.
    pub fn flash(&self) -> FlashIndex {
        let spectra: Vec<(f64, Peaks)> = (0..self.len())
            .into_par_iter()
            .map(|pos| {
                let r = self.start[pos] as usize..self.start[pos + 1] as usize;
                let p: Peaks = self.mz[r.clone()].iter().copied().zip(self.int[r].iter().copied()).collect();
                (self.precursor[pos], p)
            })
            .collect();
        // back to spectrum-number order, and drop spectra not searched by
        // giving them no peaks
        let mut by_id: Vec<(f64, Peaks)> = vec![(0.0, Vec::new()); self.len()];
        for (pos, s) in spectra.into_iter().enumerate() {
            let id = self.ids[pos] as usize;
            by_id[id] = if self.searched(id) { s } else { (s.0, Vec::new()) };
        }
        FlashIndex::build_prepared(&by_id, self.lib.params.weighted)
    }

    /// As [`Part::flash`], wrapped as a [`LibraryIndex`].
    pub fn library_index(&self) -> LibraryIndex {
        LibraryIndex {
            index: self.flash(),
            polarity: self.polarity,
            entries: self.entry.iter().map(|&e| e as usize).collect(),
            n_targets: self.n_targets,
            decoys: self.lib.params.decoys,
        }
    }
}

impl SpectrumSearch for Part<'_> {
    fn polarity(&self) -> i8 {
        self.polarity
    }

    fn has_decoys(&self) -> bool {
        self.lib.params.decoys.is_some()
    }

    fn entry(&self, spectrum: usize) -> usize {
        self.entry[spectrum] as usize
    }

    fn search(&self, precursor_mz: f64, peaks: &[(f32, f32)], p: &AnnotateParams, _s: &mut Scratch) -> QueryHits {
        let mut out = QueryHits::default();
        if peaks.is_empty() {
            return out;
        }
        debug_assert_eq!(p.mode, SearchMode::Identity);
        let tol = precursor_mz * p.precursor_ppm * 1e-6;
        for h in self.identity_hits(precursor_mz - tol, precursor_mz + tol, peaks, p.ms2_da, p.min_similarity) {
            if h.matched < p.min_matched_peaks {
                continue;
            }
            if h.spectrum >= self.n_targets {
                if out.decoy.is_none() {
                    out.decoy = Some(h);
                }
            } else {
                out.targets.push(h);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoy::SplitMix64;

    fn library(n: usize, seed: u64) -> Library {
        let mut rng = SplitMix64::new(seed);
        let mut entries = Vec::new();
        for i in 0..n {
            // precursors on a coarse grid so windows hold several spectra
            let prec = 150.0 + (rng.below(40) as f64) * 7.0 + (rng.below(5) as f64) * 1e-4;
            let k = 3 + rng.below(25);
            let mut mz: Vec<f64> = (0..k).map(|_| 50.0 + rng.below(((prec - 52.0) * 20.0) as usize) as f64 * 0.05 + 0.0013 * rng.below(3) as f64).collect();
            mz.sort_by(f64::total_cmp);
            let intensity = (0..k).map(|_| 1.0 + rng.below(1000) as f32).collect();
            entries.push(LibraryEntry {
                id: format!("L{i}"),
                name: format!("compound {}", i / 3),
                inchikey: format!("{:014}-XXXXXXXXXX-N", i / 3),
                precursor_mz: Some(prec),
                polarity: if rng.below(4) == 0 { -1 } else { 1 },
                ms_level: 2,
                licence: "CC0".into(),
                mz,
                intensity,
                ..Default::default()
            });
        }
        Library { entries }
    }

    #[test]
    fn identity_search_equals_flash() {
        let lib = library(600, 7);
        for decoys in [None, Some(DecoyMethod::Naive), Some(DecoyMethod::Spectrum), Some(DecoyMethod::Mirror)] {
            for weighted in [true, false] {
                let p = AnnotateParams {
                    decoys,
                    weighted,
                    min_similarity: 0.0,
                    ..Default::default()
                };
                let sl = SpecLib::build(&lib, &p, "test", |_| true);
                // round trip through a file
                let path = std::env::temp_dir().join(format!("speclib-test-{}-{weighted}-{:?}.mslib", std::process::id(), decoys));
                sl.write(&path).unwrap();
                let sl = SpecLib::open(&path).unwrap();
                std::fs::remove_file(&path).ok();
                assert!(sl.check(&p).is_ok());
                assert_eq!(sl.meta(5).id, "L5");
                let mut s = Scratch::default();
                for pol in [1i8, -1] {
                    let flash = crate::annotate::LibraryIndex::new(&lib, pol, &p);
                    let part = sl.part(pol, None).unwrap();
                    assert_eq!(part.n_targets, flash.n_targets);
                    assert_eq!(part.len(), flash.index.len());
                    let mut n_hits = 0;
                    for e in lib.entries.iter().filter(|e| e.polarity == pol).take(80) {
                        let prec = e.precursor_mz.unwrap();
                        let q = p.clean(prec, e.peaks().map(|(m, i)| (m + 0.004, i)));
                        let a = flash.search(prec, &q, &p, &mut s);
                        let b = SpectrumSearch::search(&part, prec, &q, &p, &mut s);
                        assert_eq!(a.targets, b.targets, "{decoys:?} {weighted}");
                        assert_eq!(a.decoy, b.decoy, "{decoys:?} {weighted}");
                        n_hits += a.targets.len();
                        for h in &a.targets {
                            assert_eq!(flash.entries[h.spectrum], SpectrumSearch::entry(&part, h.spectrum));
                        }
                    }
                    assert!(n_hits > 80, "{n_hits}");
                    // Flash rebuilt from the file scores open search the same
                    let rebuilt = part.library_index();
                    let e = lib.entries.iter().find(|e| e.polarity == pol).unwrap();
                    let prec = e.precursor_mz.unwrap();
                    let q = p.clean(prec, e.peaks());
                    let op = AnnotateParams { mode: SearchMode::Open, ..p.clone() };
                    let a = flash.search(prec, &q, &op, &mut s);
                    let b = rebuilt.search(prec, &q, &op, &mut s);
                    assert_eq!(a.targets, b.targets);
                }
            }
        }
    }

    #[test]
    fn keep_filters_targets_and_their_decoys() {
        let lib = library(300, 11);
        let p = AnnotateParams {
            decoys: Some(DecoyMethod::Naive),
            min_similarity: 0.0,
            ..Default::default()
        };
        let sl = SpecLib::build(&lib, &p, "test", |_| true);
        let keep = |e: usize| e.is_multiple_of(2);
        let part = sl.part(1, Some(&keep)).unwrap();
        let flash = crate::annotate::LibraryIndex::with_entries(&lib, 1, &p, keep);
        assert_eq!(part.n_searched(), flash.n_targets);
        let mut s = Scratch::default();
        for e in lib.entries.iter().filter(|e| e.polarity == 1).take(60) {
            let prec = e.precursor_mz.unwrap();
            let q = p.clean(prec, e.peaks());
            let a = flash.search(prec, &q, &p, &mut s);
            let b = SpectrumSearch::search(&part, prec, &q, &p, &mut s);
            let ea: Vec<(usize, f32)> = a.targets.iter().map(|h| (flash.entries[h.spectrum], h.similarity)).collect();
            let eb: Vec<(usize, f32)> = b.targets.iter().map(|h| (SpectrumSearch::entry(&part, h.spectrum), h.similarity)).collect();
            assert_eq!(ea, eb);
            assert!(eb.iter().all(|x| x.0 % 2 == 0));
        }
    }

    #[test]
    fn check_rejects_other_parameters() {
        let lib = library(50, 3);
        let p = AnnotateParams { decoys: Some(DecoyMethod::Naive), ..Default::default() };
        let sl = SpecLib::build(&lib, &p, "test", |_| true);
        assert!(sl.check(&AnnotateParams { decoys: None, ..p.clone() }).is_err());
        assert!(sl.check(&AnnotateParams { weighted: false, ..p.clone() }).is_err());
        assert!(sl.check(&AnnotateParams { decoy_seed: 1, ..p.clone() }).is_err());
        assert!(sl.check(&AnnotateParams { precursor_ppm: 5.0, ms2_da: 0.01, top: 1, ..p.clone() }).is_ok());
    }
}
