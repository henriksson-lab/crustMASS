//! Combine the curated MassBank library with the commercially usable parts of
//! GNPS and MoNA into one open MS2 library, dropping cross-source duplicates
//! (see LIBRARIES.md).
//!
//! Usage:
//!   unzip -p MoNA-export-LC-MS-MS_Spectra-json.zip |
//!     cargo run --release -p massrust-metab --example curate_open -- \
//!       massbank-curated.msp gnps/json - open-curated.msp CURATION-open.md "labels"
//!
//! Arguments: the curated MassBank MSP (from `curate_massbank`), a directory
//! of GNPS per-library JSON files (`<LIBRARY>.json` from
//! external.gnps2.org/gnpslibrary), a MoNA JSON export (a file, or `-` for
//! stdin), the output MSP, the report, and an optional free-text line naming
//! the input versions for the report.
//!
//! Licences:
//! - MassBank: the record's `LICENSE` (already curated).
//! - GNPS: records carry no licence. The GNPS documentation states that
//!   reference spectra contributed directly to GNPS are CC0 by default and
//!   that imported third-party libraries must be checked by the user. So
//!   libraries of type GNPS in the external.gnps2.org list are CC0, except
//!   those in `GNPS_EXCLUDED`; IMPORT and propagated libraries are not read.
//! - MoNA: the record's `license` metadata when present. Otherwise the MoNA
//!   default ("The content of the MoNA database is licensed under CC BY 4.0
//!   by default", mona.fiehnlab.ucdavis.edu/documentation/license) for
//!   libraries submitted by their producers; records with only a copyright
//!   statement, and libraries that MoNA re-hosts from third parties
//!   (`MONA_THIRD_PARTY`), are unclear and dropped.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use massrust_metab::json;
use massrust_metab::library::{classify_licence, parse_gnps_json, parse_mona_json, Library, LibraryEntry, SourceRecord};
use rayon::prelude::*;

/// GNPS-type libraries that are not taken, with the reason.
const GNPS_EXCLUDED: &[(&str, &str)] = &[
    ("GNPS-NIST14-MATCHES", "annotations transferred from NIST14 (commercial library)"),
    ("DEREPLICATOR_IDENTIFIED_LIBRARY", "in-silico annotations (Dereplicator), not reference standards"),
    ("GNPS-N-ACYL-LIPIDS-MASSQL", "MassQL-derived candidate annotations, not reference standards"),
];

/// GNPS IMPORT, propagated and aggregated libraries (never downloaded by the
/// recipe; listed so that they are refused if present).
const GNPS_NOT_DIRECT: &[&str] = &[
    "BMDMS-NP",
    "MASSBANK",
    "MASSBANKEU",
    "MONA",
    "RESPECT",
    "HMDB",
    "CASMI",
    "SUMNER",
    "BIRMINGHAM-UHPLC-MS-POS",
    "BIRMINGHAM-UHPLC-MS-NEG",
    "ALL_GNPS",
    "ALL_GNPS_NO_PROPOGATED",
];

/// MoNA libraries that are re-hosted from third parties (or from GNPS and
/// MassBank, which are taken from their origin): the MoNA default licence
/// does not apply to them.
const MONA_THIRD_PARTY: &[(&str, &str)] = &[
    ("MassBank", "MassBank re-host (taken from MassBank-data)"),
    ("GNPS", "GNPS re-host (taken from GNPS)"),
    ("HMDB", "HMDB re-host (HMDB terms: non-commercial without permission)"),
    ("BMDMS-NP", "BMDMS-NP re-host by a third party, licence not stated"),
    ("ReSpect", "ReSpect re-host, copyright RIKEN, licence not stated"),
];

const MONA_DEFAULT: &str = "CC BY 4.0";
const GNPS_DEFAULT: &str = "CC0 1.0";

type Counts = BTreeMap<String, usize>;

fn bump(m: &mut Counts, k: &str) {
    *m.entry(k.to_string()).or_default() += 1;
}

fn table(w: &mut impl Write, title: &str, head: &str, m: &Counts, top: usize) -> io::Result<()> {
    let mut v: Vec<(&String, &usize)> = m.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    writeln!(w, "\n## {title}\n\n| {head} | records |\n|---|---:|")?;
    let n = v.len();
    for (k, c) in v.iter().take(if top == 0 { n } else { top }) {
        writeln!(w, "| {} | {} |", if k.is_empty() { "(empty)" } else { k.as_str() }, c)?;
    }
    if top > 0 && n > top {
        let rest: usize = v[top..].iter().map(|x| x.1).sum();
        writeln!(w, "| ({} others) | {} |", n - top, rest)?;
    }
    Ok(())
}

/// The policy checks common to all sources (licence, MS2, precursor,
/// polarity, peaks). Returns the drop reason, or None to keep.
fn drop_reason(e: &LibraryEntry) -> Option<String> {
    let lc = classify_licence(&e.licence);
    if !lc.keep() {
        return Some(format!("licence {}", lc.label()));
    }
    if e.ms_level != 2 {
        return Some("not MS2".into());
    }
    if !e.precursor_mz.is_some_and(|m| m > 0.0) {
        return Some("no precursor m/z".into());
    }
    if e.polarity == 0 {
        return Some("unknown polarity".into());
    }
    if e.mz.is_empty() {
        return Some("no peaks".into());
    }
    None
}

fn key14(e: &LibraryEntry) -> Option<&str> {
    let k = e.inchikey.trim();
    (k.len() >= 14 && k.as_bytes()[..14].iter().all(|c| c.is_ascii_uppercase())).then(|| &k[..14])
}

/// Accession keys that identify one record across MassBank, GNPS and MoNA:
/// GNPS `CCMSLIB...`; MassBank accessions without the `MSBNK-<contributor>-`
/// prefix (MoNA keeps the old short form, e.g. `WA002994`).
fn accession_key(a: &str) -> Option<String> {
    let a = a.trim();
    if a.is_empty() {
        return None;
    }
    if a.starts_with("CCMSLIB") {
        return Some(a.to_string());
    }
    if let Some(rest) = a.strip_prefix("MSBNK-") {
        return rest.rsplit_once('-').map(|(_, s)| format!("MB:{s}"));
    }
    None
}

/// Records that may come from the ENTACT runs of MSV000091754 (LCSB,
/// University of Luxembourg), which the benchmark must not find in the
/// library: MassBank `MSBNK-LCSB-` accessions, and GNPS/MoNA records whose
/// library, authors or submitter name LCSB, Luxembourg or ENTACT.
fn entact_suspect(e: &LibraryEntry, submitter: &str) -> bool {
    if e.id.starts_with("MSBNK-LCSB-") {
        return true;
    }
    let hay = format!("{} | {} | {} | {}", e.library, e.authors, submitter, e.name).to_ascii_uppercase();
    hay.contains("LCSB") || hay.contains("LUXEMBOURG") || hay.contains("ENTACT")
}

/// Peaks scaled to a maximum of 1, with peaks below 0.1 % dropped.
fn norm_peaks(e: &LibraryEntry) -> Vec<(f64, f64)> {
    let max = e.intensity.iter().cloned().fold(0.0f32, f32::max) as f64;
    if max <= 0.0 {
        return Vec::new();
    }
    e.peaks().map(|(m, i)| (m, i as f64 / max)).filter(|p| p.1 >= 1e-3).collect()
}

/// Cosine similarity with peaks matched greedily within `tol` Da, and the
/// fraction of peaks matched in the spectrum with more peaks.
fn cosine(a: &[(f64, f64)], b: &[(f64, f64)], tol: f64) -> (f64, f64) {
    let (mut i, mut j, mut dot, mut matched) = (0, 0, 0.0, 0usize);
    while i < a.len() && j < b.len() {
        let d = a[i].0 - b[j].0;
        if d.abs() <= tol {
            dot += a[i].1 * b[j].1;
            matched += 1;
            i += 1;
            j += 1;
        } else if d < 0.0 {
            i += 1;
        } else {
            j += 1;
        }
    }
    let na: f64 = a.iter().map(|p| p.1 * p.1).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|p| p.1 * p.1).sum::<f64>().sqrt();
    let cos = if na > 0.0 && nb > 0.0 { dot / (na * nb) } else { 0.0 };
    (cos, matched as f64 / a.len().max(b.len()).max(1) as f64)
}

/// One input record after licence assignment, with what the report needs.
struct Item {
    rec: SourceRecord,
    /// Licence assigned by policy before the common checks, or the drop
    /// reason from the source-specific rules.
    pre: Result<(), String>,
}

/// Read a JSON array stream in batches and parse records in parallel.
fn read_json_stream(r: impl BufRead, parse: fn(&json::Value) -> io::Result<SourceRecord>, out: &mut Vec<io::Result<SourceRecord>>) -> io::Result<()> {
    let mut batch: Vec<Vec<u8>> = Vec::new();
    let flush = |batch: &mut Vec<Vec<u8>>, out: &mut Vec<io::Result<SourceRecord>>| {
        let parsed: Vec<io::Result<SourceRecord>> = batch.par_iter().map(|b| json::parse(b).and_then(|v| parse(&v))).collect();
        out.extend(parsed);
        batch.clear();
    };
    let mut bytes = 0usize;
    json::for_each_array_element(r, |b| {
        batch.push(b.to_vec());
        bytes += b.len();
        if batch.len() >= 20_000 || bytes >= 256 << 20 {
            flush(&mut batch, out);
            bytes = 0;
        }
    })?;
    flush(&mut batch, out);
    Ok(())
}

fn gnps_rules(r: &mut SourceRecord, file_lib: &str) -> Result<(), String> {
    if r.entry.library.is_empty() {
        r.entry.library = file_lib.to_string();
    }
    let lib = r.entry.library.clone();
    if GNPS_NOT_DIRECT.contains(&lib.as_str()) || lib.contains("PROPOGATED") || lib.contains("MULTIPLEX") {
        return Err("GNPS import or propagated library".into());
    }
    if let Some((_, why)) = GNPS_EXCLUDED.iter().find(|(l, _)| *l == lib) {
        return Err(format!("GNPS library excluded: {why}"));
    }
    if !(1..=3).contains(&r.quality) {
        return Err(format!("GNPS Library_Class {} (not gold/silver/bronze)", r.quality));
    }
    r.entry.licence = GNPS_DEFAULT.into();
    Ok(())
}

fn mona_rules(r: &mut SourceRecord) -> Result<(), String> {
    if r.tags.iter().any(|t| t.eq_ignore_ascii_case("In-Silico")) {
        return Err("MoNA in-silico spectrum".into());
    }
    if let Some((_, why)) = MONA_THIRD_PARTY.iter().find(|(l, _)| r.entry.library == *l || r.tags.iter().any(|t| t == l)) {
        return Err(format!("MoNA: {why}"));
    }
    if r.accession.starts_with("CCMSLIB") || r.entry.id.starts_with("CCMSLIB") {
        return Err("MoNA: GNPS re-host (taken from GNPS)".into());
    }
    if r.accession.starts_with("MSBNK-") || r.entry.id.starts_with("MSBNK-") {
        return Err("MoNA: MassBank re-host (taken from MassBank-data)".into());
    }
    // Precursor: some imports (Enveda-180) carry a wrong `precursor m/z`
    // next to the correct `pepmass`; see LIBRARIES.md.
    if let (Some(p), Some(pm)) = (r.entry.precursor_mz, r.pepmass) {
        if (p - pm).abs() > 0.01 {
            r.entry.precursor_mz = Some(pm);
        }
    } else if r.entry.precursor_mz.is_none() {
        r.entry.precursor_mz = r.pepmass;
    }
    if r.entry.licence.is_empty() {
        if !r.copyright.is_empty() {
            return Err("MoNA: copyright statement without licence".into());
        }
        r.entry.licence = MONA_DEFAULT.into();
    }
    Ok(())
}

#[derive(Default)]
struct SourceStats {
    read: usize,
    parse_errors: usize,
    by_licence_read: Counts,
    dropped: Counts,
    by_library_read: Counts,
    by_library_kept: Counts,
    entact: Counts,
    /// MoNA: records passing the source rules, by library, submitter and
    /// licence origin.
    audit: Counts,
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: curate_open <massbank.msp> <gnps json dir> <mona.json | -> <out.msp> <report.md> [input labels]");
        std::process::exit(2);
    }
    let labels = args.get(6).cloned().unwrap_or_default();
    let t = Instant::now();
    let sources = ["massbank", "gnps", "mona"];
    let mut stats: HashMap<&str, SourceStats> = sources.iter().map(|s| (*s, SourceStats::default())).collect();
    let mut items: Vec<Item> = Vec::new();

    // MassBank (already curated by curate_massbank)
    let mb = Library::open(Path::new(&args[1]))?;
    eprintln!("MassBank: {} records ({:.0} s)", mb.len(), t.elapsed().as_secs_f64());
    for mut e in mb.entries {
        e.source = "massbank".into();
        e.library = e.id.split('-').nth(1).unwrap_or("").to_string();
        items.push(Item {
            rec: SourceRecord { entry: e, ..Default::default() },
            pre: Ok(()),
        });
    }

    // GNPS, one JSON file per library
    let mut files: Vec<_> = std::fs::read_dir(&args[2])?
        .filter_map(|d| d.ok().map(|d| d.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    for f in &files {
        let lib = f.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let mut recs = Vec::new();
        read_json_stream(BufReader::with_capacity(1 << 20, File::open(f)?), parse_gnps_json, &mut recs).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", f.display())))?;
        let st = stats.get_mut("gnps").unwrap();
        for r in recs {
            st.read += 1;
            match r {
                Ok(mut r) => {
                    let pre = gnps_rules(&mut r, &lib);
                    items.push(Item { rec: r, pre });
                }
                Err(e) => {
                    st.parse_errors += 1;
                    eprintln!("{}: {e}", f.display());
                }
            }
        }
    }
    eprintln!("GNPS: {} files, {} records ({:.0} s)", files.len(), stats["gnps"].read, t.elapsed().as_secs_f64());

    // MoNA
    let mut recs = Vec::new();
    if args[3] == "-" {
        read_json_stream(BufReader::with_capacity(1 << 20, io::stdin().lock()), parse_mona_json, &mut recs)?;
    } else {
        read_json_stream(BufReader::with_capacity(1 << 20, File::open(&args[3])?), parse_mona_json, &mut recs)?;
    }
    {
        let st = stats.get_mut("mona").unwrap();
        for r in recs {
            st.read += 1;
            match r {
                Ok(mut r) => {
                    let had_licence = !r.entry.licence.is_empty();
                    let pre = mona_rules(&mut r);
                    if pre.is_ok() {
                        let origin = if had_licence { format!("record: {}", r.entry.licence) } else { format!("MoNA default ({MONA_DEFAULT})") };
                        let lib = if r.entry.library.is_empty() { "(no library)" } else { r.entry.library.as_str() };
                        bump(&mut st.audit, &format!("{lib} / {} / {origin}", r.submitter));
                    }
                    items.push(Item { rec: r, pre });
                }
                Err(e) => {
                    st.parse_errors += 1;
                    if st.parse_errors < 20 {
                        eprintln!("MoNA: {e}");
                    }
                }
            }
        }
    }
    eprintln!("MoNA: {} records ({:.0} s)", stats["mona"].read, t.elapsed().as_secs_f64());
    stats.get_mut("massbank").unwrap().read = items.iter().filter(|i| i.rec.entry.source == "massbank").count();

    // Policy checks
    let mut kept: Vec<SourceRecord> = Vec::new();
    let mut by_class_kept: BTreeMap<(String, String), usize> = BTreeMap::new();
    for it in items {
        let src = if it.rec.entry.source.is_empty() { "massbank" } else { it.rec.entry.source.as_str() };
        let src: &str = sources.iter().find(|s| **s == src).copied().unwrap_or("massbank");
        let st = stats.get_mut(src).unwrap();
        let e = &it.rec.entry;
        bump(&mut st.by_library_read, &e.library);
        let reason = match &it.pre {
            Err(r) => Some(r.clone()),
            Ok(()) => drop_reason(e),
        };
        bump(&mut st.by_licence_read, if it.pre.is_ok() { classify_licence(&e.licence).label() } else { "excluded by source rules" });
        if let Some(r) = reason {
            bump(&mut st.dropped, &r);
            continue;
        }
        bump(&mut st.by_library_kept, &e.library);
        *by_class_kept.entry((src.to_string(), classify_licence(&e.licence).label().to_string())).or_default() += 1;
        kept.push(it.rec);
    }
    eprintln!("{} records pass the policy ({:.0} s)", kept.len(), t.elapsed().as_secs_f64());

    // Cross-source duplicates. Order of preference: MassBank, GNPS, MoNA.
    let rank = |s: &str| sources.iter().position(|x| *x == s).unwrap_or(9);
    kept.sort_by(|a, b| rank(&a.entry.source).cmp(&rank(&b.entry.source)).then(a.entry.id.cmp(&b.entry.id)));
    let mut dup_acc: Counts = Counts::new();
    let mut dup_spec: Counts = Counts::new();
    let mut seen_acc: HashMap<String, String> = HashMap::new();
    let mut out: Vec<SourceRecord> = Vec::with_capacity(kept.len());
    // (key14, polarity) -> indices into `out`
    let mut groups: HashMap<(String, i8), Vec<usize>> = HashMap::new();
    let mut normed: Vec<Vec<(f64, f64)>> = Vec::new();
    for r in kept {
        let e = &r.entry;
        let keys: Vec<String> = [e.id.as_str(), r.accession.as_str()].iter().filter_map(|a| accession_key(a)).collect();
        if let Some(src) = keys.iter().find_map(|k| seen_acc.get(k)) {
            if *src != e.source {
                bump(&mut dup_acc, &format!("{} duplicates {src}", e.source));
                continue;
            }
        }
        let p = norm_peaks(e);
        let mut dup_of = None;
        if let Some(k) = key14(e) {
            if let Some(ix) = groups.get(&(k.to_string(), e.polarity)) {
                let pm = e.precursor_mz.unwrap_or(0.0);
                for &i in ix {
                    let o = &out[i].entry;
                    if o.source == e.source || (o.precursor_mz.unwrap_or(0.0) - pm).abs() > 0.005 {
                        continue;
                    }
                    let (cos, frac) = cosine(&p, &normed[i], 0.005);
                    if cos > 0.99 && frac >= 0.9 {
                        dup_of = Some(o.source.clone());
                        break;
                    }
                }
            }
        }
        if let Some(src) = dup_of {
            bump(&mut dup_spec, &format!("{} duplicates {src}", e.source));
            continue;
        }
        for k in keys {
            seen_acc.entry(k).or_insert_with(|| e.source.clone());
        }
        if let Some(k) = key14(e) {
            groups.entry((k.to_string(), e.polarity)).or_default().push(out.len());
        }
        normed.push(p);
        out.push(r);
    }
    drop(groups);
    drop(normed);
    eprintln!("{} records after removing duplicates ({:.0} s)", out.len(), t.elapsed().as_secs_f64());

    // Summaries of the output
    let mut compounds: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut union: HashSet<String> = HashSet::new();
    let mut no_key: Counts = Counts::new();
    let mut pol: Counts = Counts::new();
    let mut kept_by_src: Counts = Counts::new();
    let mut kept_class: Counts = Counts::new();
    let mut entact_ids: Vec<String> = Vec::new();
    for r in &out {
        let e = &r.entry;
        let src = sources.iter().find(|s| **s == e.source).copied().unwrap_or("massbank");
        bump(&mut kept_by_src, src);
        bump(&mut kept_class, &format!("{src} / {}", classify_licence(&e.licence).label()));
        bump(&mut pol, &format!("{src} / {}", if e.polarity > 0 { "positive" } else { "negative" }));
        match key14(e) {
            Some(k) => {
                compounds.entry(src).or_default().insert(k.to_string());
                union.insert(k.to_string());
            }
            None => bump(&mut no_key, src),
        }
        if entact_suspect(e, &r.submitter) {
            bump(&mut stats.get_mut(src).unwrap().entact, &format!("{} / {}", e.library, if r.submitter.is_empty() { &e.authors } else { &r.submitter }));
            entact_ids.push(e.id.clone());
        }
    }

    let mut lib = Library {
        entries: out.into_iter().map(|r| r.entry).collect(),
    };
    for e in &mut lib.entries {
        e.mz.shrink_to_fit();
    }
    let mut w = BufWriter::new(File::create(&args[4])?);
    lib.write_msp(&mut w)?;
    w.flush()?;
    let entact_path = format!("{}.entact-suspects.txt", args[4].trim_end_matches(".msp"));
    let mut ew = BufWriter::new(File::create(&entact_path)?);
    for id in &entact_ids {
        writeln!(ew, "{id}")?;
    }
    ew.flush()?;

    let mut r = BufWriter::new(File::create(&args[5])?);
    writeln!(r, "# Open spectral library: MassBank + GNPS + MoNA\n")?;
    if !labels.is_empty() {
        writeln!(r, "Inputs: {labels}.\n")?;
    }
    writeln!(r, "Written by `metab/examples/curate_open.rs`; policy in `metab/LIBRARIES.md`.\n")?;
    writeln!(r, "- output: `{}`, {} MS2 spectra, {} compounds (first InChIKey block, union)", args[4], lib.len(), union.len())?;
    writeln!(r, "- ENTACT/LCSB suspects (see LIBRARIES.md): {} records, listed in `{entact_path}`", entact_ids.len())?;
    writeln!(r, "\n## Per source\n\n| source | read | parse errors | pass policy | after dedup | compounds | without InChIKey |\n|---|---:|---:|---:|---:|---:|---:|")?;
    for s in sources {
        let st = &stats[s];
        let pass: usize = by_class_kept.iter().filter(|((src, _), _)| src == s).map(|(_, n)| n).sum();
        writeln!(
            r,
            "| {s} | {} | {} | {pass} | {} | {} | {} |",
            st.read,
            st.parse_errors,
            kept_by_src.get(s).copied().unwrap_or(0),
            compounds.get(s).map_or(0, |c| c.len()),
            no_key.get(s).copied().unwrap_or(0)
        )?;
    }
    writeln!(r, "| union | | | | {} | {} | {} |", lib.len(), union.len(), no_key.values().sum::<usize>())?;
    // compounds unique to each source
    writeln!(r, "\n## Compounds (first InChIKey block) found in one source only\n\n| source | compounds | only here |\n|---|---:|---:|")?;
    for s in sources {
        let mine = compounds.get(s).cloned().unwrap_or_default();
        let only = mine.iter().filter(|k| sources.iter().filter(|o| **o != s).all(|o| !compounds.get(o).is_some_and(|c| c.contains(*k)))).count();
        writeln!(r, "| {s} | {} | {only} |", mine.len())?;
    }
    let mut cls = Counts::new();
    for ((s, c), n) in &by_class_kept {
        cls.insert(format!("{s} / {c}"), *n);
    }
    table(&mut r, "Passing the policy, by source and licence class (before dedup)", "source / class", &cls, 0)?;
    table(&mut r, "Output, by source and licence class", "source / class", &kept_class, 0)?;
    table(&mut r, "Output, by source and polarity", "source / polarity", &pol, 0)?;
    table(&mut r, "Duplicates removed by accession", "pair", &dup_acc, 0)?;
    table(&mut r, "Duplicates removed by spectrum (same InChIKey block, polarity, precursor within 0.005, cosine > 0.99, 90 % of peaks matched)", "pair", &dup_spec, 0)?;
    for s in sources {
        let st = &stats[s];
        table(&mut r, &format!("{s}: read, by licence class"), "class", &st.by_licence_read, 0)?;
        table(&mut r, &format!("{s}: dropped, by first reason"), "reason", &st.dropped, 0)?;
        if s != "massbank" {
            let mut libs = Counts::new();
            for (l, n) in &st.by_library_read {
                libs.insert(format!("{l} ({} kept)", st.by_library_kept.get(l).copied().unwrap_or(0)), *n);
            }
            table(&mut r, &format!("{s}: records read by library (kept before dedup)"), "library", &libs, 0)?;
        }
        if !st.audit.is_empty() {
            table(&mut r, &format!("{s}: passing the source rules, by library / submitter / licence origin"), "library / submitter / licence", &st.audit, 0)?;
        }
        if !st.entact.is_empty() {
            table(&mut r, &format!("{s}: ENTACT/LCSB suspects in the output, by library and submitter"), "library / submitter", &st.entact, 0)?;
        }
    }
    r.flush()?;
    eprintln!("wrote {} spectra in {:.0} s", lib.len(), t.elapsed().as_secs_f64());
    Ok(())
}
