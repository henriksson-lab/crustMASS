//! Curate a MassBank-data release into an open MS2 library (see LIBRARIES.md).
//!
//! Usage:
//!   tar xzOf MassBank-data-2026.11.tar.gz --wildcards '*/MSBNK-*.txt' |
//!     cargo run --release --example curate_massbank -- - out.msp CURATION.md "MassBank-data 2026.11"
//! or with an extracted release directory in place of `-`.
//!
//! Keeps records whose licence is public domain (CC0, dl-de/zero), attribution
//! (CC BY any version, dl-de/by) or share-alike (CC BY-SA, flagged); that are
//! MS2; and that have a precursor m/z, a known polarity and peaks. Writes the
//! kept records as MSP (with License and Authors fields) and a report with
//! counts.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use massrust_metab::library::{classify_licence, for_each_massbank_record, massbank_files, parse_massbank_record, Library, LibraryEntry};
use rayon::prelude::*;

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

/// Reason a record is dropped, or None to keep it.
fn drop_reason(e: &LibraryEntry) -> Option<String> {
    let lc = classify_licence(&e.licence);
    if !lc.keep() {
        return Some(format!("licence {} ({})", lc.label(), e.licence));
    }
    if e.ms_level != 2 {
        return Some(if e.ms_level == 0 {
            "not MS2 (MSn or unknown)".into()
        } else {
            format!("not MS2 (MS{})", e.ms_level)
        });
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

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: curate_massbank <MassBank-data dir | -> <out.msp> <report.md> [source label]");
        std::process::exit(2);
    }
    let source = args.get(4).cloned().unwrap_or_else(|| "MassBank-data".into());
    let t = Instant::now();
    let mut texts = Vec::new();
    if args[1] == "-" {
        for_each_massbank_record(BufReader::new(io::stdin().lock()), |r| texts.push(r))?;
    } else {
        for f in massbank_files(Path::new(&args[1]))? {
            texts.push(String::from_utf8_lossy(&std::fs::read(&f)?).into_owned());
        }
    }
    let parsed: Vec<io::Result<LibraryEntry>> = texts.par_iter().map(|s| parse_massbank_record(s)).collect();
    drop(texts);
    eprintln!("{} records read and parsed in {:.1} s", parsed.len(), t.elapsed().as_secs_f64());

    let total = parsed.len();
    let (mut lic_all, mut lic_kept, mut dropped, mut instr, mut pol, mut contrib, mut adduct, mut level_all) = (
        Counts::new(),
        Counts::new(),
        Counts::new(),
        Counts::new(),
        Counts::new(),
        Counts::new(),
        Counts::new(),
        Counts::new(),
    );
    let mut kept = Vec::new();
    let mut errors = 0;
    for p in parsed {
        let e = match p {
            Ok(e) => e,
            Err(err) => {
                errors += 1;
                bump(&mut dropped, "parse error");
                eprintln!("{err}");
                continue;
            }
        };
        bump(&mut lic_all, &e.licence);
        bump(
            &mut level_all,
            &if e.ms_level == 0 {
                "MSn or unknown".to_string()
            } else {
                format!("MS{}", e.ms_level)
            },
        );
        if let Some(r) = drop_reason(&e) {
            bump(&mut dropped, &r);
            continue;
        }
        bump(&mut lic_kept, &format!("{} ({})", e.licence, classify_licence(&e.licence).label()));
        bump(&mut instr, &e.instrument_type);
        bump(&mut pol, if e.polarity > 0 { "positive" } else { "negative" });
        bump(&mut contrib, e.id.split('-').nth(1).unwrap_or(""));
        bump(&mut adduct, &e.adduct);
        kept.push(e);
    }
    kept.sort_by(|a, b| a.id.cmp(&b.id));
    let compounds = kept
        .iter()
        .filter(|e| e.inchikey.len() >= 14)
        .map(|e| &e.inchikey[..14])
        .collect::<std::collections::BTreeSet<&str>>()
        .len();
    let no_key = kept.iter().filter(|e| e.inchikey.len() < 14).count();
    let peaks: usize = kept.iter().map(|e| e.mz.len()).sum();
    let sa = kept
        .iter()
        .filter(|e| classify_licence(&e.licence) == massrust_metab::library::LicenceClass::ShareAlike)
        .count();

    let lib = Library { entries: kept };
    let mut w = BufWriter::new(File::create(&args[2])?);
    lib.write_msp(&mut w)?;
    w.flush()?;

    let mut r = BufWriter::new(File::create(&args[3])?);
    writeln!(r, "# Curated MassBank library\n")?;
    writeln!(r, "Source: {source} (github.com/MassBank/MassBank-data).")?;
    writeln!(r, "Written by `metab/examples/curate_massbank.rs`; policy in `metab/LIBRARIES.md`.\n")?;
    writeln!(r, "- records read: {total} ({errors} parse errors)")?;
    writeln!(
        r,
        "- kept: {} MS2 spectra, {} peaks, {} compounds (first InChIKey block), {} without InChIKey",
        lib.len(),
        peaks,
        compounds,
        no_key
    )?;
    writeln!(r, "- of which share-alike (CC BY-SA, flagged): {sa}")?;
    writeln!(r, "- output: `{}`", args[2])?;
    table(&mut r, "All records by licence", "licence", &lic_all, 0)?;
    table(&mut r, "All records by MS level", "MS_TYPE", &level_all, 0)?;
    table(&mut r, "Dropped, by first reason", "reason", &dropped, 0)?;
    table(&mut r, "Kept, by licence", "licence", &lic_kept, 0)?;
    table(&mut r, "Kept, by polarity", "polarity", &pol, 0)?;
    table(&mut r, "Kept, by instrument type", "AC$INSTRUMENT_TYPE", &instr, 25)?;
    table(&mut r, "Kept, by precursor type", "PRECURSOR_TYPE", &adduct, 20)?;
    table(&mut r, "Kept, by contributor (accession prefix)", "contributor", &contrib, 0)?;
    r.flush()?;
    eprintln!("kept {} of {} records in {:.1} s", lib.len(), total, t.elapsed().as_secs_f64());
    Ok(())
}
