//! Export a spectral library as training data for the structure model
//! (`tools/structure_model.py`): spectra cleaned as for search, and one
//! row per structure.
//!
//! Usage: cargo run --release --example export_training -- library.msp out_dir
//!
//! Writes `out_dir/spectra.tsv` (key, polarity, precursor m/z, adduct,
//! instrument type, collision energy, source, sub-library, licence class,
//! peaks as `mz:intensity;...`, at most 64, intensities summing to 1) and
//! `out_dir/structures.tsv` (key, InChIKey, SMILES, formula: the first
//! entry of each structure that has a SMILES). The key is the first
//! InChIKey block. Spectra without an InChIKey, SMILES or peaks after
//! cleaning are left out.
//!
//! Two more spectrum columns: the precursor ion formula (from the record's
//! formula and adduct, if its m/z is within 20 ppm of the precursor; empty
//! otherwise) and, aligned with the peaks, each fragment's subformula of it
//! (`structure::annotate_fragments`, empty where none fits).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use massrust_metab::annotate::AnnotateParams;
use massrust_metab::formula::Formula;
use massrust_metab::formula_score::IonType;
use massrust_metab::structure::{annotate_fragments, FragmentTolerance};
use massrust_metab::library::{classify_licence, Library};
use rayon::prelude::*;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: export_training library.msp out_dir");
        std::process::exit(2);
    }
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out)?;
    let t = Instant::now();
    let lib = Library::open(Path::new(&args[1]))?;
    eprintln!("{} spectra read in {:.1} s", lib.len(), t.elapsed().as_secs_f64());
    let p = AnnotateParams::default();
    let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
    let rows: Vec<Option<String>> = lib
        .entries
        .par_iter()
        .map(|e| {
            let ik = e.inchikey.trim();
            if ik.len() < 14 || e.smiles.trim().is_empty() || e.polarity == 0 || e.ms_level == 1 {
                return None;
            }
            let prec = e.precursor_mz?;
            let mut peaks = p.clean(prec, e.peaks());
            if peaks.is_empty() {
                return None;
            }
            if peaks.len() > 64 {
                peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
                peaks.truncate(64);
                peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
                let s: f32 = peaks.iter().map(|x| x.1).sum();
                for x in &mut peaks {
                    x.1 /= s;
                }
            }
            let pk: Vec<String> = peaks.iter().map(|(m, i)| format!("{m:.4}:{i:.4}")).collect();
            let ion = IonType::parse(e.adduct.trim()).and_then(|ion| {
                let f = Formula::parse(e.formula.trim())?;
                let fi = ion.ion_formula(&f);
                (fi.is_valid() && !fi.is_empty() && (fi.ion_mz(ion.charge) - prec).abs() <= prec * 20e-6).then_some((fi, ion.charge))
            });
            let (ion_formula, frag) = match &ion {
                Some((fi, z)) => (
                    fi.hill(),
                    annotate_fragments(fi, *z, &peaks, FragmentTolerance::default())
                        .iter()
                        .map(|f| f.as_ref().map_or(String::new(), |f| f.hill()))
                        .collect::<Vec<_>>()
                        .join(";"),
                ),
                None => (String::new(), String::new()),
            };
            Some(format!(
                "{}\t{}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{ion_formula}\t{frag}",
                ik[..14].to_ascii_uppercase(),
                e.polarity,
                prec,
                clean(&e.adduct),
                clean(&e.instrument_type),
                clean(&e.collision_energy),
                clean(&e.source),
                clean(&e.library),
                classify_licence(&e.licence).label(),
                pk.join(";")
            ))
        })
        .collect();
    let mut w = BufWriter::new(File::create(out.join("spectra.tsv"))?);
    writeln!(w, "key\tpolarity\tprecursor_mz\tadduct\tinstrument_type\tcollision_energy\tsource\tlibrary\tlicence\tpeaks\tion_formula\tpeak_formulas")?;
    let mut n = 0;
    for r in rows.iter().flatten() {
        writeln!(w, "{r}")?;
        n += 1;
    }
    w.flush()?;
    let mut seen: HashMap<String, ()> = HashMap::new();
    let mut ws = BufWriter::new(File::create(out.join("structures.tsv"))?);
    writeln!(ws, "key\tinchikey\tsmiles\tformula")?;
    for e in &lib.entries {
        let ik = e.inchikey.trim();
        if ik.len() < 14 || e.smiles.trim().is_empty() {
            continue;
        }
        let k = ik[..14].to_ascii_uppercase();
        if seen.insert(k.clone(), ()).is_none() {
            writeln!(ws, "{k}\t{}\t{}\t{}", clean(ik), clean(e.smiles.trim()), clean(&e.formula))?;
        }
    }
    ws.flush()?;
    eprintln!("{n} spectra of {} structures written to {} in {:.1} s", seen.len(), out.display(), t.elapsed().as_secs_f64());
    Ok(())
}
