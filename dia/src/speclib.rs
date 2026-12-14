//! The predicted spectral library: for every precursor of a [`Library`],
//! the predicted retention time, CCS and its most intense fragments.

use std::io;

use rayon::prelude::*;

use crate::library::Library;
use crate::peptide::{fragments, IonType};
use crate::predict::{PeptDeep, Prediction, Query};

/// Fragment kind packed as series, number and charge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FragmentKind {
    pub ion: IonType,
    pub number: u8,
    pub charge: u8,
}

#[derive(Debug, Clone)]
pub struct SpecLibParams {
    pub nce: f32,
    pub fragment_mz: (f64, f64),
    /// Fragments kept per precursor, most intense first.
    pub top_k: usize,
    pub batch: usize,
}

impl Default for SpecLibParams {
    fn default() -> Self {
        Self { nce: 25.0, fragment_mz: (200.0, 2000.0), top_k: 20, batch: 128 }
    }
}

/// Struct of arrays over the precursors of the library (same order).
/// Fragments of precursor `i` are `offsets[i]..offsets[i + 1]`, by
/// decreasing predicted intensity.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct SpecLib {
    /// Normalised retention time (0..1 over the gradient).
    pub rt: Vec<f32>,
    pub ccs: Vec<f32>,
    pub offsets: Vec<u32>,
    pub frag_mz: Vec<f32>,
    pub frag_intensity: Vec<f32>,
    pub frag_kind: Vec<FragmentKind>,
}

impl SpecLib {
    pub fn fragments(&self, i: usize) -> std::ops::Range<usize> {
        self.offsets[i] as usize..self.offsets[i + 1] as usize
    }
}

struct Predicted {
    rt: f32,
    ccs: f32,
    frags: Vec<(f32, f32, FragmentKind)>,
}

fn fragments_of(lib: &Library, i: usize, pred: &Prediction, p: &SpecLibParams) -> Predicted {
    let pep = &lib.peptides[lib.precursors[i].peptide as usize];
    let n = pep.sequence.len();
    let residues = pep.residue_masses(&lib.modifications);
    let mut frags: Vec<(f32, f32, FragmentKind)> = fragments(&residues, 2, p.fragment_mz)
        .into_iter()
        .filter_map(|f| {
            // row j: cleavage after residue j + 1; y of row j has n - j - 1 residues
            let (row, col) = match f.ion {
                IonType::B => (f.number as usize - 1, f.charge as usize - 1),
                IonType::Y => (n - f.number as usize - 1, 2 + f.charge as usize - 1),
            };
            let int = pred.ms2[row][col];
            (int > 0.0).then_some((f.mz as f32, int, FragmentKind { ion: f.ion, number: f.number, charge: f.charge }))
        })
        .collect();
    frags.sort_by(|a, b| b.1.total_cmp(&a.1));
    frags.truncate(p.top_k);
    Predicted { rt: pred.rt, ccs: pred.ccs, frags }
}

/// Predict every target precursor; a decoy gets its target's predictions
/// (intensity per fragment position and series, RT, CCS) on its own
/// fragment masses, as alphaDIA does. Batches of equal peptide length run
/// in parallel.
pub fn predict(lib: &Library, model: &PeptDeep, p: &SpecLibParams) -> io::Result<SpecLib> {
    let mut decoy_of: Vec<Option<usize>> = vec![None; lib.precursors.len()];
    for (i, pr) in lib.precursors.iter().enumerate() {
        if let Some(t) = pr.target {
            decoy_of[t as usize] = Some(i);
        }
    }
    let len_of = |i: usize| lib.peptides[lib.precursors[i].peptide as usize].sequence.len();
    // target indices grouped by peptide length
    let mut order: Vec<usize> = (0..lib.precursors.len()).filter(|&i| !lib.precursors[i].is_decoy()).collect();
    order.sort_by_key(|&i| (len_of(i), i));
    let mut batches: Vec<&[usize]> = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let len = len_of(order[start]);
        let mut end = start;
        while end < order.len() && end - start < p.batch && len_of(order[end]) == len {
            end += 1;
        }
        batches.push(&order[start..end]);
        start = end;
    }
    let results: Vec<(usize, Predicted)> = batches
        .par_iter()
        .map(|batch| -> io::Result<Vec<(usize, Predicted)>> {
            let queries: Vec<Query> = batch
                .iter()
                .map(|&i| Query { peptide: &lib.peptides[lib.precursors[i].peptide as usize], charge: lib.precursors[i].charge })
                .collect();
            let preds = model.predict_batch(&queries, &lib.modifications, p.nce)?;
            let mut out = Vec::with_capacity(2 * batch.len());
            for (&i, pred) in batch.iter().zip(&preds) {
                out.push((i, fragments_of(lib, i, pred, p)));
                if let Some(d) = decoy_of[i] {
                    out.push((d, fragments_of(lib, d, pred, p)));
                }
            }
            Ok(out)
        })
        .collect::<io::Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let mut by_index: Vec<Option<Predicted>> = (0..lib.precursors.len()).map(|_| None).collect();
    for (i, pr) in results {
        by_index[i] = Some(pr);
    }
    let mut out = SpecLib { offsets: vec![0], ..Default::default() };
    for pr in by_index.into_iter().map(|x| x.expect("every precursor predicted")) {
        out.rt.push(pr.rt);
        out.ccs.push(pr.ccs);
        for (mz, int, kind) in pr.frags {
            out.frag_mz.push(mz);
            out.frag_intensity.push(int);
            out.frag_kind.push(kind);
        }
        out.offsets.push(out.frag_mz.len() as u32);
    }
    Ok(out)
}

/// A library with its predictions, as cached on disk.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Cached {
    /// What the cache was built from (FASTA size and digest of its bytes,
    /// parameters, model directory); a cache with another key is rebuilt.
    pub key: String,
    pub library: Library,
    pub speclib: SpecLib,
}

impl Cached {
    pub fn save(&self, path: &std::path::Path) -> io::Result<()> {
        let tmp = path.with_extension("tmp");
        let f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        bincode::serialize_into(f, self).map_err(io::Error::other)?;
        std::fs::rename(tmp, path)
    }

    /// The precursors whose target (itself for a target) satisfies `keep`,
    /// with their predictions; peptides and proteins are kept whole.
    pub fn subset(&self, keep: impl Fn(u32) -> bool) -> Self {
        let lib = &self.library;
        let sl = &self.speclib;
        let mut map = vec![u32::MAX; lib.precursors.len()];
        let mut precursors = Vec::new();
        let mut out = SpecLib { rt: vec![], ccs: vec![], offsets: vec![0], frag_mz: vec![], frag_intensity: vec![], frag_kind: vec![] };
        for (i, p) in lib.precursors.iter().enumerate() {
            let t = p.target.unwrap_or(i as u32);
            if !keep(t) {
                continue;
            }
            map[i] = precursors.len() as u32;
            let mut q = p.clone();
            // a decoy follows its target, so the target is already mapped
            q.target = p.target.map(|t| map[t as usize]);
            precursors.push(q);
            out.rt.push(sl.rt[i]);
            out.ccs.push(sl.ccs[i]);
            let r = sl.fragments(i);
            out.frag_mz.extend_from_slice(&sl.frag_mz[r.clone()]);
            out.frag_intensity.extend_from_slice(&sl.frag_intensity[r.clone()]);
            out.frag_kind.extend_from_slice(&sl.frag_kind[r]);
            out.offsets.push(out.frag_mz.len() as u32);
        }
        let mut library = lib.clone();
        library.precursors = precursors;
        Self { key: format!("{} subset", self.key), library, speclib: out }
    }

    /// Append the target-decoy pairs of `extra` (e.g. an entrapment
    /// library) whose target peptide sequence, with I read as L, is not a
    /// target peptide of `self`. Both must use the same modification table.
    /// Returns the merged library and the number of pairs left out.
    pub fn merge(&self, extra: &Cached) -> io::Result<(Self, usize)> {
        let (a, b) = (&self.library, &extra.library);
        if a.modifications != b.modifications {
            return Err(io::Error::other("libraries use different modifications"));
        }
        let il = |s: &[u8]| -> Vec<u8> { s.iter().map(|c| if *c == b'I' { b'L' } else { *c }).collect() };
        let base: std::collections::HashSet<Vec<u8>> =
            a.precursors.iter().filter(|p| !p.is_decoy()).map(|p| il(&a.peptides[p.peptide as usize].sequence)).collect();
        let mut out = Cached { key: self.key.clone(), library: a.clone(), speclib: self.speclib.clone() };
        let (pep_off, prot_off) = (a.peptides.len() as u32, a.protein_accessions.len() as u32);
        let lib = &mut out.library;
        lib.peptides.extend(b.peptides.iter().cloned());
        lib.peptide_proteins.extend(b.peptide_proteins.iter().map(|v| v.iter().map(|k| k + prot_off).collect()));
        lib.protein_accessions.extend(b.protein_accessions.iter().cloned());
        let keep = |p: &crate::library::Precursor| {
            let t = p.target.map_or(p, |t| &b.precursors[t as usize]);
            !base.contains(&il(&b.peptides[t.peptide as usize].sequence))
        };
        let mut map = vec![u32::MAX; b.precursors.len()];
        let mut left_out = 0;
        let sl = &extra.speclib;
        for (i, p) in b.precursors.iter().enumerate() {
            if !keep(p) {
                left_out += !p.is_decoy() as usize;
                continue;
            }
            map[i] = lib.precursors.len() as u32;
            let mut q = p.clone();
            q.peptide += pep_off;
            q.target = p.target.map(|t| map[t as usize]);
            lib.precursors.push(q);
            out.speclib.rt.push(sl.rt[i]);
            out.speclib.ccs.push(sl.ccs[i]);
            let r = sl.fragments(i);
            out.speclib.frag_mz.extend_from_slice(&sl.frag_mz[r.clone()]);
            out.speclib.frag_intensity.extend_from_slice(&sl.frag_intensity[r.clone()]);
            out.speclib.frag_kind.extend_from_slice(&sl.frag_kind[r]);
            out.speclib.offsets.push(out.speclib.frag_mz.len() as u32);
        }
        out.key = format!("{} + {}", self.key, extra.key);
        Ok((out, left_out))
    }

    pub fn load(path: &std::path::Path) -> io::Result<Self> {
        let f = std::io::BufReader::new(std::fs::File::open(path)?);
        bincode::deserialize_from(f).map_err(io::Error::other)
    }
}
