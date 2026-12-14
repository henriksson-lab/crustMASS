//! Peptide property prediction with the AlphaPeptDeep generic models
//! (Apache-2.0, MannLabs), exported to ONNX and run with tract.
//!
//! Model directory (made by `tools/export_peptdeep.py`): `ms2.onnx`,
//! `rt.onnx`, `ccs.onnx` and `peptdeep_features.json` (the modification
//! feature vectors and instrument list of peptdeep). The input encoding
//! follows peptdeep `featurize.py`:
//!
//! - amino acids as `letter - 'A' + 1`, padded with 0 at both termini;
//! - modification features of shape `(len + 2, 109)`, site 0 for N-terminal
//!   modifications and `1..=len` for residues;
//! - charge and NCE raw (the exported models apply peptdeep's factors 0.1
//!   and 0.01 themselves); instrument as an index into peptdeep's list,
//!   unknown instruments mapping to the last index.
//!
//! MS2 output: per cleavage site `1..len` (row `j` = after residue `j + 1`)
//! the intensities of `b_z1, b_z2, y_z1, y_z2` (the y ion of row `j` has
//! `len - j - 1` residues), normalised to the precursor's maximum, values
//! below `1e-4` set to 0, as peptdeep does. RT output: normalised RT
//! (0..1 over the gradient). CCS output: in $\AA^2$ notation, square
//! angstrom.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use tract_onnx::prelude::*;

use crate::peptide::{Modification, Peptide, Site};

type Plan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(serde::Deserialize)]
struct Features {
    mod_feature_size: usize,
    features: HashMap<String, Vec<f32>>,
    instruments: Vec<String>,
    max_instrument_num: usize,
}

pub struct PeptDeep {
    ms2: Plan,
    rt: Plan,
    ccs: Plan,
    mod_size: usize,
    /// Feature vector per modification of the library's table.
    mod_features: Vec<Vec<f32>>,
    instrument: i64,
}

/// One precursor to predict.
#[derive(Debug, Clone, Copy)]
pub struct Query<'a> {
    pub peptide: &'a Peptide,
    pub charge: u8,
}

/// Predictions for one precursor. `ms2` has `len - 1` rows of
/// `[b_z1, b_z2, y_z1, y_z2]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub rt: f32,
    pub ccs: f32,
    pub ms2: Vec<[f32; 4]>,
}

fn err(e: impl std::fmt::Display) -> io::Error {
    io::Error::other(e.to_string())
}

fn load(path: &Path) -> io::Result<Plan> {
    tract_onnx::onnx()
        .model_for_path(path)
        .and_then(|m| m.into_optimized())
        .and_then(|m| m.into_runnable())
        .map_err(|e| err(format!("{}: {e:?}", path.display())))
}

/// peptdeep's name for a modification: `Name@Site` as alphabase writes it.
fn peptdeep_name(m: &Modification) -> String {
    m.label()
}

impl PeptDeep {
    /// Load the models for a library modification table and an instrument
    /// name as peptdeep knows it (e.g. `Lumos`, `QE`, `timsTOF`).
    pub fn load(dir: &Path, table: &[Modification], instrument: &str) -> io::Result<Self> {
        let f: Features = serde_json::from_reader(std::fs::File::open(dir.join("peptdeep_features.json"))?).map_err(err)?;
        let mod_features = table
            .iter()
            .map(|m| {
                let n = peptdeep_name(m);
                f.features.get(&n).cloned().ok_or_else(|| err(format!("no peptdeep feature for modification {n}")))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let instrument = f
            .instruments
            .iter()
            .position(|i| i.eq_ignore_ascii_case(instrument))
            .unwrap_or(f.max_instrument_num - 1) as i64;
        Ok(Self {
            ms2: load(&dir.join("ms2.onnx"))?,
            rt: load(&dir.join("rt.onnx"))?,
            ccs: load(&dir.join("ccs.onnx"))?,
            mod_size: f.mod_feature_size,
            mod_features,
            instrument,
        })
    }

    /// Encode a batch of peptides of equal length.
    fn encode(&self, batch: &[Query], table: &[Modification]) -> (Tensor, Tensor) {
        let n = batch[0].peptide.sequence.len();
        let mut aa = vec![0i64; batch.len() * (n + 2)];
        let mut mx = vec![0f32; batch.len() * (n + 2) * self.mod_size];
        for (b, q) in batch.iter().enumerate() {
            for (i, a) in q.peptide.sequence.iter().enumerate() {
                aa[b * (n + 2) + i + 1] = (*a - b'A' + 1) as i64;
            }
            for &(pos, k) in &q.peptide.mods {
                let site = match table[k as usize].site {
                    Site::Residue(_) => pos as usize + 1,
                    Site::AnyNterm | Site::ProteinNterm => 0,
                };
                let row = &mut mx[(b * (n + 2) + site) * self.mod_size..][..self.mod_size];
                for (x, f) in row.iter_mut().zip(&self.mod_features[k as usize]) {
                    *x += f;
                }
            }
        }
        (
            Tensor::from_shape(&[batch.len(), n + 2], &aa).unwrap(),
            Tensor::from_shape(&[batch.len(), n + 2, self.mod_size], &mx).unwrap(),
        )
    }

    /// Predict a batch of precursors whose peptides have equal length, at
    /// normalised collision energy `nce`.
    pub fn predict_batch(&self, batch: &[Query], table: &[Modification], nce: f32) -> io::Result<Vec<Prediction>> {
        let n = batch[0].peptide.sequence.len();
        assert!(batch.iter().all(|q| q.peptide.sequence.len() == n), "batch of mixed peptide lengths");
        let (aa, mx) = self.encode(batch, table);
        let charge = Tensor::from_shape(&[batch.len(), 1], &batch.iter().map(|q| q.charge as f32).collect::<Vec<_>>()).unwrap();
        let nces = Tensor::from_shape(&[batch.len(), 1], &vec![nce; batch.len()]).unwrap();
        let inst = Tensor::from_shape(&[batch.len()], &vec![self.instrument; batch.len()]).unwrap();

        let rt = self.rt.run(tvec!(aa.clone().into(), mx.clone().into())).map_err(err)?;
        let ccs = self.ccs.run(tvec!(aa.clone().into(), mx.clone().into(), charge.clone().into())).map_err(err)?;
        let ms2 = self.ms2.run(tvec!(aa.into(), mx.into(), charge.into(), nces.into(), inst.into())).map_err(err)?;
        let rt = rt[0].as_slice::<f32>().map_err(err)?;
        let ccs = ccs[0].as_slice::<f32>().map_err(err)?;
        let ms2_t = &ms2[0];
        let shape = ms2_t.shape();
        if shape.len() != 3 || shape[0] != batch.len() || shape[1] != n - 1 || shape[2] < 4 {
            return Err(err(format!("unexpected MS2 output shape {shape:?}")));
        }
        let cols = shape[2];
        let v = ms2_t.as_slice::<f32>().map_err(err)?;
        Ok((0..batch.len())
            .map(|b| {
                let rows = &v[b * (n - 1) * cols..(b + 1) * (n - 1) * cols];
                let mut ms2: Vec<[f32; 4]> = rows.chunks(cols).map(|r| [r[0], r[1], r[2], r[3]]).collect();
                let max = ms2.iter().flatten().fold(0f32, |a, x| a.max(*x));
                let max = if max <= 0.0 { 1.0 } else { max };
                for x in ms2.iter_mut().flatten() {
                    *x /= max;
                    if *x < 1e-4 {
                        *x = 0.0;
                    }
                }
                Prediction { rt: rt[b], ccs: ccs[b], ms2 }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against peptdeep's own predictions (`peptdeep_reference.json`, written
    /// by the export script). Runs when `MASSDIA_PEPTDEEP` names the model
    /// directory.
    #[test]
    fn matches_peptdeep() {
        let Some(dir) = std::env::var_os("MASSDIA_PEPTDEEP") else {
            eprintln!("MASSDIA_PEPTDEEP not set; skipped");
            return;
        };
        let dir = Path::new(&dir);
        let r: serde_json::Value = serde_json::from_reader(std::fs::File::open(dir.join("peptdeep_reference.json")).unwrap()).unwrap();
        let p = &r["precursors"];
        let table: Vec<Modification> =
            ["Carbamidomethyl@C", "Oxidation@M", "Acetyl@Protein_N-term"].iter().map(|s| Modification::parse(s).unwrap()).collect();
        let n = p["sequence"].as_array().unwrap().len();
        for i in 0..n {
            let seq = p["sequence"][i].as_str().unwrap().as_bytes().to_vec();
            let names: Vec<&str> = p["mods"][i].as_str().unwrap().split(';').filter(|s| !s.is_empty()).collect();
            let sites: Vec<usize> = p["mod_sites"][i].as_str().unwrap().split(';').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
            let mods = names
                .iter()
                .zip(&sites)
                .map(|(nm, s)| {
                    let k = table.iter().position(|m| m.label() == *nm).unwrap();
                    ((*s).max(1) as u16 - 1, k as u16)
                })
                .collect();
            let pep = Peptide { sequence: seq, mods };
            let inst = p["instrument"][i].as_str().unwrap();
            let model = PeptDeep::load(dir, &table, inst).unwrap();
            let nce = p["nce"][i].as_f64().unwrap() as f32;
            let pred = &model.predict_batch(&[Query { peptide: &pep, charge: p["charge"][i].as_u64().unwrap() as u8 }], &table, nce).unwrap()[0];
            let rt = r["rt_pred"][i].as_f64().unwrap() as f32;
            let ccs = r["ccs_pred"][i].as_f64().unwrap() as f32;
            assert!((pred.rt - rt).abs() < 1e-5, "rt {} vs {rt}", pred.rt);
            assert!((pred.ccs - ccs).abs() < 1e-3, "ccs {} vs {ccs}", pred.ccs);
            let s0 = r["frag_idx"][i][0].as_u64().unwrap() as usize;
            for (j, row) in pred.ms2.iter().enumerate() {
                for c in 0..4 {
                    let e = r["ms2"][s0 + j][c].as_f64().unwrap() as f32;
                    assert!((row[c] - e).abs() < 1e-5, "{i} row {j} col {c}: {} vs {e}", row[c]);
                }
            }
        }
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    /// A batch gives the same predictions as single queries, and a rough
    /// throughput figure (run with `--nocapture`).
    #[test]
    fn batch_equals_single() {
        let Some(dir) = std::env::var_os("MASSDIA_PEPTDEEP") else { return };
        let table: Vec<Modification> = vec![Modification::parse("Oxidation@M").unwrap()];
        let model = PeptDeep::load(Path::new(&dir), &table, "Lumos").unwrap();
        let seqs = ["PEPTMDEKAAR", "LLGSTVKQWER", "AMDEFGHIKLR", "SSSSSSSSSSK"];
        let peps: Vec<Peptide> = seqs.iter().enumerate().map(|(i, s)| Peptide { sequence: s.as_bytes().to_vec(), mods: if i == 0 { vec![(4, 0)] } else { vec![] } }).collect();
        let qs: Vec<Query> = peps.iter().enumerate().map(|(i, p)| Query { peptide: p, charge: 2 + (i % 2) as u8 }).collect();
        let batch = model.predict_batch(&qs, &table, 27.0).unwrap();
        for (q, b) in qs.iter().zip(&batch) {
            let s = &model.predict_batch(&[*q], &table, 27.0).unwrap()[0];
            assert!((s.rt - b.rt).abs() < 1e-5 && (s.ccs - b.ccs).abs() < 1e-3);
            for (x, y) in s.ms2.iter().flatten().zip(b.ms2.iter().flatten()) {
                assert!((x - y).abs() < 1e-5, "{x} vs {y}");
            }
        }
        let big: Vec<Query> = (0..512).map(|i| qs[i % 4]).collect();
        for _ in 0..2 {
            let t = std::time::Instant::now();
            model.predict_batch(&big, &table, 27.0).unwrap();
            eprintln!("512 precursors of length 11: {:.3} s", t.elapsed().as_secs_f64());
        }
        let (aa, mx) = model.encode(&big, &table);
        let ch = Tensor::from_shape(&[512, 1], &vec![2f32; 512]).unwrap();
        let t = std::time::Instant::now();
        model.rt.run(tvec!(aa.clone().into(), mx.clone().into())).unwrap();
        eprintln!("rt {:.3}", t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        model.ccs.run(tvec!(aa.clone().into(), mx.clone().into(), ch.into())).unwrap();
        eprintln!("ccs {:.3}", t.elapsed().as_secs_f64());
    }
}

