//! Structure candidates for MS2 spectra from a predicted molecular
//! fingerprint (ROADMAP B5).
//!
//! A small network, trained by `tools/structure_model.py` on the curated
//! open library, maps an MS2 spectrum to logits `z` of fingerprint bits
//! (RDKit Morgan radius 2, 2048 bits, then the 167 MACCS keys). Candidate
//! structures within a mass window are ranked by the log-likelihood of
//! their fingerprint `b` under independent bits, `sum_j b_j z_j -
//! softplus(z_j)`; for one query the softplus sum is constant, so the score
//! is `b . z`. A ranker fitted on validation spectra adds a candidate
//! prior: the total is `score_scale * (b . z) + prior . w`, with prior
//! features stored per candidate (literature counts, database membership)
//! and `score_scale` and `w` stored in the model. The softmax of the totals
//! over the candidates in the mass window is the probability of each.
//!
//! Two files, both written by the Python tool and read here without a
//! chemistry toolkit:
//!
//! - the model (`model.bin`): magic `MSSTRUC1`, `u64` header length, a text
//!   header (`tensor <name> <shape>` lines in file order, binning
//!   parameters, adduct vocabulary), then the tensors as little-endian f32;
//! - candidates (`.mscand`): magic `MSCAND01`, `u64` header length, a text
//!   header with `section <name> <offset> <bytes>` lines; sections `mass`
//!   (f64, ascending neutral monoisotopic mass), `fp` (packed bits,
//!   `fp_bytes` per structure, numpy `packbits` order), `offsets` (u64,
//!   5 per structure + 1), `strings` (InChIKey, name, SMILES, formula,
//!   sources) and optionally `prior` (f32 per structure and feature named
//!   in `prior_features`).
//!
//! The network: an embedding bag over binned fragments (0.05 Da up to
//! 1500) and neutral losses (precursor minus fragment, up to 500 Da),
//! weighted by the square root of relative intensity; adduct, instrument
//! class and polarity embeddings, and optionally a precursor m/z embedding
//! (`mass_bin` wide bins); LayerNorm, two GELU layers of 1024, and a linear
//! output layer.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

use crate::annotate::AnnotateParams;
use crate::formula::{decompose, Formula, ELECTRON};

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// A tensor: shape and data (row-major).
struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// The spectrum-to-fingerprint network.
pub struct Model {
    n_frag: usize,
    n_loss: usize,
    frag_bin: f64,
    pub n_bits: usize,
    adducts: Vec<String>,
    /// Precursor mass bin width of the mass embedding, if the model has one.
    mass_bin: Option<f64>,
    /// Ranker fitted on validation spectra: total score =
    /// `score_scale * (b . z) + prior . prior_weights` (`tools/structure_model.py evaluate`).
    pub score_scale: f32,
    pub explained_weight: f32,
    pub prior_weights: Vec<(String, f32)>,
    t: HashMap<String, Tensor>,
}

/// Instrument classes of the model (as in the training script).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instrument {
    Other = 0,
    Orbitrap = 1,
    Tof = 2,
    IonTrap = 3,
}

impl Instrument {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "orbitrap" | "ft" | "ftms" => Some(Self::Orbitrap),
            "tof" | "qtof" | "q-tof" => Some(Self::Tof),
            "iontrap" | "ion-trap" | "it" => Some(Self::IonTrap),
            "other" => Some(Self::Other),
            _ => None,
        }
    }
}

fn erf(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26 (|error| < 1.5e-7)
    let s = x.signum();
    let z = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let y = 1.0 - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t * (-z * z).exp();
    s * y as f32
}

/// Element counts in the model's order (C H N O P S F Cl Br I).
fn counts(f: &Formula) -> [f32; 10] {
    use crate::formula::El;
    let els = [El::C, El::H, El::N, El::O, El::P, El::S, El::F, El::Cl, El::Br, El::I];
    let mut c = [0f32; 10];
    for (k, e) in els.iter().enumerate() {
        c[k] = f.get(*e) as f32;
    }
    c
}

/// Lowest valences minus 2 of the model's elements (for RDBE).
const VAL_M2: [f32; 10] = [2.0, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0, -1.0, -1.0, -1.0];

/// Per-peak formula inputs, as `formula_inputs` in the training script:
/// explained, log1p fragment counts, log1p loss counts, fragment share,
/// fragment RDBE / 10 (counts -1: no subformula or no precursor formula).
fn peak_formula_inputs(c: &[f32; 10], ion: &[f32; 10]) -> [f32; 32] {
    let mut f = [0f32; 32];
    if c[0] < 0.0 || ion[0] < 0.0 {
        return f;
    }
    f[0] = 1.0;
    let mut rdbe = 1.0;
    for k in 0..10 {
        let (ck, fk) = (c[k].max(0.0), ion[k].max(0.0));
        f[1 + k] = ck.ln_1p();
        f[11 + k] = (fk - ck).max(0.0).ln_1p();
        f[21 + k] = ck / fk.max(1.0);
        rdbe += ck * VAL_M2[k] / 2.0;
    }
    f[31] = rdbe / 10.0;
    f
}

/// Precursor ion formula inputs: has formula, log1p counts, RDBE / 10.
fn ion_formula_inputs(ion: &[f32; 10]) -> [f32; 12] {
    let mut f = [0f32; 12];
    if ion[0] < 0.0 {
        return f;
    }
    f[0] = 1.0;
    let mut rdbe = 1.0;
    for k in 0..10 {
        f[1 + k] = ion[k].max(0.0).ln_1p();
        rdbe += ion[k].max(0.0) * VAL_M2[k] / 2.0;
    }
    f[11] = rdbe / 10.0;
    f
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

impl Model {
    pub fn open(path: &Path) -> io::Result<Self> {
        let b = std::fs::read(path)?;
        if b.len() < 16 || &b[..8] != b"MSSTRUC1" {
            return Err(bad(format!("{}: not a structure model", path.display())));
        }
        let hl = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let head = std::str::from_utf8(&b[16..16 + hl]).map_err(|_| bad("header not UTF-8"))?;
        let mut pos = 16 + hl;
        let (mut n_frag, mut n_loss, mut frag_bin) = (0, 0, 0.0);
        let mut adducts = Vec::new();
        let mut t = HashMap::new();
        let mut mass_bin = None;
        let mut score_scale = 1.0;
        let mut explained_weight = 0.0;
        let mut prior_weights = Vec::new();
        for line in head.lines() {
            let (k, v) = line.split_once(' ').unwrap_or((line, ""));
            match k {
                "n_frag" => n_frag = v.parse().map_err(|_| bad("n_frag"))?,
                "n_loss" => n_loss = v.parse().map_err(|_| bad("n_loss"))?,
                "frag_bin" => frag_bin = v.parse().map_err(|_| bad("frag_bin"))?,
                "adducts" => adducts = v.split(' ').map(|s| s.to_string()).collect(),
                "mass_bin" => mass_bin = Some(v.parse().map_err(|_| bad("mass_bin"))?),
                "score_scale" => score_scale = v.parse().map_err(|_| bad("score_scale"))?,
                "explained_weight" => explained_weight = v.parse().map_err(|_| bad("explained_weight"))?,
                "prior_weight" => {
                    let (n, w) = v.split_once(' ').ok_or_else(|| bad("prior_weight"))?;
                    prior_weights.push((n.to_string(), w.parse().map_err(|_| bad("prior_weight"))?));
                }
                "tensor" => {
                    let (name, shape) = v.split_once(' ').ok_or_else(|| bad("tensor line"))?;
                    let shape: Vec<usize> = if shape.is_empty() {
                        vec![]
                    } else {
                        shape.split('x').map(|s| s.parse().map_err(|_| bad("tensor shape"))).collect::<io::Result<_>>()?
                    };
                    let n: usize = shape.iter().product();
                    let bytes = b.get(pos..pos + 4 * n).ok_or_else(|| bad("truncated tensor"))?;
                    let data = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                    pos += 4 * n;
                    t.insert(name.to_string(), Tensor { shape, data });
                }
                _ => {}
            }
        }
        let n_bits = t.get("mlp.7.bias").ok_or_else(|| bad("missing output layer"))?.data.len();
        for k in ["peaks.weight", "adduct.weight", "inst.weight", "pol.weight", "mlp.0.weight", "mlp.1.weight", "mlp.4.weight", "mlp.7.weight"] {
            if !t.contains_key(k) {
                return Err(bad(format!("missing tensor {k}")));
            }
        }
        if t["peaks.weight"].shape[0] != n_frag + n_loss {
            return Err(bad("embedding size does not match the bins"));
        }
        if mass_bin.is_some() != t.contains_key("mass.weight") {
            return Err(bad("mass_bin and the mass embedding must come together"));
        }
        Ok(Self { n_frag, n_loss, frag_bin, n_bits, adducts, mass_bin, score_scale, explained_weight, prior_weights, t })
    }

    /// Fingerprint logits for a cleaned spectrum (see
    /// [`AnnotateParams::clean`]) of precursor `precursor_mz`.
    pub fn logits(&self, precursor_mz: f64, peaks: &[(f32, f32)], adduct: &str, instrument: Instrument, polarity: i8) -> Vec<f32> {
        self.logits_with(precursor_mz, peaks, adduct, instrument, polarity, None)
    }

    /// Whether the model takes formula inputs ([`Model::logits_with`]).
    pub fn uses_formula(&self) -> bool {
        self.t.contains_key("peak.0.weight")
    }

    /// As [`Model::logits`], with the precursor ion formula and each peak's
    /// subformula of it ([`annotate_fragments`], aligned with `peaks`) for
    /// a model trained with formula inputs; ignored by other models.
    pub fn logits_with(
        &self,
        precursor_mz: f64,
        peaks: &[(f32, f32)],
        adduct: &str,
        instrument: Instrument,
        polarity: i8,
        formula: Option<(&Formula, &[Option<Formula>])>,
    ) -> Vec<f32> {
        // the 64 most intense peaks, intensities summing to 1 (as exported for training)
        let order = top_peaks(peaks);
        let p: Vec<(f32, f32)> = order.iter().map(|&k| peaks[k]).collect();
        let s: f32 = p.iter().map(|x| x.1).sum();
        let emb = &self.t["peaks.weight"];
        let d = emb.shape[1];
        let mut x = vec![0f32; d];
        let mut add = |row: usize, w: f32| {
            let r = &emb.data[row * d..(row + 1) * d];
            for (a, b) in x.iter_mut().zip(r) {
                *a += w * b;
            }
        };
        let frag_max = self.n_frag as f64 * self.frag_bin;
        let loss_max = self.n_loss as f64 * self.frag_bin;
        for &(m, i) in &p {
            let w = (i / s).sqrt();
            let m = m as f64;
            if m < frag_max {
                add(((m / self.frag_bin) as usize).min(self.n_frag - 1), w);
            }
            let loss = precursor_mz - m;
            if loss > 0.0 && loss < loss_max {
                add(self.n_frag + ((loss / self.frag_bin) as usize).min(self.n_loss - 1), w);
            }
        }
        let row = |name: &str, k: usize| {
            let t = &self.t[name];
            let d = t.shape[1];
            t.data[k * d..(k + 1) * d].to_vec()
        };
        let a = self.adducts.iter().position(|x| x == adduct).map_or(0, |k| k + 1);
        x.extend(row("adduct.weight", a));
        x.extend(row("inst.weight", instrument as usize));
        x.extend(row("pol.weight", usize::from(polarity > 0)));
        if let Some(b) = self.mass_bin {
            let n = self.t["mass.weight"].shape[0];
            x.extend(row("mass.weight", ((precursor_mz / b).max(0.0) as usize).min(n - 1)));
        }
        if self.uses_formula() {
            let ion = formula.map(|f| counts(f.0));
            let none = [-1f32; 10];
            let ionc = ion.unwrap_or(none);
            let (w1, b1) = (&self.t["peak.0.weight"], &self.t["peak.0.bias"].data);
            let (w2, b2) = (&self.t["peak.2.weight"], &self.t["peak.2.bias"].data);
            let (h1, h2) = (w1.shape[0], w2.shape[0]);
            let mut acc = vec![0f32; h2];
            for (j, &k) in order.iter().enumerate() {
                let c = formula.and_then(|f| f.1.get(k).and_then(|x| x.as_ref())).map(counts).unwrap_or(none);
                let f = peak_formula_inputs(&c, &ionc);
                let hid: Vec<f32> = (0..h1).map(|r| gelu(w1.data[r * 32..(r + 1) * 32].iter().zip(&f).map(|(a, b)| a * b).sum::<f32>() + b1[r])).collect();
                let w = (p[j].1 / s).sqrt();
                for (r, a) in acc.iter_mut().enumerate() {
                    *a += w * (w2.data[r * h1..(r + 1) * h1].iter().zip(&hid).map(|(a, b)| a * b).sum::<f32>() + b2[r]);
                }
            }
            x.extend(acc);
            x.extend(ion_formula_inputs(&ionc));
        }
        // LayerNorm (eps 1e-5, as torch)
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        let (g, b) = (&self.t["mlp.0.weight"].data, &self.t["mlp.0.bias"].data);
        for (k, v) in x.iter_mut().enumerate() {
            *v = (*v - mean) * inv * g[k] + b[k];
        }
        let lin = |x: &[f32], name: &str, act: bool| -> Vec<f32> {
            let w = &self.t[&format!("{name}.weight")];
            let b = &self.t[&format!("{name}.bias")].data;
            let (o, i) = (w.shape[0], w.shape[1]);
            (0..o)
                .map(|r| {
                    let row = &w.data[r * i..(r + 1) * i];
                    let v = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b[r];
                    if act {
                        gelu(v)
                    } else {
                        v
                    }
                })
                .collect()
        };
        let h = lin(&x, "mlp.1", true);
        let h = lin(&h, "mlp.4", true);
        lin(&h, "mlp.7", false)
    }
}

/// Candidate structures with fingerprints, sorted by mass.
pub struct Candidates {
    map: memmap2::Mmap,
    n: usize,
    pub n_bits: usize,
    fp_bytes: usize,
    mass: (usize, usize),
    fp: (usize, usize),
    offsets: (usize, usize),
    strings: (usize, usize),
    /// Prior features per candidate (f32, `prior_names.len()` each).
    prior: Option<(usize, usize)>,
    pub prior_names: Vec<String>,
}

/// A ranked candidate: fingerprint score `b . z`, prior term, total, and
/// probability (softmax of the totals over the candidates in the window).
#[derive(Debug, Clone, Copy)]
pub struct Ranked {
    pub index: usize,
    /// `b . z` ([`Candidates::rank_with`]), or the fingerprint
    /// log-likelihood `b . z - sum softplus(z)` under the candidate's own
    /// formula ([`rank_query`]).
    pub fingerprint: f32,
    /// Share of the spectrum explained by subformulas of the candidate's
    /// precursor ion formula (intensity-weighted as the model input).
    pub explained: f32,
    pub prior: f32,
    pub total: f32,
    pub probability: f32,
}

/// One candidate structure.
#[derive(Debug, Clone, Copy)]
pub struct Candidate<'a> {
    pub inchikey: &'a str,
    pub name: &'a str,
    pub smiles: &'a str,
    pub formula: &'a str,
    pub sources: &'a str,
    pub mass: f64,
}

impl Candidates {
    pub fn open(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        // SAFETY: read-only mapping of a file that must not change while mapped
        let map = unsafe { memmap2::Mmap::map(&f)? };
        if map.len() < 16 || &map[..8] != b"MSCAND01" {
            return Err(bad(format!("{}: not a candidate file", path.display())));
        }
        let hl = u64::from_le_bytes(map[8..16].try_into().unwrap()) as usize;
        let head = std::str::from_utf8(&map[16..16 + hl]).map_err(|_| bad("header not UTF-8"))?.to_string();
        let mut kv: HashMap<String, String> = HashMap::new();
        let mut secs: HashMap<String, (usize, usize)> = HashMap::new();
        for line in head.lines() {
            let (k, v) = line.split_once(' ').unwrap_or((line, ""));
            if k == "section" {
                let w: Vec<&str> = v.split(' ').collect();
                let off: usize = w.get(1).and_then(|s| s.parse().ok()).ok_or_else(|| bad("section"))?;
                let len: usize = w.get(2).and_then(|s| s.parse().ok()).ok_or_else(|| bad("section"))?;
                if off + len > map.len() || !off.is_multiple_of(8) {
                    return Err(bad("section out of range"));
                }
                secs.insert(w[0].to_string(), (off, len));
            } else {
                kv.insert(k.to_string(), v.to_string());
            }
        }
        let num = |k: &str| kv.get(k).and_then(|v| v.parse::<usize>().ok()).ok_or_else(|| bad(format!("header lacks {k}")));
        let sec = |k: &str| secs.get(k).copied().ok_or_else(|| bad(format!("missing section {k}")));
        let c = Self {
            n: num("n")?,
            n_bits: num("n_bits")?,
            fp_bytes: num("fp_bytes")?,
            mass: sec("mass")?,
            fp: sec("fp")?,
            offsets: sec("offsets")?,
            strings: sec("strings")?,
            prior: secs.get("prior").copied(),
            prior_names: kv.get("prior_features").map(|v| v.split(' ').map(|s| s.to_string()).collect()).unwrap_or_default(),
            map,
        };
        if let Some(p) = c.prior {
            if p.1 != 4 * c.n * c.prior_names.len() || p.0 % 4 != 0 {
                return Err(bad("prior section does not match prior_features"));
            }
        }
        if c.masses().len() != c.n || c.fp.1 != c.n * c.fp_bytes || c.offsets.1 != 8 * (c.n * 5 + 1) {
            return Err(bad("candidate sections do not match"));
        }
        Ok(c)
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    fn masses(&self) -> &[f64] {
        bytemuck::cast_slice(&self.map[self.mass.0..self.mass.0 + self.mass.1])
    }

    /// Indices of candidates with mass in `lo..=hi`.
    pub fn in_mass_range(&self, lo: f64, hi: f64) -> std::ops::Range<usize> {
        let m = self.masses();
        m.partition_point(|&x| x < lo)..m.partition_point(|&x| x <= hi)
    }

    pub fn get(&self, i: usize) -> Candidate<'_> {
        let off: &[u64] = bytemuck::cast_slice(&self.map[self.offsets.0..self.offsets.0 + self.offsets.1]);
        let s = &self.map[self.strings.0..self.strings.0 + self.strings.1];
        let f = |k: usize| std::str::from_utf8(&s[off[i * 5 + k] as usize..off[i * 5 + k + 1] as usize]).unwrap_or("");
        Candidate {
            inchikey: f(0),
            name: f(1),
            smiles: f(2),
            formula: f(3),
            sources: f(4),
            mass: self.masses()[i],
        }
    }

    /// Fingerprint log-likelihood score `b . z` of candidate `i`.
    pub fn score(&self, i: usize, z: &[f32]) -> f32 {
        let fp = &self.map[self.fp.0 + i * self.fp_bytes..self.fp.0 + (i + 1) * self.fp_bytes];
        let mut s = 0f32;
        for (k, &byte) in fp.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            for bit in 0..8 {
                // numpy packbits: most significant bit first
                if byte & (0x80 >> bit) != 0 {
                    if let Some(v) = z.get(k * 8 + bit) {
                        s += v;
                    }
                }
            }
        }
        s
    }

    /// Prior features of candidate `i` (empty without a prior section).
    pub fn prior_features(&self, i: usize) -> &[f32] {
        match self.prior {
            Some((off, len)) => {
                let all: &[f32] = bytemuck::cast_slice(&self.map[off..off + len]);
                let k = self.prior_names.len();
                &all[i * k..(i + 1) * k]
            }
            None => &[],
        }
    }

    /// Weights for this file's prior features, matched by name (missing
    /// names weigh 0).
    pub fn prior_weights(&self, named: &[(String, f32)]) -> Vec<f32> {
        self.prior_names.iter().map(|n| named.iter().find(|(m, _)| m == n).map_or(0.0, |x| x.1)).collect()
    }

    /// Candidates within `ppm` of `neutral_mass`, best first.
    pub fn rank(&self, neutral_mass: f64, ppm: f64, z: &[f32]) -> Vec<(usize, f32)> {
        self.rank_with(neutral_mass, ppm, z, 1.0, &[]).into_iter().map(|r| (r.index, r.fingerprint)).collect()
    }

    /// Candidates within `ppm` of `neutral_mass`, ranked by `scale * (b .
    /// z) + prior . weights`, best first, with the softmax probability of
    /// each over the candidates.
    pub fn rank_with(&self, neutral_mass: f64, ppm: f64, z: &[f32], scale: f32, weights: &[f32]) -> Vec<Ranked> {
        let tol = neutral_mass * ppm * 1e-6;
        let mut v: Vec<Ranked> = self
            .in_mass_range(neutral_mass - tol, neutral_mass + tol)
            .map(|i| {
                let fingerprint = self.score(i, z);
                let prior: f32 = self.prior_features(i).iter().zip(weights).map(|(f, w)| f * w).sum();
                Ranked { index: i, fingerprint, explained: 0.0, prior, total: scale * fingerprint + prior, probability: 0.0 }
            })
            .collect();
        sort_and_normalise(&mut v);
        v
    }
}

/// Sort best first and set the softmax probabilities of the totals.
pub fn sort_and_normalise(v: &mut [Ranked]) {
    v.sort_by(|a, b| b.total.total_cmp(&a.total).then(a.index.cmp(&b.index)));
    if let Some(top) = v.first().map(|r| r.total as f64) {
        let sum: f64 = v.iter().map(|r| (r.total as f64 - top).exp()).sum();
        for r in v.iter_mut() {
            r.probability = ((r.total as f64 - top).exp() / sum) as f32;
        }
    }
}

/// Weights of the ranking: `score_scale * fingerprint + explained_weight *
/// explained + prior . prior` (prior weights in the candidate file's
/// feature order).
#[derive(Debug, Clone)]
pub struct Ranker {
    pub score_scale: f32,
    pub explained_weight: f32,
    pub prior: Vec<f32>,
}

impl Ranker {
    /// The model's fitted ranker for this candidate file; without the prior
    /// if `use_prior` is false.
    pub fn new(model: &Model, cands: &Candidates, use_prior: bool) -> Self {
        let prior = if use_prior { cands.prior_weights(&model.prior_weights) } else { vec![0.0; cands.prior_names.len()] };
        Self { score_scale: model.score_scale, explained_weight: model.explained_weight, prior }
    }

    /// Raw components only: scale 1, no explained or prior terms.
    pub fn raw(cands: &Candidates) -> Self {
        Self { score_scale: 1.0, explained_weight: 0.0, prior: vec![0.0; cands.prior_names.len()] }
    }
}

/// Recompute the totals of ranked candidates under another ranker (the
/// components are kept), re-sort and renormalise.
pub fn rescore(v: &mut [Ranked], cands: &Candidates, ranker: &Ranker) {
    for r in v.iter_mut() {
        let prior: f32 = cands.prior_features(r.index).iter().zip(&ranker.prior).map(|(f, w)| f * w).sum();
        r.prior = prior;
        r.total = ranker.score_scale * r.fingerprint + ranker.explained_weight * r.explained + prior;
    }
    sort_and_normalise(v);
}

fn softplus(z: f32) -> f32 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

/// Indices of the (at most) 64 most intense peaks, as the model sees them.
fn top_peaks(peaks: &[(f32, f32)]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    if peaks.len() > 64 {
        order.sort_by(|&a, &b| peaks[b].1.total_cmp(&peaks[a].1));
        order.truncate(64);
    }
    order
}

/// Rank the candidates within `ppm` of `neutral_mass` for one feature:
/// `spectra` are its cleaned MS2 spectra (precursor m/z, peaks) of ion
/// type `ion`. Candidates are grouped by formula; for each formula the
/// fragments are annotated with subformulas of its precursor ion, the
/// model is run with that formula (if it takes one) and the logits are
/// averaged over the spectra. Each candidate gets the fingerprint
/// log-likelihood under its formula, the explained share (averaged over
/// the spectra), its prior, and the total of `ranker`.
#[allow(clippy::too_many_arguments)]
pub fn rank_query(
    model: &Model,
    cands: &Candidates,
    spectra: &[(f64, Vec<(f32, f32)>)],
    ion: &crate::formula_score::IonType,
    instrument: Instrument,
    polarity: i8,
    neutral_mass: f64,
    ppm: f64,
    ranker: &Ranker,
    tol: FragmentTolerance,
) -> Vec<Ranked> {
    let spectra: Vec<&(f64, Vec<(f32, f32)>)> = spectra.iter().filter(|s| !s.1.is_empty()).collect();
    if spectra.is_empty() {
        return Vec::new();
    }
    let t = neutral_mass * ppm * 1e-6;
    let range = cands.in_mass_range(neutral_mass - t, neutral_mass + t);
    let mut by_formula: HashMap<&str, Vec<usize>> = HashMap::new();
    for i in range {
        by_formula.entry(cands.get(i).formula).or_default().push(i);
    }
    let average = |zs: Vec<Vec<f32>>| -> Vec<f32> {
        let n = zs.len() as f32;
        let mut z = vec![0f32; model.n_bits];
        for l in zs {
            for (a, b) in z.iter_mut().zip(l) {
                *a += b / n;
            }
        }
        z
    };
    let mut plain: Option<Vec<f32>> = None;
    let mut out = Vec::new();
    for (formula, members) in by_formula {
        let ion_formula = Formula::parse(formula).map(|f| ion.ion_formula(&f)).filter(|f| f.is_valid() && !f.is_empty());
        let (z, explained) = match &ion_formula {
            Some(fi) => {
                let mut expl = 0f32;
                let mut zs = Vec::new();
                for (prec, peaks) in &spectra {
                    let a = annotate_fragments(fi, ion.charge, peaks, tol);
                    let top = top_peaks(peaks);
                    let w: Vec<f32> = top.iter().map(|&k| peaks[k].1.max(0.0).sqrt()).collect();
                    let sw: f32 = w.iter().sum();
                    if sw > 0.0 {
                        expl += top.iter().zip(&w).filter(|(k, _)| a[**k].is_some()).map(|(_, w)| w).sum::<f32>() / sw;
                    }
                    if model.uses_formula() {
                        zs.push(model.logits_with(*prec, peaks, &ion.name, instrument, polarity, Some((fi, &a))));
                    }
                }
                let z = if model.uses_formula() {
                    average(zs)
                } else {
                    plain.get_or_insert_with(|| average(spectra.iter().map(|(p, pk)| model.logits(*p, pk, &ion.name, instrument, polarity)).collect())).clone()
                };
                (z, expl / spectra.len() as f32)
            }
            None => (
                plain.get_or_insert_with(|| average(spectra.iter().map(|(p, pk)| model.logits(*p, pk, &ion.name, instrument, polarity)).collect())).clone(),
                0.0,
            ),
        };
        let sp: f32 = z.iter().map(|&v| softplus(v)).sum();
        for i in members {
            let fingerprint = cands.score(i, &z) - sp;
            let prior: f32 = cands.prior_features(i).iter().zip(&ranker.prior).map(|(f, w)| f * w).sum();
            let total = ranker.score_scale * fingerprint + ranker.explained_weight * explained + prior;
            out.push(Ranked { index: i, fingerprint, explained, prior, total, probability: 0.0 });
        }
    }
    sort_and_normalise(&mut out);
    out
}

/// Fragment tolerance for subformula annotation: `ppm`, but at least
/// `min_da`.
#[derive(Debug, Clone, Copy)]
pub struct FragmentTolerance {
    pub ppm: f64,
    pub min_da: f64,
}

impl Default for FragmentTolerance {
    fn default() -> Self {
        Self { ppm: 15.0, min_da: 0.003 }
    }
}

/// The subformula of `ion` (the precursor ion's elemental composition,
/// charge `charge`) closest in mass to each fragment, within the tolerance;
/// radical and even-electron fragment ions alike (RDBE >= -0.5). None
/// where no subformula fits.
pub fn annotate_fragments(ion: &Formula, charge: i32, peaks: &[(f32, f32)], tol: FragmentTolerance) -> Vec<Option<Formula>> {
    let z = if charge < 0 { -1.0 } else { 1.0 };
    let mut buf = Vec::new();
    peaks
        .iter()
        .map(|&(mz, _)| {
            let mass = mz as f64 + z * ELECTRON;
            let t = (mass * tol.ppm * 1e-6).max(tol.min_da);
            buf.clear();
            decompose(mass, t, ion, -0.5, &mut buf);
            buf.iter().min_by(|a, b| (a.mass() - mass).abs().total_cmp(&(b.mass() - mass).abs())).cloned()
        })
        .collect()
}

/// Clean a query spectrum as for library search and training.
pub fn clean_query(precursor_mz: f64, peaks: impl IntoIterator<Item = (f64, f32)>) -> Vec<(f32, f32)> {
    AnnotateParams::default().clean(precursor_mz, peaks)
}

/// Check the forward pass against reference logits from
/// `structure_model.py export --data` (`check.tsv`: precursor, adduct,
/// instrument class, polarity, peaks `mz:int;...`, logits): the largest
/// absolute difference.
pub fn check_reference(model: &Model, check_tsv: &Path) -> io::Result<f32> {
    let text = std::fs::read_to_string(check_tsv)?;
    let mut worst = 0f32;
    for line in text.lines() {
        let w: Vec<&str> = line.split('\t').collect();
        if w.len() < 6 {
            continue;
        }
        let prec: f64 = w[0].parse().map_err(|_| bad("precursor"))?;
        let inst = match w[2] {
            "1" => Instrument::Orbitrap,
            "2" => Instrument::Tof,
            "3" => Instrument::IonTrap,
            _ => Instrument::Other,
        };
        let pol: i8 = w[3].parse().map_err(|_| bad("polarity"))?;
        let peaks: Vec<(f32, f32)> = w[4]
            .split(';')
            .filter_map(|p| {
                let (m, i) = p.split_once(':')?;
                Some((m.parse().ok()?, i.parse().ok()?))
            })
            .collect();
        let want: Vec<f32> = w[5].split(',').filter_map(|v| v.parse().ok()).collect();
        let ion = w.get(6).and_then(|s| Formula::parse(s));
        let frags: Vec<Option<Formula>> = match (&ion, w.get(7)) {
            (Some(_), Some(pf)) => pf.split(';').map(Formula::parse).collect(),
            _ => Vec::new(),
        };
        let z = model.logits_with(prec, &peaks, w[1], inst, pol, ion.as_ref().map(|f| (f, frags.as_slice())));
        let d = z.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        if std::env::var_os("STRUCTURE_CHECK_VERBOSE").is_some() {
            eprintln!("{prec} {}: {d:.2e}", peaks.len());
        }
        worst = worst.max(d);
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A candidate file in the layout `structure_model.py candidates` writes.
    fn write_candidates(path: &Path, rows: &[(&str, f64, &[usize])], n_bits: usize, prior: Option<&[f32]>) {
        let fp_bytes = n_bits.div_ceil(8);
        let mass: Vec<u8> = rows.iter().flat_map(|r| r.1.to_le_bytes()).collect();
        let mut fp = vec![0u8; rows.len() * fp_bytes];
        for (i, r) in rows.iter().enumerate() {
            for &b in r.2 {
                fp[i * fp_bytes + b / 8] |= 0x80 >> (b % 8);
            }
        }
        let mut strings = Vec::new();
        let mut offs = vec![0u64];
        for r in rows {
            for f in [r.0, "name", "C", "CH4", "test"] {
                strings.extend_from_slice(f.as_bytes());
                offs.push(strings.len() as u64);
            }
        }
        let offs: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
        let mut secs = vec![("mass", mass), ("fp", fp), ("offsets", offs), ("strings", strings)];
        if let Some(p) = prior {
            secs.push(("prior", p.iter().flat_map(|v| v.to_le_bytes()).collect()));
        }
        let shift = 1024;
        let mut head = format!("format massmetab-candidates 1\nn {}\nn_bits {n_bits}\nfp_bytes {fp_bytes}\n", rows.len());
        if prior.is_some() {
            head += "prior_features log_pubmed in_coconut\n";
        }
        let mut off = 0usize;
        for (name, b) in &secs {
            off = off.div_ceil(64) * 64;
            head += &format!("section {name} {} {}\n", off + shift, b.len());
            off += b.len();
        }
        let mut out = b"MSCAND01".to_vec();
        out.extend((head.len() as u64).to_le_bytes());
        out.extend(head.as_bytes());
        out.resize(shift, 0);
        for (_, b) in &secs {
            out.resize((out.len() - shift).div_ceil(64) * 64 + shift, 0);
            out.extend(b);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn candidates_ranked_by_fingerprint_within_mass_window() {
        let dir = std::env::temp_dir().join(format!("mscand-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.mscand");
        let rows: [(&str, f64, &[usize]); 4] =
            [("A", 100.0, &[0, 3]), ("B", 200.0, &[1, 9]), ("C", 200.0004, &[0, 9, 10]), ("D", 300.0, &[1])];
        write_candidates(&path, &rows, 11, None);
        let c = Candidates::open(&path).unwrap();
        assert_eq!(c.len(), 4);
        assert_eq!(c.get(2).inchikey, "C");
        assert_eq!(c.get(2).formula, "CH4");
        let z = [1.0, -1.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5];
        assert_eq!(c.score(0, &z), 6.0);
        assert_eq!(c.score(1, &z), 1.0);
        assert_eq!(c.score(2, &z), 3.5);
        // 200 +- 5 ppm (1 mDa): B and C, C first
        let r = c.rank(200.0002, 5.0, &z);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 1]);
        assert!(c.rank(150.0, 5.0, &z).is_empty());
        assert!(c.prior_features(0).is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prior_reorders_and_probabilities_sum_to_one() {
        let dir = std::env::temp_dir().join(format!("mscand-prior-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.mscand");
        let rows: [(&str, f64, &[usize]); 2] = [("B", 200.0, &[1, 9]), ("C", 200.0004, &[0, 9, 10])];
        // log_pubmed, in_coconut per candidate
        write_candidates(&path, &rows, 11, Some(&[5.0, 0.0, 0.0, 1.0]));
        let c = Candidates::open(&path).unwrap();
        assert_eq!(c.prior_features(1), &[0.0, 1.0]);
        let w = c.prior_weights(&[("in_coconut".into(), -1.0), ("log_pubmed".into(), 0.5), ("unknown".into(), 9.0)]);
        assert_eq!(w, vec![0.5, -1.0]);
        let z = [1.0, -1.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5];
        // fingerprint alone: C (3.5) over B (1.0)
        let r = c.rank_with(200.0002, 5.0, &z, 1.0, &[0.0, 0.0]);
        assert_eq!(r[0].index, 1);
        // with the prior: B 1.0 + 2.5 = 3.5, C 3.5 - 1 = 2.5
        let r = c.rank_with(200.0002, 5.0, &z, 1.0, &w);
        assert_eq!(r[0].index, 0);
        assert!((r[0].total - 3.5).abs() < 1e-6 && (r[1].total - 2.5).abs() < 1e-6);
        let p: f32 = r.iter().map(|x| x.probability).sum();
        assert!((p - 1.0).abs() < 1e-6);
        assert!((r[0].probability - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-6);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rescore_combines_components() {
        let dir = std::env::temp_dir().join(format!("mscand-rescore-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.mscand");
        let rows: [(&str, f64, &[usize]); 2] = [("B", 200.0, &[1]), ("C", 200.0004, &[0])];
        write_candidates(&path, &rows, 11, Some(&[1.0, 0.0, 0.0, 0.0]));
        let c = Candidates::open(&path).unwrap();
        let r = |index, fingerprint, explained| Ranked { index, fingerprint, explained, prior: 0.0, total: 0.0, probability: 0.0 };
        let mut v = vec![r(0, -10.0, 0.2), r(1, -8.0, 0.9)];
        rescore(&mut v, &c, &Ranker { score_scale: 0.5, explained_weight: 0.0, prior: vec![0.0, 0.0] });
        assert_eq!(v[0].index, 1); // -4 against -5
        rescore(&mut v, &c, &Ranker { score_scale: 0.5, explained_weight: 0.0, prior: vec![2.0, 0.0] });
        assert_eq!(v[0].index, 0); // -5 + 2 = -3 against -4
        rescore(&mut v, &c, &Ranker { score_scale: 0.5, explained_weight: 2.0, prior: vec![2.0, 0.0] });
        // candidate 0: -5 + 0.4 + 2 = -2.6; candidate 1: -4 + 1.8 = -2.2
        assert_eq!(v[0].index, 1);
        assert!((v[0].total + 2.2).abs() < 1e-5 && (v[1].total + 2.6).abs() < 1e-5);
        assert!((v[0].probability - 1.0 / (1.0 + (-0.4f32).exp())).abs() < 1e-5);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6 && (softplus(30.0) - 30.0).abs() < 1e-5 && softplus(-30.0) < 1e-12);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fragments_annotated_with_subformulas() {
        use crate::formula::ELECTRON;
        let ion = Formula::parse("C6H13O6").unwrap(); // [glucose+H]+
        let mz = |s: &str| (Formula::parse(s).unwrap().mass() - ELECTRON) as f32;
        let peaks = [(mz("C6H11O5"), 1.0), (mz("C5H7O3") + 0.001, 0.5), (mz("C3H5O2"), 0.2), (300.123, 0.1), (mz("C2H5Cl"), 0.1)];
        let a = annotate_fragments(&ion, 1, &peaks, FragmentTolerance::default());
        let h: Vec<String> = a.iter().map(|f| f.as_ref().map_or(String::new(), |f| f.hill())).collect();
        assert_eq!(h, vec!["C6H11O5", "C5H7O3", "C3H5O2", "", ""]);
        // negative mode: [M-H]- fragments
        let ion = Formula::parse("C6H11O6").unwrap();
        let neg = [((Formula::parse("C2H3O2").unwrap().mass() + ELECTRON) as f32, 1.0)];
        assert_eq!(annotate_fragments(&ion, -1, &neg, FragmentTolerance::default())[0].as_ref().unwrap().hill(), "C2H3O2");
    }

    #[test]
    fn gelu_matches_reference() {
        // torch.nn.functional.gelu at a few points
        for (x, y) in [(-3.0f32, -0.004_049_7), (-1.0, -0.158_655_3), (0.0, 0.0), (0.5, 0.345_731_1), (2.0, 1.954_5)] {
            assert!((gelu(x) - y).abs() < 1e-4, "{x}: {} vs {y}", gelu(x));
        }
    }
}
