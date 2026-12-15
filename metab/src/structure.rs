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
        Ok(Self { n_frag, n_loss, frag_bin, n_bits, adducts, mass_bin, score_scale, prior_weights, t })
    }

    /// Fingerprint logits for a cleaned spectrum (see
    /// [`AnnotateParams::clean`]) of precursor `precursor_mz`.
    pub fn logits(&self, precursor_mz: f64, peaks: &[(f32, f32)], adduct: &str, instrument: Instrument, polarity: i8) -> Vec<f32> {
        // the 64 most intense peaks, intensities summing to 1 (as exported for training)
        let mut p: Vec<(f32, f32)> = peaks.to_vec();
        if p.len() > 64 {
            p.sort_by(|a, b| b.1.total_cmp(&a.1));
            p.truncate(64);
        }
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
    pub fingerprint: f32,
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
                Ranked { index: i, fingerprint, prior, total: scale * fingerprint + prior, probability: 0.0 }
            })
            .collect();
        v.sort_by(|a, b| b.total.total_cmp(&a.total).then(a.index.cmp(&b.index)));
        if let Some(top) = v.first().map(|r| r.total as f64) {
            let sum: f64 = v.iter().map(|r| (r.total as f64 - top).exp()).sum();
            for r in &mut v {
                r.probability = ((r.total as f64 - top).exp() / sum) as f32;
            }
        }
        v
    }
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
        let z = model.logits(prec, &peaks, w[1], inst, pol);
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
    fn gelu_matches_reference() {
        // torch.nn.functional.gelu at a few points
        for (x, y) in [(-3.0f32, -0.004_049_7), (-1.0, -0.158_655_3), (0.0, 0.0), (0.5, 0.345_731_1), (2.0, 1.954_5)] {
            assert!((gelu(x) - y).abs() < 1e-4, "{x}: {} vs {y}", gelu(x));
        }
    }
}
