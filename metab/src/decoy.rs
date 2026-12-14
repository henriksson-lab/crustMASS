//! Decoy spectral libraries and annotation false discovery rates.
//!
//! Decoys follow Scheubert, K. et al. Significance estimation for large
//! scale metabolomics annotations by spectral matching. Nature
//! Communications 8, 1494 (2017), from the paper only (its software,
//! passatuto, is GPL-3.0 and was not read):
//!
//! - [`DecoyMethod::Naive`]: fragment m/z drawn at random from all fragments
//!   of the library (same polarity).
//! - [`DecoyMethod::Spectrum`]: the spectrum-based method. Starting from the
//!   precursor, each peak added to the decoy looks up the library spectra
//!   that contain its m/z and adds 5 of their fragments, drawn at random, to
//!   a candidate set; the next decoy peak is drawn from the candidates. This
//!   imitates fragmentation cascades with fragments that co-occur in real
//!   spectra. Spectra of the target's own compound are not used.
//! - [`DecoyMethod::Mirror`]: each fragment m becomes the ion of its neutral
//!   loss, `precursor - m + proton` (minus the proton in negative mode). A
//!   tree-free relative of the paper's re-rooted fragmentation trees, which
//!   need formula-annotated trees and are not implemented.
//!
//! Decoys are made from the cleaned target spectra (as indexed for search):
//! same precursor m/z, the same number of peaks, and the target's
//! intensities (in random order for the sampled methods), so decoys and
//! targets have identical spectral entropy and entropy weighting. Decoy
//! peaks are at least `min_diff_da` apart and below the precursor removal
//! limit, so cleaning leaves them unchanged. Generation is deterministic
//! for a seed (splitmix64, one stream per spectrum).
//!
//! False discovery rates from the best target and best decoy score of each
//! query ([`QValues`]):
//!
//! - [`FdrMethod::Concatenated`]: target-decoy competition (Elias and Gygi
//!   2007): each query keeps its better hit; at a score threshold,
//!   FDR = (decoy winners + 1) / target winners (the +1 of He et al. 2015 and
//!   Levitsky et al. 2017 makes the estimate conservative for few hits).
//! - [`FdrMethod::Separate`]: separate target and decoy searches (Kall et
//!   al. 2008), as in Scheubert et al.: FDR = pi0 * decoy hits / target hits,
//!   where pi0, the fraction of queries whose best target hit is wrong, is
//!   estimated with Storey's method from decoy-based p-values (the paper
//!   uses an empirical Bayes mixture model for it).
//!
//! The q-value of a score is the smallest FDR over all thresholds that
//! accept it.

use rayon::prelude::*;

use crate::entropy::Peaks;

/// splitmix64 (Steele, Lea and Flood 2014).
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n > 0`), by multiply-shift.
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

/// How decoy spectra are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoyMethod {
    Naive,
    Spectrum,
    Mirror,
}

impl DecoyMethod {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "naive" => Some(Self::Naive),
            "spectrum" | "spectrum-based" => Some(Self::Spectrum),
            "mirror" => Some(Self::Mirror),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Naive => "naive",
            Self::Spectrum => "spectrum",
            Self::Mirror => "mirror",
        }
    }
}

/// Decoy generation parameters.
#[derive(Debug, Clone)]
pub struct DecoyParams {
    pub method: DecoyMethod,
    pub seed: u64,
    /// Decoy peaks are at least this far apart, Da (the cleaning merge
    /// distance, so that the decoy survives cleaning unchanged).
    pub min_diff_da: f64,
    /// Decoy peaks stay at or below precursor m/z minus this (the precursor
    /// removal of cleaning; negative: up to the precursor m/z).
    pub precursor_removal_da: f64,
    /// Spectrum-based method: m/z tolerance for "spectra containing this
    /// peak", ppm (5 in the paper) ...
    pub lookup_ppm: f64,
    /// ... and at least this, Da (library m/z are often given to 4 decimals).
    pub lookup_da: f64,
    /// Spectrum-based method: candidates added per decoy peak.
    pub candidates_per_peak: usize,
    /// Charge sign of the spectra (+1 / -1), for the mirror method.
    pub polarity: i8,
}

impl Default for DecoyParams {
    fn default() -> Self {
        Self {
            method: DecoyMethod::Spectrum,
            seed: 0x5EED_DEC0,
            min_diff_da: 0.05,
            precursor_removal_da: 1.6,
            lookup_ppm: 5.0,
            lookup_da: 0.001,
            candidates_per_peak: 5,
            polarity: 1,
        }
    }
}

/// Proton mass, Da.
pub const PROTON: f64 = 1.007_276_47;

/// Compound key of a library entry: the first InChIKey block (2D
/// structure), else the lower-case name; empty when neither is known.
pub fn compound_key(inchikey: &str, name: &str) -> String {
    let k = inchikey.trim();
    if k.len() >= 14 {
        k[..14].to_ascii_uppercase()
    } else {
        name.trim().to_ascii_lowercase()
    }
}

/// Library fragments for drawing decoy peaks.
struct Pool<'a> {
    spectra: &'a [(f64, Peaks)],
    /// All fragment m/z, ascending.
    frag: Vec<f32>,
    /// (m/z, spectrum) of every fragment and of every precursor, ascending.
    occ: Vec<(f32, u32)>,
    max_len: usize,
}

impl<'a> Pool<'a> {
    fn new(spectra: &'a [(f64, Peaks)]) -> Self {
        let mut frag: Vec<f32> = spectra.iter().flat_map(|s| s.1.iter().map(|x| x.0)).collect();
        frag.sort_by(f32::total_cmp);
        let mut occ: Vec<(f32, u32)> = spectra
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.1.iter().map(move |x| (x.0, i as u32)).chain(std::iter::once((s.0 as f32, i as u32))))
            .collect();
        occ.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let max_len = spectra.iter().map(|s| s.1.len()).max().unwrap_or(0);
        Self { spectra, frag, occ, max_len }
    }
}

/// A decoy under construction.
struct Draft {
    mz: Vec<f32>,
    max_mz: f32,
    min_diff: f32,
}

impl Draft {
    fn ok(&self, m: f32) -> bool {
        m > 0.0 && m <= self.max_mz && self.mz.iter().all(|&x| (x - m).abs() >= self.min_diff)
    }

    fn try_add(&mut self, m: f32) -> bool {
        let ok = self.ok(m);
        if ok {
            self.mz.push(m);
        }
        ok
    }
}

fn naive_peak(pool: &Pool, d: &mut Draft, rng: &mut SplitMix64) -> bool {
    let upper = pool.frag.partition_point(|&m| m <= d.max_mz);
    if upper == 0 {
        return false;
    }
    (0..64).any(|_| d.try_add(pool.frag[rng.below(upper)]))
}

fn max_mz(precursor: f64, p: &DecoyParams) -> f32 {
    if p.precursor_removal_da >= 0.0 {
        (precursor - p.precursor_removal_da) as f32
    } else {
        precursor as f32
    }
}

/// Decoy m/z values for target `k` (not yet paired with intensities).
fn draw(k: usize, pool: &Pool, compound: &[u32], p: &DecoyParams, rng: &mut SplitMix64) -> Vec<f32> {
    let (prec, peaks) = &pool.spectra[k];
    let n = peaks.len();
    let mut d = Draft {
        mz: Vec::with_capacity(n),
        max_mz: max_mz(*prec, p),
        min_diff: p.min_diff_da as f32,
    };
    match p.method {
        DecoyMethod::Naive => while d.mz.len() < n && naive_peak(pool, &mut d, rng) {},
        DecoyMethod::Spectrum => {
            let own = compound.get(k).copied().unwrap_or(u32::MAX);
            let mut cand: Vec<f32> = Vec::new();
            let mut frontier = *prec as f32;
            while d.mz.len() < n {
                // candidates from spectra that contain the newest decoy peak
                let tol = (frontier as f64 * p.lookup_ppm * 1e-6).max(p.lookup_da) as f32;
                let a = pool.occ.partition_point(|x| x.0 < frontier - tol);
                let b = pool.occ.partition_point(|x| x.0 <= frontier + tol);
                if b > a {
                    for _ in 0..p.candidates_per_peak {
                        // every fragment of those spectra equally likely:
                        // a spectrum by rejection on its peak count, then a peak
                        for _ in 0..64 {
                            let s = pool.occ[a + rng.below(b - a)].1 as usize;
                            let c = compound.get(s).copied().unwrap_or(u32::MAX);
                            if s == k || (own != u32::MAX && c == own) {
                                continue;
                            }
                            let sp = &pool.spectra[s].1;
                            if sp.is_empty() || rng.below(pool.max_len) >= sp.len() {
                                continue;
                            }
                            cand.push(sp[rng.below(sp.len())].0);
                            break;
                        }
                    }
                }
                let mut added = false;
                while !cand.is_empty() {
                    let m = cand.swap_remove(rng.below(cand.len()));
                    if d.try_add(m) {
                        frontier = m;
                        added = true;
                        break;
                    }
                }
                if !added {
                    // no usable co-occurring fragment: fall back to a naive draw
                    if !naive_peak(pool, &mut d, rng) {
                        break;
                    }
                    frontier = *d.mz.last().unwrap();
                }
            }
        }
        DecoyMethod::Mirror => {
            let h = if p.polarity < 0 { -PROTON } else { PROTON };
            for &(m, _) in peaks {
                let mm = (*prec - m as f64 + h) as f32;
                if !d.try_add(mm) {
                    d.try_add(m);
                }
            }
        }
    }
    d.mz
}

/// One decoy per cleaned target spectrum (`(precursor m/z, peaks)`, peaks
/// sorted by m/z), in the same order. `compound` gives a compound id per
/// target (`u32::MAX`: unknown); the spectrum-based method does not draw
/// from spectra of the target's compound. The pool of fragments is `spectra`
/// itself, so pass the targets of one polarity.
pub fn make_decoys(spectra: &[(f64, Peaks)], compound: &[u32], p: &DecoyParams) -> Vec<(f64, Peaks)> {
    let pool = Pool::new(spectra);
    (0..spectra.len())
        .into_par_iter()
        .map(|k| {
            let mut rng = SplitMix64::new(p.seed ^ (k as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
            rng.next_u64();
            let (prec, peaks) = &spectra[k];
            let mz = draw(k, &pool, compound, p, &mut rng);
            let mut ints: Vec<f32> = peaks.iter().map(|x| x.1).collect();
            if p.method == DecoyMethod::Mirror && mz.len() == ints.len() {
                // mirrored peaks keep their own intensity
            } else {
                rng.shuffle(&mut ints);
            }
            ints.truncate(mz.len());
            let s: f32 = ints.iter().sum();
            let mut out: Peaks = mz.into_iter().zip(ints.into_iter().map(|i| i / s)).collect();
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
            (*prec, out)
        })
        .collect()
}

/// Compound ids for [`make_decoys`] from compound keys (equal keys, equal
/// ids; empty keys unknown).
pub fn compound_ids<'a>(keys: impl IntoIterator<Item = &'a str>) -> Vec<u32> {
    let mut map = std::collections::HashMap::new();
    keys.into_iter()
        .map(|k| {
            if k.is_empty() {
                return u32::MAX;
            }
            let n = map.len() as u32;
            *map.entry(k.to_string()).or_insert(n)
        })
        .collect()
}

/// How false discovery rates are estimated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FdrMethod {
    /// Target-decoy competition with the +1 correction.
    Concatenated,
    /// Separate searches, FDR scaled by a Storey pi0 estimate.
    Separate,
    /// Separate searches with pi0 = 1.
    SeparateNoPi0,
}

impl FdrMethod {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "concatenated" | "tdc" | "competition" => Some(Self::Concatenated),
            "separate" => Some(Self::Separate),
            "separate-nopi0" => Some(Self::SeparateNoPi0),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Concatenated => "concatenated",
            Self::Separate => "separate",
            Self::SeparateNoPi0 => "separate-nopi0",
        }
    }
}

/// Best target and best decoy score of one query (`f32::NEG_INFINITY` for
/// no hit).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QueryScores {
    pub target: f32,
    pub decoy: f32,
}

impl QueryScores {
    /// Concatenated competition: the decoy wins ties.
    pub fn decoy_wins(&self) -> bool {
        self.decoy >= self.target
    }

    pub fn best(&self) -> f32 {
        self.target.max(self.decoy)
    }
}

/// A q-value function of the score, estimated from the best target and
/// decoy scores of a set of queries.
#[derive(Debug, Clone, Default)]
pub struct QValues {
    /// Distinct thresholds, descending.
    pub thresholds: Vec<f32>,
    /// q-value at each threshold.
    pub q: Vec<f64>,
    /// pi0 used (1 for the competition).
    pub pi0: f64,
}

impl QValues {
    pub fn new(queries: &[QueryScores], method: FdrMethod) -> Self {
        match method {
            FdrMethod::Concatenated => Self::concatenated(queries),
            FdrMethod::Separate | FdrMethod::SeparateNoPi0 => {
                // queries with a target hit: those without one are not tested
                let (t, d): (Vec<f32>, Vec<f32>) = queries.iter().filter(|q| q.target > f32::NEG_INFINITY).map(|q| (q.target, q.decoy)).unzip();
                let pi0 = if method == FdrMethod::Separate { storey_pi0(&t, &d, 0.5) } else { 1.0 };
                Self::separate(&t, &d, pi0)
            }
        }
    }

    /// Target-decoy competition: FDR(s) = (D(s) + 1) / T(s) over the winners
    /// with score >= s, capped at 1.
    pub fn concatenated(queries: &[QueryScores]) -> Self {
        let mut w: Vec<(f32, bool)> = queries
            .iter()
            .filter(|q| q.best() > f32::NEG_INFINITY)
            .map(|q| (q.best(), q.decoy_wins()))
            .collect();
        w.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut t, mut d) = (0usize, 0usize);
        let mut thresholds = Vec::new();
        let mut fdr = Vec::new();
        let mut i = 0;
        while i < w.len() {
            let s = w[i].0;
            while i < w.len() && w[i].0 == s {
                if w[i].1 {
                    d += 1;
                } else {
                    t += 1;
                }
                i += 1;
            }
            thresholds.push(s);
            fdr.push(((d + 1) as f64 / t.max(1) as f64).min(1.0));
        }
        Self::finish(thresholds, fdr, 1.0)
    }

    /// Separate searches: FDR(s) = pi0 * D(s) / T(s), with D and T the
    /// queries whose best decoy (target) score is >= s. Every query is
    /// searched against both libraries, which have one decoy per target.
    pub fn separate(target: &[f32], decoy: &[f32], pi0: f64) -> Self {
        let mut t: Vec<f32> = target.iter().copied().filter(|x| *x > f32::NEG_INFINITY).collect();
        let mut d: Vec<f32> = decoy.iter().copied().filter(|x| *x > f32::NEG_INFINITY).collect();
        t.sort_by(|a, b| b.total_cmp(a));
        d.sort_by(|a, b| b.total_cmp(a));
        let mut thresholds = Vec::new();
        let mut fdr = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < t.len() {
            let s = t[i];
            while i < t.len() && t[i] == s {
                i += 1;
            }
            while j < d.len() && d[j] >= s {
                j += 1;
            }
            thresholds.push(s);
            fdr.push((pi0 * j as f64 / i as f64).min(1.0));
        }
        Self::finish(thresholds, fdr, pi0)
    }

    fn finish(thresholds: Vec<f32>, mut fdr: Vec<f64>, pi0: f64) -> Self {
        // q at threshold k: min FDR over k and all lower thresholds
        for k in (0..fdr.len().saturating_sub(1)).rev() {
            fdr[k] = fdr[k].min(fdr[k + 1]);
        }
        Self { thresholds, q: fdr, pi0 }
    }

    /// q-value of a hit with score `s`: the smallest FDR of a threshold
    /// that accepts it. Scores above all thresholds take the q-value of the
    /// highest one; with no queries, 1.
    pub fn q(&self, s: f32) -> f64 {
        if self.q.is_empty() {
            return 1.0;
        }
        // last threshold >= s
        let k = self.thresholds.partition_point(|&x| x >= s);
        self.q[k.saturating_sub(1)]
    }

    /// Lowest score with q-value <= `alpha` (`None`: none).
    pub fn threshold(&self, alpha: f64) -> Option<f32> {
        let k = self.q.iter().rposition(|&q| q <= alpha)?;
        Some(self.thresholds[k])
    }
}

/// Storey's pi0 with decoy-based p-values: p_i = (#decoys >= t_i + 1) /
/// (n_d + 1), pi0 = #{p_i > lambda} / ((1 - lambda) n_t), at most 1.
/// Pass the queries with a target hit; their decoy scores are the null
/// sample (no decoy hit, `NEG_INFINITY`, is below every target score).
pub fn storey_pi0(target: &[f32], decoy: &[f32], lambda: f64) -> f64 {
    if target.is_empty() {
        return 1.0;
    }
    let mut d: Vec<f32> = decoy.to_vec();
    d.sort_by(f32::total_cmp);
    let nd = d.len();
    let above = target
        .iter()
        .filter(|&&t| {
            let ge = nd - d.partition_point(|&x| x < t);
            (ge + 1) as f64 / (nd + 1) as f64 > lambda
        })
        .count();
    (above as f64 / ((1.0 - lambda) * target.len() as f64)).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entropy::{clean_spectrum, spectral_entropy, CleanParams};

    fn q(t: f32, d: f32) -> QueryScores {
        QueryScores { target: t, decoy: d }
    }

    #[test]
    fn concatenated_qvalues_by_hand() {
        // winners by score: T 0.9, T 0.8, D 0.7, T 0.6, T 0.5, D 0.4
        let qs = [
            q(0.9, 0.1),
            q(0.2, 0.7),
            q(0.8, 0.3),
            q(0.6, 0.6 - 1e-3),
            q(0.5, f32::NEG_INFINITY),
            q(0.3, 0.4),
        ];
        let v = QValues::concatenated(&qs);
        assert_eq!(v.thresholds, vec![0.9, 0.8, 0.7, 0.6, 0.5, 0.4]);
        // FDR: 1/1, 1/2, 2/2, 2/3, 2/4, 3/4; q = suffix min
        let want = [0.5, 0.5, 0.5, 0.5, 0.5, 0.75];
        for (a, b) in v.q.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{:?}", v.q);
        }
        assert_eq!(v.q(0.95), 0.5);
        assert_eq!(v.q(0.55), 0.5);
        assert_eq!(v.q(0.45), 0.5);
        assert_eq!(v.q(0.4), 0.75);
        assert_eq!(v.q(0.0), 0.75);
        assert_eq!(v.threshold(0.5), Some(0.5));
        assert_eq!(v.threshold(0.1), None);
        // ties go to the decoy
        let v = QValues::concatenated(&[q(0.5, 0.5)]);
        assert_eq!(v.q(0.5), 1.0);
        assert_eq!(QValues::concatenated(&[]).q(0.5), 1.0);
    }

    #[test]
    fn concatenated_ties_form_one_threshold() {
        let qs = [q(0.8, 0.0), q(0.8, 0.0), q(0.1, 0.8), q(0.5, 0.0)];
        let v = QValues::concatenated(&qs);
        assert_eq!(v.thresholds, vec![0.8, 0.5]);
        // at 0.8: T 2, D 1 -> 1; at 0.5: T 3, D 1 -> 2/3
        assert!((v.q[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((v.q[1] - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn separate_qvalues_by_hand() {
        let t = [0.9, 0.8, 0.7, 0.6];
        let d = [0.85, 0.5, 0.4, f32::NEG_INFINITY];
        let v = QValues::separate(&t, &d, 1.0);
        // FDR(s) = D/T: 0.9: 0; 0.8: 1/2; 0.7: 1/3; 0.6: 1/4
        assert_eq!(v.q[0], 0.0);
        assert!((v.q[1] - 0.25).abs() < 1e-12);
        assert!((v.q[3] - 0.25).abs() < 1e-12);
        let v2 = QValues::separate(&t, &d, 0.5);
        assert!((v2.q[3] - 0.125).abs() < 1e-12);
    }

    #[test]
    fn storey_pi0_null_and_signal() {
        let mut rng = SplitMix64::new(1);
        let u = |r: &mut SplitMix64| (r.next_u64() >> 11) as f32 / (1u64 << 53) as f32;
        // all targets null: pi0 near 1
        let t: Vec<f32> = (0..4000).map(|_| u(&mut rng)).collect();
        let d: Vec<f32> = (0..4000).map(|_| u(&mut rng)).collect();
        let p = storey_pi0(&t, &d, 0.5);
        assert!(p > 0.9, "{p}");
        // 40 % true (score above all decoys): pi0 near 0.6
        let t: Vec<f32> = (0..4000).map(|i| if i % 5 < 2 { 2.0 } else { u(&mut rng) }).collect();
        let p = storey_pi0(&t, &d, 0.5);
        assert!((p - 0.6).abs() < 0.06, "{p}");
    }

    #[test]
    fn rng_is_deterministic_and_uniform() {
        let a: Vec<u64> = {
            let mut r = SplitMix64::new(42);
            (0..5).map(|_| r.next_u64()).collect()
        };
        let mut r = SplitMix64::new(42);
        assert_eq!(a, (0..5).map(|_| r.next_u64()).collect::<Vec<_>>());
        let mut c = [0usize; 10];
        for _ in 0..100_000 {
            c[r.below(10)] += 1;
        }
        assert!(c.iter().all(|&x| (9_000..11_000).contains(&x)), "{c:?}");
    }

    fn library() -> (Vec<(f64, Peaks)>, Vec<u32>) {
        let mut rng = SplitMix64::new(7);
        let cp = |prec: f64| CleanParams::for_search(prec, 1.6);
        let mut spectra = Vec::new();
        let mut comp = Vec::new();
        for k in 0..300 {
            let prec = 150.0 + (k % 50) as f64 * 7.013 + 0.0421;
            let n = 3 + rng.below(20);
            let raw: Vec<(f64, f32)> = (0..n)
                .map(|_| {
                    let m = 40.0 + rng.below(((prec - 45.0) * 1000.0) as usize) as f64 / 1000.0;
                    (m, 1.0 + rng.below(1000) as f32)
                })
                .chain([(prec, 500.0)])
                .collect();
            spectra.push((prec, clean_spectrum(raw, &cp(prec))));
            comp.push((k % 50) as u32);
        }
        (spectra, comp)
    }

    #[test]
    fn decoys_compete_fairly() {
        let (spectra, comp) = library();
        for method in [DecoyMethod::Naive, DecoyMethod::Spectrum, DecoyMethod::Mirror] {
            let p = DecoyParams { method, ..Default::default() };
            let dec = make_decoys(&spectra, &comp, &p);
            assert_eq!(dec.len(), spectra.len());
            let mut same_count = 0;
            for ((tp, t), (dp, d)) in spectra.iter().zip(&dec) {
                assert_eq!(tp, dp, "{method:?}: precursor kept");
                assert!(d.len() <= t.len());
                if d.len() == t.len() {
                    same_count += 1;
                    // same intensities, so the same spectral entropy
                    assert!((spectral_entropy(t) - spectral_entropy(d)).abs() < 1e-4, "{method:?}");
                }
                assert!(d.windows(2).all(|w| w[1].0 - w[0].0 >= 0.05 - 1e-4), "{method:?}: spacing");
                assert!(d.iter().all(|x| x.0 > 0.0 && x.0 as f64 <= tp - 1.6 + 1e-3), "{method:?}: below precursor");
                let s: f32 = d.iter().map(|x| x.1).sum();
                assert!(d.is_empty() || (s - 1.0).abs() < 1e-4);
                // cleaning leaves a decoy unchanged
                let again = clean_spectrum(d.iter().map(|x| (x.0 as f64, x.1)), &CleanParams::for_search(*dp, 1.6));
                assert_eq!(again.len(), d.len(), "{method:?}: survives cleaning");
            }
            assert!(same_count as f64 >= 0.95 * spectra.len() as f64, "{method:?}: {same_count}");
            // deterministic for a seed, different for another
            assert_eq!(dec, make_decoys(&spectra, &comp, &p));
            if method != DecoyMethod::Mirror {
                let other = make_decoys(&spectra, &comp, &DecoyParams { seed: 99, ..p.clone() });
                assert_ne!(dec, other);
            }
        }
    }

    #[test]
    fn mirror_decoy_formula() {
        let spectra = vec![(300.0, vec![(100.0f32, 0.5f32), (150.0, 0.3), (200.0, 0.2)])];
        let p = DecoyParams {
            method: DecoyMethod::Mirror,
            ..Default::default()
        };
        let d = &make_decoys(&spectra, &[0], &p)[0].1;
        let want = [(101.00728f32, 0.2f32), (151.00728, 0.3), (201.00728, 0.5)];
        for (a, b) in d.iter().zip(want) {
            assert!((a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-6, "{d:?}");
        }
        let n = make_decoys(&spectra, &[0], &DecoyParams { polarity: -1, ..p })[0].1.clone();
        assert!((n[0].0 - 98.99272).abs() < 1e-3);
    }

    #[test]
    fn spectrum_decoys_use_cooccurring_fragments_not_own_compound() {
        // compound 0: two spectra with fragments 50, 60; compound 1: precursor
        // equal, fragments 70, 80, 90; compound 2: contains 70 and 110
        let s = |prec: f64, mz: &[f32]| (prec, mz.iter().map(|&m| (m, 1.0 / mz.len() as f32)).collect::<Peaks>());
        let spectra = vec![
            s(200.0, &[50.0, 60.0]),
            s(200.0, &[50.0, 60.0]),
            s(200.0, &[70.0, 80.0, 90.0]),
            s(300.0, &[70.0, 110.0]),
        ];
        let comp = vec![0, 0, 1, 2];
        let p = DecoyParams::default();
        for seed in 0..20 {
            let d = &make_decoys(&spectra, &comp, &DecoyParams { seed, ..p.clone() })[0].1;
            assert_eq!(d.len(), 2);
            for x in d {
                assert!([70.0, 80.0, 90.0, 110.0].contains(&x.0), "{d:?}");
            }
        }
    }
}
