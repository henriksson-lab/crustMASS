//! Spectral entropy similarity and Flash entropy library search.
//!
//! - Entropy similarity: Li, Y. et al. Spectral entropy outperforms MS/MS dot
//!   product similarity for small-molecule compound identification. Nature
//!   Methods 18, 1524-1531 (2021).
//! - Flash entropy search: Li, Y. & Fiehn, O. Flash entropy search to query
//!   all mass spectral libraries in real time. Nature Methods 20, 1475-1478
//!   (2023).
//!
//! Ported from the `ms_entropy` Python package 1.6.2 (Copyright 2025 Yuanyue
//! Li, Apache-2.0; earlier releases MIT; github.com/YuanyueLi/MSEntropy; see
//! NOTICE): spectrum cleaning
//! (`clean_spectrum`, `centroid_spectrum`), intensity weighting
//! (`apply_weight_to_intensity`), the pairwise similarities and the
//! product-ion / neutral-loss index of `FlashEntropySearchCore` with its
//! identity, open, neutral loss and hybrid searches. Peaks are single
//! precision as in `ms_entropy`, so that tolerance decisions agree; checked
//! against it in the tests (`tests/data/entropy_fixture.txt`, written by
//! `tools/entropy_fixture.py`).
//!
//! Similarities are in 0..=1. A spectrum is a list of `(m/z, intensity)`
//! pairs; "cleaned" spectra are sorted by m/z, have peaks at least
//! `min_diff_da` apart and intensities that sum to 1.

/// A peak list: (m/z, intensity).
pub type Peaks = Vec<(f32, f32)>;

/// Fragment m/z tolerance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tolerance {
    Da(f64),
    Ppm(f64),
}

/// Spectrum cleaning, as `ms_entropy.clean_spectrum`.
#[derive(Debug, Clone)]
pub struct CleanParams {
    /// Remove peaks below this m/z (when > 0).
    pub min_mz: f64,
    /// Remove peaks above this m/z (when > 0).
    pub max_mz: f64,
    /// Remove peaks below this fraction of the base peak (after merging).
    pub noise_threshold: f32,
    /// Merge peaks closer than this (Da) ...
    pub min_diff_da: f64,
    /// ... or than this (ppm), which wins when positive.
    pub min_diff_ppm: f64,
    /// Keep at most this many peaks (0: all).
    pub max_peaks: usize,
    /// Scale intensities to sum to 1.
    pub normalize: bool,
}

impl Default for CleanParams {
    fn default() -> Self {
        Self {
            min_mz: -1.0,
            max_mz: -1.0,
            noise_threshold: 0.01,
            min_diff_da: 0.05,
            min_diff_ppm: -1.0,
            max_peaks: 0,
            normalize: true,
        }
    }
}

impl CleanParams {
    /// Cleaning for library search (`FlashEntropySearch.clean_spectrum_for_search`):
    /// peaks above `precursor_mz - precursor_removal_da` are removed (none
    /// when `precursor_removal_da` is negative); 1% noise; merging within
    /// 0.05 Da.
    pub fn for_search(precursor_mz: f64, precursor_removal_da: f64) -> Self {
        Self {
            max_mz: if precursor_removal_da >= 0.0 {
                precursor_mz - precursor_removal_da
            } else {
                -1.0
            },
            ..Default::default()
        }
    }

    /// Cleaning used by the pairwise similarity functions of `ms_entropy`
    /// with their default arguments: peaks merged within twice the
    /// tolerance, no precursor removal.
    pub fn for_similarity(tol: Tolerance) -> Self {
        let (da, ppm) = match tol {
            Tolerance::Da(d) => (2.0 * d, -1.0),
            Tolerance::Ppm(p) => (-1.0, 2.0 * p),
        };
        Self {
            min_diff_da: da,
            min_diff_ppm: ppm,
            ..Default::default()
        }
    }
}

/// Sum as numpy does for float32 (pairwise, 8 accumulators), so that
/// normalised intensities agree bit for bit in most cases.
fn np_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        let mut s = 0f32;
        for &x in a {
            s += x;
        }
        s
    } else if n <= 128 {
        let mut r = [0f32; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &a[i..] {
            s += x;
        }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

fn is_centroided(p: &[(f32, f32)], da: f32, ppm: f32) -> bool {
    p.windows(2).all(|w| {
        let d = w[1].0 - w[0].0;
        if ppm >= 0.0 {
            d >= w[1].0 * ppm * 1e-6
        } else {
            d >= da
        }
    })
}

/// One merging pass of `ms_entropy` `_centroid_spectrum`: from the most
/// intense peak down, each remaining peak absorbs its neighbours within the
/// tolerance (intensity-weighted m/z, summed intensity).
fn centroid_pass(p: &mut [(f32, f32)], da: f32, ppm: f32) -> Peaks {
    let n = p.len();
    let mut order: Vec<usize> = (0..n).collect();
    // numpy argsort ascending, then reversed: ties go to the higher index.
    order.sort_by(|&a, &b| p[b].1.total_cmp(&p[a].1).then(b.cmp(&a)));
    let mut out = Vec::with_capacity(n);
    let (mut left_tol, mut right_tol) = (da, da);
    for idx in order {
        let m = p[idx].0;
        if ppm > 0.0 {
            left_tol = m * ppm * 1e-6;
            right_tol = m / (1.0 - ppm * 1e-6) - m;
        }
        if p[idx].1 > 0.0 {
            let mut lo = idx;
            while lo > 0 && m - p[lo - 1].0 <= left_tol {
                lo -= 1;
            }
            let mut hi = idx + 1;
            while hi < n && p[hi].0 - m <= right_tol {
                hi += 1;
            }
            let ints: Vec<f32> = p[lo..hi].iter().map(|x| x.1).collect();
            let wm: Vec<f32> = p[lo..hi].iter().map(|x| x.0 * x.1).collect();
            let s = np_sum(&ints);
            out.push((np_sum(&wm) / s, s));
            for x in &mut p[lo..hi] {
                x.1 = 0.0;
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Clean, centroid and normalise a spectrum as `ms_entropy.clean_spectrum`:
/// 1. drop peaks with m/z or intensity <= 0; 2. keep `min_mz..=max_mz`;
/// 3. merge peaks within `min_diff_da` (or `min_diff_ppm`) until none are
///    closer; 4. drop peaks below `noise_threshold` of the base peak;
/// 5. keep the `max_peaks` most intense; 6. scale to sum 1.
///
/// The result is sorted by m/z.
pub fn clean_spectrum(peaks: impl IntoIterator<Item = (f64, f32)>, p: &CleanParams) -> Peaks {
    let (min_mz, max_mz) = (p.min_mz as f32, p.max_mz as f32);
    let mut v: Peaks = peaks
        .into_iter()
        .map(|(m, i)| (m as f32, i))
        .filter(|&(m, i)| m > 0.0 && i > 0.0)
        .filter(|&(m, _)| p.min_mz <= 0.0 || m >= min_mz)
        .filter(|&(m, _)| p.max_mz <= 0.0 || m <= max_mz)
        .collect();
    if v.is_empty() {
        return v;
    }
    let (da, ppm) = if p.min_diff_ppm > 0.0 {
        (-1.0, p.min_diff_ppm as f32)
    } else if p.min_diff_da > 0.0 {
        (p.min_diff_da as f32, -1.0)
    } else {
        panic!("either min_diff_da or min_diff_ppm must be positive");
    };
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    while !is_centroided(&v, da, ppm) {
        v = centroid_pass(&mut v, da, ppm);
    }
    let base = v.iter().map(|x| x.1).fold(f32::MIN, f32::max);
    let cut = p.noise_threshold * base;
    v.retain(|x| x.1 >= cut);
    if p.max_peaks > 0 && v.len() > p.max_peaks {
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.truncate(p.max_peaks);
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    if p.normalize {
        let ints: Vec<f32> = v.iter().map(|x| x.1).collect();
        let s = np_sum(&ints);
        if s > 0.0 {
            for x in &mut v {
                x.1 /= s;
            }
        } else {
            v.clear();
        }
    }
    v
}

/// Shannon entropy (natural log) of a cleaned spectrum.
pub fn spectral_entropy(p: &[(f32, f32)]) -> f32 {
    let t: Vec<f32> = p.iter().map(|x| x.1 * x.1.ln()).collect();
    -np_sum(&t)
}

/// Entropy intensity weighting (Li et al. 2021): spectra with entropy below 3
/// have their intensities raised to `0.25 + 0.25 * entropy` and rescaled to
/// sum 1. The input must be cleaned.
pub fn apply_weight(p: &[(f32, f32)]) -> Peaks {
    let mut v = p.to_vec();
    if v.is_empty() {
        return v;
    }
    let e = spectral_entropy(p);
    if e < 3.0 {
        let w = 0.25 + 0.25 * e;
        for x in &mut v {
            x.1 = x.1.powf(w);
        }
        let ints: Vec<f32> = v.iter().map(|x| x.1).collect();
        let s = np_sum(&ints);
        for x in &mut v {
            x.1 /= s;
        }
    }
    v
}

#[inline]
fn xlog2x(x: f32) -> f32 {
    x * x.log2()
}

/// Unweighted entropy similarity of two cleaned spectra, and the number of
/// matched peaks. Peaks are matched in one merge pass as in `ms_entropy`.
pub fn unweighted_similarity_matched(a: &[(f32, f32)], b: &[(f32, f32)], tol: Tolerance) -> (f32, usize) {
    if a.is_empty() || b.is_empty() {
        return (0.0, 0);
    }
    let (mut i, mut j, mut n) = (0, 0, 0);
    let mut s = 0f32;
    while i < a.len() && j < b.len() {
        let d = a[i].0 - b[j].0;
        let t = match tol {
            Tolerance::Da(t) => t as f32,
            Tolerance::Ppm(p) => a[i].0 * p as f32 * 1e-6,
        };
        if d < -t {
            i += 1;
        } else if d > t {
            j += 1;
        } else {
            let (x, y) = (a[i].1, b[j].1);
            s += xlog2x(x + y) - xlog2x(x) - xlog2x(y);
            i += 1;
            j += 1;
            n += 1;
        }
    }
    (s / 2.0, n)
}

/// Unweighted entropy similarity of two cleaned spectra.
pub fn unweighted_similarity(a: &[(f32, f32)], b: &[(f32, f32)], tol: Tolerance) -> f32 {
    unweighted_similarity_matched(a, b, tol).0
}

/// Entropy similarity (with entropy intensity weighting) of two cleaned
/// spectra.
pub fn similarity(a: &[(f32, f32)], b: &[(f32, f32)], tol: Tolerance) -> f32 {
    unweighted_similarity(&apply_weight(a), &apply_weight(b), tol)
}

/// `ms_entropy.calculate_entropy_similarity` (`weighted`) or
/// `calculate_unweighted_entropy_similarity` on raw peak lists with their
/// default cleaning ([`CleanParams::for_similarity`]).
pub fn similarity_raw(a: &[(f64, f32)], b: &[(f64, f32)], tol: Tolerance, weighted: bool) -> f32 {
    let cp = CleanParams::for_similarity(tol);
    let ca = clean_spectrum(a.iter().copied(), &cp);
    let cb = clean_spectrum(b.iter().copied(), &cp);
    if weighted {
        similarity(&ca, &cb, tol)
    } else {
        unweighted_similarity(&ca, &cb, tol)
    }
}

/// Search modes of Flash entropy search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    /// Library spectra within a precursor window only.
    Identity,
    /// All library spectra, product ions.
    Open,
    /// All library spectra, neutral losses (precursor - fragment).
    NeutralLoss,
    /// All library spectra, a peak matching either as product ion or as
    /// neutral loss (each peak counted once).
    Hybrid,
}

/// A library hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Index of the spectrum as given to [`FlashIndex::build`].
    pub spectrum: usize,
    pub similarity: f32,
    /// Matched peaks (product ions; neutral losses for that mode; both for
    /// hybrid).
    pub matched: u16,
}

/// Per-thread buffers for [`FlashIndex::search`].
#[derive(Debug, Clone, Default)]
pub struct Scratch {
    scores: Vec<f32>,
    matched: Vec<u16>,
    touched: Vec<u32>,
    stamp: Vec<u32>,
    ranges: Vec<(u32, u32)>,
}

impl Scratch {
    fn reset(&mut self, n: usize) {
        if self.scores.len() != n {
            self.scores = vec![0.0; n];
            self.matched = vec![0; n];
            self.stamp = vec![0; n];
            self.touched.clear();
        }
        for &t in &self.touched {
            self.scores[t as usize] = 0.0;
            self.matched[t as usize] = 0;
        }
        self.touched.clear();
    }

    #[inline]
    fn add(&mut self, spec: u32, v: f32) {
        let s = spec as usize;
        if self.matched[s] == 0 {
            self.touched.push(spec);
        }
        self.scores[s] += v;
        self.matched[s] = self.matched[s].saturating_add(1);
    }
}

/// Product-ion and neutral-loss index over library spectra (Flash entropy
/// search). Spectra are kept in ascending precursor m/z; positions map back
/// to the caller's order through `ids`.
#[derive(Debug, Clone)]
pub struct FlashIndex {
    /// Precursor m/z by position, ascending.
    pub precursor_mz: Vec<f64>,
    /// Caller's spectrum index by position.
    pub ids: Vec<u32>,
    pub weighted: bool,
    ion_mz: Vec<f32>,
    ion_int: Vec<f32>,
    ion_xlogx: Vec<f32>,
    ion_spec: Vec<u32>,
    ion_bins: Vec<u32>,
    nl_mass: Vec<f32>,
    nl_int: Vec<f32>,
    nl_xlogx: Vec<f32>,
    nl_spec: Vec<u32>,
    nl_ion: Vec<u32>,
    nl_bins: Vec<u32>,
    /// Peaks of spectrum `i` (prepared): `spec_start[i]..spec_start[i + 1]`
    /// of `spec_mz`, `spec_int`, `spec_xlogx`.
    spec_start: Vec<u32>,
    spec_mz: Vec<f32>,
    spec_int: Vec<f32>,
    spec_xlogx: Vec<f32>,
}

const BIN: f64 = 0.01;

fn bins(v: &[f32]) -> Vec<u32> {
    let max = v.last().map_or(0.0, |&m| m.max(0.0) as f64);
    let n = (max / BIN) as usize + 2;
    let mut out = Vec::with_capacity(n + 1);
    let mut k = 0;
    for b in 0..=n {
        let x = b as f64 * BIN;
        while k < v.len() && (v[k] as f64) < x {
            k += 1;
        }
        out.push(k as u32);
    }
    out
}

/// numpy `searchsorted` on a sorted array with a coarse bin index:
/// first position with `v >= x` (`upper` false) or `v > x` (`upper` true).
fn locate(v: &[f32], bins: &[u32], x: f32, upper: bool) -> usize {
    let b = (x as f64 / BIN).floor();
    let b = if b < 0.0 { 0 } else { b as usize };
    let lo = if b >= 1 { bins[(b - 1).min(bins.len() - 1)] as usize } else { 0 };
    let hi = if b + 2 < bins.len() { bins[b + 2] as usize } else { v.len() };
    let s = &v[lo..hi];
    lo + if upper {
        s.partition_point(|&m| m <= x)
    } else {
        s.partition_point(|&m| m < x)
    }
}

impl FlashIndex {
    /// Build from cleaned spectra (`(precursor m/z, peaks)`), in any order.
    /// With `weighted` the entropy similarity is computed, otherwise the
    /// unweighted one. Peaks within one spectrum must be more than twice
    /// the search tolerance apart (cleaning with `min_diff_da` 0.05 allows
    /// tolerances up to 0.024 Da).
    pub fn build(spectra: &[(f64, Peaks)], weighted: bool) -> Self {
        Self::build_inner(spectra, weighted, true)
    }

    /// As [`FlashIndex::build`] from spectra already passed through
    /// [`FlashIndex::prepare`].
    pub fn build_prepared(spectra: &[(f64, Peaks)], weighted: bool) -> Self {
        Self::build_inner(spectra, weighted, false)
    }

    fn build_inner(spectra: &[(f64, Peaks)], weighted: bool, prepare: bool) -> Self {
        let mut order: Vec<u32> = (0..spectra.len() as u32).collect();
        order.sort_by(|&a, &b| spectra[a as usize].0.total_cmp(&spectra[b as usize].0));
        // (ion m/z, nl mass, intensity, spec position)
        let mut all: Vec<(f32, f32, f32, u32)> = Vec::new();
        let mut spec_start = vec![0u32];
        for (pos, &id) in order.iter().enumerate() {
            let (prec, peaks) = &spectra[id as usize];
            let p = if prepare { Self::prepare(peaks, weighted) } else { peaks.clone() };
            let pf = *prec as f32;
            all.extend(p.iter().map(|&(m, i)| (m, pf - m, i, pos as u32)));
            spec_start.push(all.len() as u32);
        }
        let spec_mz = all.iter().map(|x| x.0).collect();
        let spec_int: Vec<f32> = all.iter().map(|x| x.2).collect();
        let spec_xlogx = spec_int.iter().map(|&x| xlog2x(x)).collect();
        let key =
            |a: &(f32, f32, f32, u32), b: &(f32, f32, f32, u32)| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)).then(a.3.cmp(&b.3));
        all.sort_by(key);
        let ion_mz: Vec<f32> = all.iter().map(|x| x.0).collect();
        let ion_int: Vec<f32> = all.iter().map(|x| x.2).collect();
        let ion_xlogx = ion_int.iter().map(|&x| xlog2x(x)).collect();
        let ion_spec = all.iter().map(|x| x.3).collect();
        let ion_bins = bins(&ion_mz);
        let mut nl: Vec<(f32, u32)> = all.iter().enumerate().map(|(k, x)| (x.1, k as u32)).collect();
        nl.sort_by(|a, b| {
            let (x, y) = (&all[a.1 as usize], &all[b.1 as usize]);
            a.0.total_cmp(&b.0).then(x.2.total_cmp(&y.2)).then(x.3.cmp(&y.3)).then(a.1.cmp(&b.1))
        });
        let nl_mass: Vec<f32> = nl.iter().map(|x| x.0).collect();
        let nl_int: Vec<f32> = nl.iter().map(|x| all[x.1 as usize].2).collect();
        let nl_xlogx = nl_int.iter().map(|&x| xlog2x(x)).collect();
        let nl_spec = nl.iter().map(|x| all[x.1 as usize].3).collect();
        let nl_ion = nl.iter().map(|x| x.1).collect();
        let nl_bins = bins(&nl_mass);
        Self {
            precursor_mz: order.iter().map(|&i| spectra[i as usize].0).collect(),
            ids: order,
            weighted,
            ion_mz,
            ion_int,
            ion_xlogx,
            ion_spec,
            ion_bins,
            nl_mass,
            nl_int,
            nl_xlogx,
            nl_spec,
            nl_ion,
            nl_bins,
            spec_start,
            spec_mz,
            spec_int,
            spec_xlogx,
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn n_peaks(&self) -> usize {
        self.ion_mz.len()
    }

    /// Weighting (optional) and halving of intensities: the similarity is
    /// then the plain sum of the per-peak terms.
    pub fn prepare(peaks: &[(f32, f32)], weighted: bool) -> Peaks {
        let mut p = if weighted { apply_weight(peaks) } else { peaks.to_vec() };
        for x in &mut p {
            x.1 /= 2.0;
        }
        p
    }

    /// Position range of library spectra with precursor m/z in `lo..=hi`.
    pub fn precursor_range(&self, lo: f64, hi: f64) -> (usize, usize) {
        (self.precursor_mz.partition_point(|&m| m < lo), self.precursor_mz.partition_point(|&m| m <= hi))
    }

    /// Score a cleaned query against the library. `precursor` is the query
    /// precursor m/z (neutral loss and hybrid search) and `window` the
    /// precursor m/z range for identity search. `tol` is the fragment
    /// tolerance in Da. Results stay in `s` until the next search; read them
    /// with [`FlashIndex::hits`] or [`FlashIndex::dense`].
    pub fn search(&self, mode: SearchMode, precursor: f64, window: (f64, f64), peaks: &[(f32, f32)], tol: f32, s: &mut Scratch) {
        s.reset(self.len());
        if peaks.is_empty() || self.is_empty() {
            return;
        }
        let q = Self::prepare(peaks, self.weighted);
        let (smin, smax): (u32, u32) = match mode {
            SearchMode::Identity => {
                let (a, b) = self.precursor_range(window.0, window.1);
                (a as u32, b as u32)
            }
            _ => (0, self.len() as u32),
        };
        if smin >= smax {
            return;
        }
        let pf = precursor as f32;
        match mode {
            SearchMode::Identity => {
                // Few candidates: merge each with the query. Same matches as
                // the index (peaks of either spectrum are > 2 tol apart).
                let qx: Vec<f32> = q.iter().map(|x| xlog2x(x.1)).collect();
                for spec in smin..smax {
                    let r = self.spec_start[spec as usize] as usize..self.spec_start[spec as usize + 1] as usize;
                    let (lm, li, lx) = (&self.spec_mz[r.clone()], &self.spec_int[r.clone()], &self.spec_xlogx[r]);
                    let mut j = 0;
                    for (k, &(m, i)) in q.iter().enumerate() {
                        let lo = m - tol;
                        while j < lm.len() && lm[j] < lo {
                            j += 1;
                        }
                        if j == lm.len() {
                            break;
                        }
                        if lm[j] <= m + tol {
                            s.add(spec, xlog2x(i + li[j]) - lx[j] - qx[k]);
                            j += 1;
                        }
                    }
                }
            }
            SearchMode::Open => {
                for &(m, i) in &q {
                    let qx = xlog2x(i);
                    let a = locate(&self.ion_mz, &self.ion_bins, m - tol, false);
                    let b = locate(&self.ion_mz, &self.ion_bins, m + tol, true);
                    for k in a..b {
                        let spec = self.ion_spec[k];
                        let l = self.ion_int[k];
                        s.add(spec, xlog2x(i + l) - self.ion_xlogx[k] - qx);
                    }
                }
            }
            SearchMode::NeutralLoss => {
                for &(m, i) in &q {
                    let qx = xlog2x(i);
                    let nl = pf - m;
                    let a = locate(&self.nl_mass, &self.nl_bins, nl - tol, false);
                    let b = locate(&self.nl_mass, &self.nl_bins, nl + tol, true);
                    for k in a..b {
                        let l = self.nl_int[k];
                        s.add(self.nl_spec[k], xlog2x(i + l) - self.nl_xlogx[k] - qx);
                    }
                }
            }
            SearchMode::Hybrid => {
                s.ranges.clear();
                for &(m, _) in &q {
                    let a = locate(&self.ion_mz, &self.ion_bins, m - tol, false);
                    let b = locate(&self.ion_mz, &self.ion_bins, m + tol, true);
                    s.ranges.push((a as u32, b as u32));
                }
                for (pi, &(m, i)) in q.iter().enumerate() {
                    let qx = xlog2x(i);
                    let stamp = pi as u32 + 1;
                    let (a, b) = s.ranges[pi];
                    for k in a as usize..b as usize {
                        let spec = self.ion_spec[k];
                        s.stamp[spec as usize] = stamp;
                        s.add(spec, xlog2x(i + self.ion_int[k]) - self.ion_xlogx[k] - qx);
                    }
                    let nl = pf - m;
                    let a = locate(&self.nl_mass, &self.nl_bins, nl - tol, false);
                    let b = locate(&self.nl_mass, &self.nl_bins, nl + tol, true);
                    for k in a..b {
                        let spec = self.nl_spec[k];
                        // this query peak already matched this spectrum as a product ion
                        if s.stamp[spec as usize] == stamp {
                            continue;
                        }
                        // the library peak is matched as a product ion by some query peak
                        let ion = self.nl_ion[k];
                        let r = s.ranges.partition_point(|x| x.0 <= ion);
                        if r > 0 && ion < s.ranges[r - 1].1 {
                            continue;
                        }
                        s.add(spec, xlog2x(i + self.nl_int[k]) - self.nl_xlogx[k] - qx);
                    }
                }
                for &spec in &s.touched {
                    s.stamp[spec as usize] = 0;
                }
            }
        }
    }

    /// Hits of the last search with similarity >= `min_similarity`, best
    /// first, at most `top` (0: all).
    pub fn hits(&self, s: &Scratch, min_similarity: f32, top: usize) -> Vec<Hit> {
        let mut h: Vec<Hit> = s
            .touched
            .iter()
            .filter(|&&p| s.scores[p as usize] >= min_similarity)
            .map(|&p| Hit {
                spectrum: self.ids[p as usize] as usize,
                similarity: s.scores[p as usize],
                matched: s.matched[p as usize],
            })
            .collect();
        let cmp = |a: &Hit, b: &Hit| b.similarity.total_cmp(&a.similarity).then(a.spectrum.cmp(&b.spectrum));
        if top > 0 && h.len() > top {
            h.select_nth_unstable_by(top - 1, cmp);
            h.truncate(top);
        }
        h.sort_by(cmp);
        h
    }

    /// Scores and matched-peak counts of the last search for every library
    /// spectrum, in the caller's order.
    pub fn dense(&self, s: &Scratch) -> (Vec<f32>, Vec<u16>) {
        let mut sc = vec![0f32; self.len()];
        let mut n = vec![0u16; self.len()];
        for &p in &s.touched {
            sc[self.ids[p as usize] as usize] = s.scores[p as usize];
            n[self.ids[p as usize] as usize] = s.matched[p as usize];
        }
        (sc, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        spectra: Vec<(f64, Vec<(f64, f32)>)>,
        pairs: Vec<(usize, usize, f64, f64, f64, f64)>,
        library: Vec<usize>,
        queries: Vec<(usize, String, Vec<f64>)>,
        matched: Vec<(usize, Vec<u16>)>,
    }

    fn fixture() -> Fixture {
        let text = include_str!("../tests/data/entropy_fixture.txt");
        let mut f = Fixture {
            spectra: Vec::new(),
            pairs: Vec::new(),
            library: Vec::new(),
            queries: Vec::new(),
            matched: Vec::new(),
        };
        for line in text.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            match w.first().copied() {
                Some("P") => {
                    let peaks = w[2]
                        .split(',')
                        .map(|p| {
                            let (m, i) = p.split_once(':').unwrap();
                            (m.parse().unwrap(), i.parse::<f64>().unwrap() as f32)
                        })
                        .collect();
                    f.spectra.push((w[1].parse().unwrap(), peaks));
                }
                Some("S") => f.pairs.push((
                    w[1].parse().unwrap(),
                    w[2].parse().unwrap(),
                    w[3].parse().unwrap(),
                    w[4].parse().unwrap(),
                    w[5].parse().unwrap(),
                    w[6].parse().unwrap(),
                )),
                Some("L") => f.library = w[1..].iter().map(|x| x.parse().unwrap()).collect(),
                Some("Q") => f
                    .queries
                    .push((w[1].parse().unwrap(), w[2].to_string(), w[3..].iter().map(|x| x.parse().unwrap()).collect())),
                Some("N") => f.matched.push((w[1].parse().unwrap(), w[2..].iter().map(|x| x.parse().unwrap()).collect())),
                _ => {}
            }
        }
        f
    }

    #[test]
    fn pairwise_matches_ms_entropy() {
        let f = fixture();
        assert!(f.pairs.len() >= 30);
        let mut worst = 0f64;
        for &(a, b, da, ppm, w, u) in &f.pairs {
            let tol = if ppm > 0.0 { Tolerance::Ppm(ppm) } else { Tolerance::Da(da) };
            let sw = similarity_raw(&f.spectra[a].1, &f.spectra[b].1, tol, true) as f64;
            let su = similarity_raw(&f.spectra[a].1, &f.spectra[b].1, tol, false) as f64;
            assert!((sw - w).abs() < 1e-6, "weighted {a} {b} {tol:?}: {sw} vs {w}");
            assert!((su - u).abs() < 1e-6, "unweighted {a} {b} {tol:?}: {su} vs {u}");
            worst = worst.max((sw - w).abs()).max((su - u).abs());
        }
        eprintln!("pairwise: {} pairs, max |rust - python| = {worst:.2e}", f.pairs.len());
    }

    #[test]
    fn flash_search_matches_ms_entropy() {
        let f = fixture();
        let clean = |i: usize| {
            let (prec, p) = &f.spectra[i];
            (*prec, clean_spectrum(p.iter().copied(), &CleanParams::for_search(*prec, 1.6)))
        };
        let lib: Vec<(f64, Peaks)> = f.library.iter().map(|&i| clean(i)).collect();
        let mut s = Scratch::default();
        let mut worst = 0f64;
        let mut n = 0;
        for weighted in [true, false] {
            let idx = FlashIndex::build(&lib, weighted);
            for (q, method, want) in &f.queries {
                if method.ends_with("_unweighted") == weighted {
                    continue;
                }
                let mode = match method.trim_end_matches("_unweighted") {
                    "identity_search" => SearchMode::Identity,
                    "open_search" => SearchMode::Open,
                    "neutral_loss_search" => SearchMode::NeutralLoss,
                    "hybrid_search" => SearchMode::Hybrid,
                    m => panic!("{m}"),
                };
                let (prec, peaks) = clean(*q);
                idx.search(mode, prec, (prec - 0.01, prec + 0.01), &peaks, 0.02, &mut s);
                let (got, cnt) = idx.dense(&s);
                assert_eq!(got.len(), want.len());
                for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
                    assert!((g as f64 - w).abs() < 1e-6, "{method} query {q} lib {k}: {g} vs {w}");
                    worst = worst.max((g as f64 - w).abs());
                    n += 1;
                }
                if weighted && mode == SearchMode::Open {
                    let (_, wc) = f.matched.iter().find(|m| m.0 == *q).unwrap();
                    assert_eq!(&cnt, wc, "matched peaks, query {q}");
                }
                // pairwise similarity agrees with the index
                if mode == SearchMode::Open {
                    for (k, (_, lp)) in lib.iter().enumerate() {
                        let pw = if weighted {
                            similarity(&peaks, lp, Tolerance::Da(0.02))
                        } else {
                            unweighted_similarity(&peaks, lp, Tolerance::Da(0.02))
                        };
                        assert!((pw - got[k]).abs() < 1e-5, "pairwise vs index {q} {k}: {pw} vs {}", got[k]);
                    }
                }
            }
        }
        assert!(n > 1000);
        eprintln!("flash search: {n} scores, max |rust - python| = {worst:.2e}");
    }

    #[test]
    fn identical_spectra_score_one() {
        let p = clean_spectrum([(100.0, 10.0), (150.0, 50.0), (200.0, 5.0)], &CleanParams::default());
        assert!((similarity(&p, &p, Tolerance::Da(0.02)) - 1.0).abs() < 1e-6);
        assert!((unweighted_similarity(&p, &p, Tolerance::Da(0.02)) - 1.0).abs() < 1e-6);
        let q = clean_spectrum([(300.0, 1.0)], &CleanParams::default());
        assert_eq!(similarity(&p, &q, Tolerance::Da(0.02)), 0.0);
    }

    #[test]
    fn cleaning_removes_precursor_and_noise() {
        let p = clean_spectrum(
            [(100.0, 1000.0), (100.02, 1000.0), (150.0, 5.0), (198.5, 300.0), (200.0, 900.0)],
            &CleanParams::for_search(200.0, 1.6),
        );
        assert_eq!(p.len(), 1);
        assert!((p[0].0 - 100.01).abs() < 1e-4);
        assert_eq!(p[0].1, 1.0);
    }
}
