//! Molecular formulas: element table, parsing and Hill-order display,
//! monoisotopic mass, aggregated isotope patterns, decomposition of a mass
//! into formulas, and the chemical plausibility rules of Kind and Fiehn
//! (2007).
//!
//! - Isotope masses are from AME2020 and abundances are the IUPAC
//!   representative isotopic compositions (as tabulated by NIST, "Atomic
//!   Weights and Isotopic Compositions").
//! - Isotope patterns are aggregated by nominal mass shift (M, M+1, M+2,
//!   ...): each element's isotope distribution is raised to its count by
//!   repeated squaring of truncated polynomials, and the elements are
//!   convolved. Alongside each probability the probability-weighted mass is
//!   carried, so each aggregated peak also has its mean mass, which is
//!   where a peak sits when its fine structure is not resolved (and the
//!   intensity-weighted mean when it is). Truncation at `n` peaks is exact
//!   for the first `n` peaks.
//! - Decomposition: nested loops over N and the rarer elements, heaviest
//!   first, with the residual mass pruned at each level; carbon, hydrogen
//!   and oxygen are solved
//!   last from a table of all C/H/O combinations sorted by mass (below
//!   1500 Da; above, for each carbon count the hydrogen count is the
//!   rounded remainder), with the hydrogen count bounded by the RDBE.
//! - Rules (Kind and Fiehn, BMC Bioinformatics 8:105, 2007): #1 element
//!   counts per mass range (Table 1, the higher of the DNP and Wiley
//!   values), #2 LEWIS and SENIOR, #4 H/C, #5 heteroatom/C ratios (Table 2,
//!   common or extended ranges) and #6 multiple element counts (Table 3).
//!   Iodine is not in Table 1; it gets the bromine limits.

use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

/// Electron mass, Da.
pub const ELECTRON: f64 = 0.000_548_579_909;

/// Elements, in table order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum El {
    C,
    H,
    N,
    O,
    P,
    S,
    F,
    Cl,
    Br,
    I,
    Si,
    Na,
    K,
}

pub const N_EL: usize = 13;

pub const ELEMENTS: [El; N_EL] = [El::C, El::H, El::N, El::O, El::P, El::S, El::F, El::Cl, El::Br, El::I, El::Si, El::Na, El::K];

/// One element: symbol, lowest common valence, isotopes (mass, abundance),
/// lightest (monoisotopic) first.
pub struct Element {
    pub symbol: &'static str,
    pub valence: i32,
    pub isotopes: &'static [(f64, f64)],
}

static TABLE: [Element; N_EL] = [
    Element {
        symbol: "C",
        valence: 4,
        isotopes: &[(12.0, 0.9893), (13.003_354_835_07, 0.0107)],
    },
    Element {
        symbol: "H",
        valence: 1,
        isotopes: &[(1.007_825_032_23, 0.999_885), (2.014_101_778_12, 0.000_115)],
    },
    Element {
        symbol: "N",
        valence: 3,
        isotopes: &[(14.003_074_004_43, 0.996_36), (15.000_108_898_88, 0.003_64)],
    },
    Element {
        symbol: "O",
        valence: 2,
        isotopes: &[(15.994_914_619_57, 0.997_57), (16.999_131_756_50, 0.000_38), (17.999_159_612_86, 0.002_05)],
    },
    Element {
        symbol: "P",
        valence: 3,
        isotopes: &[(30.973_761_998_42, 1.0)],
    },
    Element {
        symbol: "S",
        valence: 2,
        isotopes: &[
            (31.972_071_174_4, 0.9499),
            (32.971_458_909_8, 0.0075),
            (33.967_867_004, 0.0425),
            (35.967_080_71, 0.0001),
        ],
    },
    Element {
        symbol: "F",
        valence: 1,
        isotopes: &[(18.998_403_162_73, 1.0)],
    },
    Element {
        symbol: "Cl",
        valence: 1,
        isotopes: &[(34.968_852_682, 0.7576), (36.965_902_602, 0.2424)],
    },
    Element {
        symbol: "Br",
        valence: 1,
        isotopes: &[(78.918_337_6, 0.5069), (80.916_289_7, 0.4931)],
    },
    Element {
        symbol: "I",
        valence: 1,
        isotopes: &[(126.904_471_9, 1.0)],
    },
    Element {
        symbol: "Si",
        valence: 4,
        isotopes: &[(27.976_926_534_65, 0.922_23), (28.976_494_664_90, 0.046_85), (29.973_770_136, 0.030_92)],
    },
    Element {
        symbol: "Na",
        valence: 1,
        isotopes: &[(22.989_769_282_0, 1.0)],
    },
    Element {
        symbol: "K",
        valence: 1,
        isotopes: &[(38.963_706_486_4, 0.932_581), (39.963_998_166, 0.000_117), (40.961_825_257_9, 0.067_302)],
    },
];

impl El {
    pub fn info(self) -> &'static Element {
        &TABLE[self as usize]
    }
    pub fn symbol(self) -> &'static str {
        self.info().symbol
    }
    /// Monoisotopic mass.
    pub fn mass(self) -> f64 {
        self.info().isotopes[0].0
    }
    pub fn from_symbol(s: &str) -> Option<El> {
        ELEMENTS.iter().copied().find(|e| e.symbol() == s)
    }
}

/// A molecular formula as element counts (counts may be negative for
/// adduct deltas).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct Formula(pub [i16; N_EL]);

impl Formula {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, e: El) -> i32 {
        self.0[e as usize] as i32
    }

    pub fn set(&mut self, e: El, n: i32) {
        self.0[e as usize] = n as i16;
    }

    pub fn with(mut self, e: El, n: i32) -> Self {
        self.set(e, n);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&n| n == 0)
    }

    /// All counts zero or positive.
    pub fn is_valid(&self) -> bool {
        self.0.iter().all(|&n| n >= 0)
    }

    /// Every count at most that of `other`.
    #[inline]
    pub fn le(&self, other: &Formula) -> bool {
        self.0.iter().zip(other.0.iter()).all(|(a, b)| a <= b)
    }

    pub fn add(&self, other: &Formula) -> Formula {
        let mut r = *self;
        for (a, b) in r.0.iter_mut().zip(other.0.iter()) {
            *a += b;
        }
        r
    }

    pub fn sub(&self, other: &Formula) -> Formula {
        let mut r = *self;
        for (a, b) in r.0.iter_mut().zip(other.0.iter()) {
            *a -= b;
        }
        r
    }

    pub fn scale(&self, k: i32) -> Formula {
        let mut r = *self;
        for a in r.0.iter_mut() {
            *a = (*a as i32 * k) as i16;
        }
        r
    }

    /// Elementwise maximum.
    pub fn union(&self, other: &Formula) -> Formula {
        let mut r = *self;
        for (a, b) in r.0.iter_mut().zip(other.0.iter()) {
            *a = (*a).max(*b);
        }
        r
    }

    /// Monoisotopic mass of the neutral formula.
    pub fn mass(&self) -> f64 {
        ELEMENTS.iter().map(|&e| self.get(e) as f64 * e.mass()).sum()
    }

    /// m/z of the ion of this formula with charge `z` (electrons removed or
    /// added; the formula is the ion's elemental composition).
    pub fn ion_mz(&self, z: i32) -> f64 {
        (self.mass() - z as f64 * ELECTRON) / z.unsigned_abs().max(1) as f64
    }

    /// Ring and double bond equivalents with the lowest valences
    /// (C, Si 4; N, P 3; O, S 2; H, halogens, Na, K 1).
    pub fn rdbe(&self) -> f64 {
        1.0 + ELEMENTS.iter().map(|&e| self.get(e) as f64 * (e.info().valence - 2) as f64).sum::<f64>() / 2.0
    }

    /// Parse e.g. `C6H12O6`, `C2H5Cl`, `[C9H14N]+` (brackets and a trailing
    /// charge are ignored), `H2O`. Repeated elements add up; no
    /// parentheses.
    pub fn parse(s: &str) -> Option<Formula> {
        let mut f = Formula::new();
        let mut any = false;
        for (e, n) in parse_counts(s)? {
            f.set(e, f.get(e) + n.unwrap_or(1) as i32);
            any = true;
        }
        any.then_some(f)
    }

    /// Hill order: C, H, then alphabetical; alphabetical throughout without
    /// carbon.
    pub fn hill(&self) -> String {
        let mut order: Vec<El> = ELEMENTS.to_vec();
        if self.get(El::C) != 0 {
            order.sort_by_key(|e| (*e != El::C, *e != El::H, e.symbol()));
        } else {
            order.sort_by_key(|e| e.symbol());
        }
        let mut s = String::new();
        for e in order {
            let n = self.get(e);
            if n == 0 {
                continue;
            }
            s.push_str(e.symbol());
            if n != 1 {
                s.push_str(&n.to_string());
            }
        }
        s
    }
}

impl fmt::Display for Formula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.hill())
    }
}

impl FromStr for Formula {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Formula::parse(s).ok_or_else(|| format!("bad formula {s:?}"))
    }
}

/// Split `s` into (element, optional count). Brackets and a trailing charge
/// (`+`, `-`, `2+`) are skipped. `None` on any other character.
pub fn parse_counts(s: &str) -> Option<Vec<(El, Option<u32>)>> {
    let s = s.trim();
    let s = s.strip_prefix('[').map(|x| x.split(']').next().unwrap_or(x)).unwrap_or(s);
    let s = s.trim_end_matches(['+', '-']);
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_uppercase() {
            return None;
        }
        let mut j = i + 1;
        if j < b.len() && b[j].is_ascii_lowercase() {
            j += 1;
        }
        let e = El::from_symbol(&s[i..j])?;
        let k = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        let n = if j > k { Some(s[k..j].parse().ok()?) } else { None };
        out.push((e, n));
        i = j;
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Isotope patterns

/// Aggregated isotope pattern: peak `k` is the nominal shift M+k.
#[derive(Debug, Clone, PartialEq)]
pub struct IsotopePattern {
    /// Probability of each aggregated peak (fractions of all molecules).
    pub abundance: Vec<f64>,
    /// Mean mass of each aggregated peak, Da (neutral formula mass).
    pub mass: Vec<f64>,
}

impl IsotopePattern {
    /// Intensities relative to the monoisotopic peak.
    pub fn ratios(&self) -> Vec<f64> {
        let a0 = self.abundance[0];
        self.abundance.iter().map(|a| a / a0).collect()
    }

    /// Mean m/z of each peak for an ion of charge `z` whose elemental
    /// composition is the pattern's formula.
    pub fn mz(&self, z: i32) -> Vec<f64> {
        let az = z.unsigned_abs().max(1) as f64;
        self.mass.iter().map(|m| (m - z as f64 * ELECTRON) / az).collect()
    }
}

/// Truncated distribution: probability and probability-weighted mass
/// offset (from the monoisotopic mass) per nominal shift.
#[derive(Clone)]
struct Dist {
    p: Vec<f64>,
    pm: Vec<f64>,
}

impl Dist {
    fn unit(n: usize) -> Self {
        let mut p = vec![0.0; n];
        p[0] = 1.0;
        Dist { p, pm: vec![0.0; n] }
    }

    fn element(e: El, n: usize) -> Self {
        let iso = e.info().isotopes;
        let m0 = iso[0].0;
        let mut d = Dist {
            p: vec![0.0; n],
            pm: vec![0.0; n],
        };
        for &(m, a) in iso {
            let k = (m - m0).round() as usize;
            if k < n {
                d.p[k] += a;
                d.pm[k] += a * (m - m0);
            }
        }
        d
    }

    fn conv(&self, o: &Dist) -> Dist {
        let n = self.p.len();
        let mut r = Dist {
            p: vec![0.0; n],
            pm: vec![0.0; n],
        };
        for i in 0..n {
            if self.p[i] == 0.0 {
                continue;
            }
            for j in 0..n - i {
                r.p[i + j] += self.p[i] * o.p[j];
                r.pm[i + j] += self.pm[i] * o.p[j] + self.p[i] * o.pm[j];
            }
        }
        r
    }

    fn pow(&self, mut k: u32) -> Dist {
        let mut acc = Dist::unit(self.p.len());
        let mut base = self.clone();
        while k > 0 {
            if k & 1 == 1 {
                acc = acc.conv(&base);
            }
            k >>= 1;
            if k > 0 {
                base = base.conv(&base);
            }
        }
        acc
    }
}

/// Aggregated isotope pattern of a formula (all counts must be >= 0), the
/// first `n` peaks M..M+(n-1).
pub fn isotope_pattern(f: &Formula, n: usize) -> IsotopePattern {
    let n = n.max(1);
    let mut d = Dist::unit(n);
    for &e in &ELEMENTS {
        let c = f.get(e);
        if c <= 0 {
            continue;
        }
        if e.info().isotopes.len() == 1 {
            continue;
        }
        d = d.conv(&Dist::element(e, n).pow(c as u32));
    }
    let m0 = f.mass();
    IsotopePattern {
        mass: d.p.iter().zip(&d.pm).map(|(&p, &pm)| if p > 0.0 { m0 + pm / p } else { m0 }).collect(),
        abundance: d.p,
    }
}

// ---------------------------------------------------------------------------
// Rules

/// Kind and Fiehn ratio ranges (rules #4 and #5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RatioRange {
    /// No ratio checks.
    Off,
    /// Covering 99.7% of the Wiley development set.
    Common,
    /// Covering 99.99%.
    Extended,
}

#[derive(Debug, Clone)]
pub struct Rules {
    /// Rule #1: element counts per mass range.
    pub element_counts: bool,
    /// Rule #2: SENIOR's three conditions (lowest valences) and LEWIS (an
    /// even-electron molecule: integer RDBE).
    pub senior: bool,
    pub lewis: bool,
    /// Rules #4 and #5. Default: extended, since the common ranges reject
    /// nucleotides and sugar phosphates (ATP O/C 1.3, hexose phosphate
    /// 1.5).
    pub ratios: RatioRange,
    /// Rule #6: multiple element counts.
    pub element_probability: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            element_counts: true,
            senior: true,
            lewis: true,
            ratios: RatioRange::Extended,
            element_probability: true,
        }
    }
}

impl Rules {
    /// No filters at all (fragment subformulas).
    pub fn none() -> Self {
        Self {
            element_counts: false,
            senior: false,
            lewis: false,
            ratios: RatioRange::Off,
            element_probability: false,
        }
    }
}

/// Rule #1 (Kind and Fiehn Table 1, the higher of the DNP and Wiley
/// values; iodine as bromine): maximum counts for a neutral mass.
pub fn max_counts_for_mass(mass: f64) -> Formula {
    // C H N O P S F Cl Br I Si
    let row: [i16; 11] = if mass < 500.0 {
        [39, 72, 20, 20, 9, 10, 16, 10, 5, 5, 8]
    } else if mass < 1000.0 {
        [78, 126, 25, 27, 9, 14, 34, 12, 8, 8, 14]
    } else if mass < 2000.0 {
        [156, 236, 32, 63, 9, 14, 48, 12, 10, 10, 15]
    } else {
        [162, 236, 48, 78, 9, 14, 48, 12, 10, 10, 15]
    };
    let mut f = Formula::new();
    f.0[..11].copy_from_slice(&row);
    f
}

/// Kind and Fiehn Table 2: (element, common max, extended max) of
/// element / C; H/C also has a lower bound (0.2 common, 0.1 extended).
const RATIOS: [(El, f64, f64); 9] = [
    (El::H, 3.1, 6.0),
    (El::F, 1.5, 6.0),
    (El::Cl, 0.8, 2.0),
    (El::Br, 0.8, 2.0),
    (El::N, 1.3, 4.0),
    (El::O, 1.2, 3.0),
    (El::P, 0.3, 2.0),
    (El::S, 0.8, 3.0),
    (El::Si, 0.5, 1.0),
];

/// Sum of valences, maximum valence and atom count (lowest valences).
fn valence_stats(f: &Formula) -> (i32, i32, i32) {
    let (mut sum, mut max, mut atoms) = (0, 0, 0);
    for &e in &ELEMENTS {
        let n = f.get(e);
        if n > 0 {
            let v = e.info().valence;
            sum += n * v;
            max = max.max(v);
            atoms += n;
        }
    }
    (sum, max, atoms)
}

/// Whether a neutral formula passes the enabled rules.
pub fn passes(f: &Formula, r: &Rules) -> bool {
    if !f.is_valid() || f.is_empty() {
        return false;
    }
    if r.element_counts && !f.le(&max_counts_for_mass(f.mass()).with(El::Na, i16::MAX as i32).with(El::K, i16::MAX as i32)) {
        return false;
    }
    if r.senior || r.lewis {
        let (sum, max, atoms) = valence_stats(f);
        // (i) even sum of valences; for the lowest valences this is also
        // LEWIS (integer RDBE)
        if sum % 2 != 0 {
            return false;
        }
        if r.senior && (sum < 2 * max || sum < 2 * (atoms - 1)) {
            return false;
        }
    }
    if r.ratios != RatioRange::Off {
        let c = f.get(El::C);
        if c == 0 {
            return false;
        }
        let c = c as f64;
        let ext = r.ratios == RatioRange::Extended;
        let h = f.get(El::H) as f64 / c;
        if h < if ext { 0.1 } else { 0.2 } {
            return false;
        }
        for &(e, common, extended) in &RATIOS {
            if f.get(e) as f64 / c > if ext { extended } else { common } {
                return false;
            }
        }
    }
    if r.element_probability {
        let (n, o, p, s) = (f.get(El::N), f.get(El::O), f.get(El::P), f.get(El::S));
        if n > 1 && o > 1 && p > 1 && s > 1 && (n >= 10 || o >= 20 || p >= 4 || s >= 3) {
            return false;
        }
        if n > 3 && o > 3 && p > 3 && (n >= 11 || o >= 22 || p >= 6) {
            return false;
        }
        if o > 1 && p > 1 && s > 1 && (o >= 14 || p >= 3 || s >= 3) {
            return false;
        }
        if p > 1 && s > 1 && n > 1 && (p >= 3 || s >= 3 || n >= 4) {
            return false;
        }
        if n > 6 && o > 6 && s > 6 && (n >= 19 || o >= 14 || s >= 8) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Decomposition

/// One entry of the C/H/O table: all C_c H_h O_o up to [`CHO_MAX_MASS`],
/// sorted by mass, with H <= 2C + [`CHO_H_SLACK`].
#[derive(Clone, Copy)]
struct Cho {
    mass: f32,
    c: u8,
    h: u8,
    o: u8,
}

const CHO_MAX_MASS: f64 = 1500.0;
const CHO_H_SLACK: i32 = 100;

fn cho_table() -> &'static [Cho] {
    static T: OnceLock<Vec<Cho>> = OnceLock::new();
    T.get_or_init(|| {
        let (mh, mo) = (El::H.mass(), El::O.mass());
        let mut t = Vec::new();
        for c in 0..=125i32 {
            for o in 0..=255i32 {
                let m = 12.0 * c as f64 + mo * o as f64;
                if m > CHO_MAX_MASS {
                    break;
                }
                let hmax = (2 * c + CHO_H_SLACK).min(255).min(((CHO_MAX_MASS - m) / mh) as i32);
                for h in 0..=hmax {
                    t.push(Cho {
                        mass: (m + mh * h as f64) as f32,
                        c: c as u8,
                        h: h as u8,
                        o: o as u8,
                    });
                }
            }
        }
        t.sort_by(|a, b| a.mass.total_cmp(&b.mass));
        t
    })
}

/// Decompose a neutral `mass` (Da) into formulas within `tol` (Da), with
/// counts from 0 to `max` (elements with max 0 are not used). The hydrogen
/// count is also bounded by RDBE >= `rdbe_min` (lowest valences). Formulas
/// are appended to `out` in no particular order.
///
/// Below 1500 Da, C, H and O come from a precomputed table sorted by mass
/// (one binary search per combination of the other elements); otherwise,
/// or when the bounds allow more hydrogen than the table holds, carbon and
/// hydrogen are solved per combination of the others.
pub fn decompose(mass: f64, tol: f64, max: &Formula, rdbe_min: f64, out: &mut Vec<Formula>) {
    decompose_each(mass, tol, max, rdbe_min, &mut |f| out.push(f));
}

/// As [`decompose`], passing each formula to `sink`.
pub fn decompose_each(mass: f64, tol: f64, max: &Formula, rdbe_min: f64, sink: &mut dyn FnMut(Formula)) {
    let beta_max = 2.0 + 2.0 * max.get(El::Si) as f64 + max.get(El::N) as f64 + max.get(El::P) as f64 - 2.0 * rdbe_min;
    let table = mass + tol <= CHO_MAX_MASS && beta_max <= CHO_H_SLACK as f64 && max.get(El::C) >= 0;
    let mut hetero: Vec<El> = ELEMENTS
        .iter()
        .copied()
        .filter(|&e| e != El::C && e != El::H && !(table && e == El::O) && max.get(e) > 0)
        .collect();
    hetero.sort_by(|a, b| b.mass().total_cmp(&a.mass()));
    let mut cur = Formula::new();
    let leaf = if table { Leaf::Table(cho_table()) } else { Leaf::Loop };
    rec(mass, tol, max, rdbe_min, &hetero, 0, &mut cur, leaf, sink);
}

#[derive(Clone, Copy)]
enum Leaf {
    Table(&'static [Cho]),
    Loop,
}

/// H <= 2C + beta from RDBE >= rdbe_min (C and Si valence 4, N and P 3,
/// monovalent atoms count as H).
fn beta(cur: &Formula, rdbe_min: f64) -> f64 {
    let g = |e: El| cur.get(e) as f64;
    (2.0 + 2.0 * g(El::Si) + g(El::N) + g(El::P) - g(El::F) - g(El::Cl) - g(El::Br) - g(El::I) - g(El::Na) - g(El::K) - 2.0 * rdbe_min).floor()
}

fn solve_table(t: &[Cho], rest: f64, tol: f64, max: &Formula, rdbe_min: f64, cur: &Formula, out: &mut dyn FnMut(Formula)) {
    let (mh, mo) = (El::H.mass(), El::O.mass());
    let b = beta(cur, rdbe_min);
    let (cmax, hmax, omax) = (max.get(El::C), max.get(El::H), max.get(El::O));
    // f32 masses: search with slack, then check exactly
    let slack = 1e-4 + rest * 1e-7;
    let lo = (rest - tol - slack) as f32;
    let hi = (rest + tol + slack) as f32;
    let i = t.partition_point(|x| x.mass < lo);
    for x in &t[i..] {
        if x.mass > hi {
            break;
        }
        let (c, h, o) = (x.c as i32, x.h as i32, x.o as i32);
        if c > cmax || h > hmax || o > omax || h as f64 > 2.0 * c as f64 + b {
            continue;
        }
        let m = 12.0 * c as f64 + mh * h as f64 + mo * o as f64;
        if (m - rest).abs() <= tol {
            let mut f = *cur;
            f.set(El::C, c);
            f.set(El::H, h);
            f.set(El::O, o);
            out(f);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rec(rest: f64, tol: f64, max: &Formula, rdbe_min: f64, hetero: &[El], i: usize, cur: &mut Formula, leaf: Leaf, out: &mut dyn FnMut(Formula)) {
    if rest < -tol {
        return;
    }
    if i == hetero.len() {
        match leaf {
            Leaf::Table(t) => solve_table(t, rest, tol, max, rdbe_min, cur, out),
            Leaf::Loop => solve_ch(rest, tol, max, rdbe_min, cur, out),
        }
        return;
    }
    let e = hetero[i];
    let m = e.mass();
    let n_max = (max.get(e) as f64).min(((rest + tol) / m).floor()).max(0.0) as i32;
    for n in 0..=n_max {
        cur.set(e, n);
        rec(rest - n as f64 * m, tol, max, rdbe_min, hetero, i + 1, cur, leaf, out);
    }
    cur.set(e, 0);
}

fn solve_ch(rest: f64, tol: f64, max: &Formula, rdbe_min: f64, cur: &Formula, out: &mut dyn FnMut(Formula)) {
    const MC: f64 = 12.0;
    let mh = El::H.mass();
    let beta = beta(cur, rdbe_min);
    let h_cap = max.get(El::H) as f64;
    let c_max = (max.get(El::C) as f64).min(((rest + tol) / MC).floor());
    let lo1 = ((rest - tol - mh * h_cap) / MC).ceil();
    let lo2 = ((rest - tol - mh * beta) / (MC + 2.0 * mh)).ceil();
    let c_min = lo1.max(lo2).max(0.0);
    if c_min > c_max {
        return;
    }
    for c in c_min as i32..=c_max as i32 {
        let r = rest - MC * c as f64;
        let h = (r / mh).round();
        if h < 0.0 || h > h_cap || h > 2.0 * c as f64 + beta {
            continue;
        }
        if (r - h * mh).abs() <= tol {
            let mut f = *cur;
            f.set(El::C, c);
            f.set(El::H, h as i32);
            out(f);
        }
    }
}

/// Elements allowed in candidate formulas, with optional maximum counts
/// (`None`: the rule #1 limit).
#[derive(Debug, Clone, PartialEq)]
pub struct ElementSet(pub Vec<(El, Option<u32>)>);

impl ElementSet {
    /// e.g. `CHNOPS`, `CHNOPSFClBrI`, `CHNOP2S3Cl` (a count is a maximum).
    pub fn parse(s: &str) -> Option<Self> {
        let v = parse_counts(s)?;
        if v.is_empty() {
            return None;
        }
        Some(Self(v))
    }

    pub fn chnops() -> Self {
        Self::parse("CHNOPS").unwrap()
    }

    /// CHNOPS with F, Cl, Br, I and Si at modest maxima (F 12, Cl 6, Br
    /// 4, I 4, Si 2; of 8526 curated MassBank compounds, 104 have more F,
    /// mostly perfluorinated, and 2 more Cl). The rule #1 limits (F 16, Cl
    /// 10, Br 5, I 5, Si 8 below 500 Da) make the search space many times
    /// larger.
    pub fn all() -> Self {
        Self::parse("CHNOPSF12Cl6Br4I4Si2").unwrap()
    }

    /// Maximum counts for a neutral mass, under rule #1 when `table`.
    pub fn max_counts(&self, mass: f64, table: bool) -> Formula {
        let lim = max_counts_for_mass(mass);
        let mut f = Formula::new();
        for &(e, n) in &self.0 {
            let t = if table && lim.get(e) > 0 { lim.get(e) } else { i16::MAX as i32 };
            let n = n.map_or(t, |n| (n as i32).min(t));
            f.set(e, n);
        }
        f
    }
}

impl fmt::Display for ElementSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for &(e, n) in &self.0 {
            write!(f, "{}", e.symbol())?;
            if let Some(n) = n {
                write!(f, "{n}")?;
            }
        }
        Ok(())
    }
}

/// Neutral formulas for `mass` within `ppm`, over `elements`, that pass
/// `rules`.
pub fn candidates(mass: f64, ppm: f64, elements: &ElementSet, rules: &Rules) -> Vec<Formula> {
    candidates_bounded(mass, ppm, &elements.max_counts(mass, rules.element_counts), rules)
}

/// As [`candidates`], with explicit maximum counts.
pub fn candidates_bounded(mass: f64, ppm: f64, max: &Formula, rules: &Rules) -> Vec<Formula> {
    let rdbe_min = if rules.senior || rules.lewis { 0.0 } else { -0.5 };
    let mut out = Vec::new();
    decompose_each(mass, mass * ppm * 1e-6, max, rdbe_min, &mut |f| {
        if passes(&f, rules) {
            out.push(f)
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(s: &str) -> Formula {
        Formula::parse(s).unwrap()
    }

    #[test]
    fn parse_and_display() {
        assert_eq!(f("C6H12O6").hill(), "C6H12O6");
        assert_eq!(f("H2O").hill(), "H2O");
        assert_eq!(f("ClC6H5").hill(), "C6H5Cl");
        assert_eq!(f("[C9H14N]+").hill(), "C9H14N");
        assert_eq!(f("NaCl").hill(), "ClNa");
        assert_eq!(f("CH3CH2OH").hill(), "C2H6O");
        assert_eq!(f("C21H26N2S2").get(El::S), 2);
        assert!(Formula::parse("C6H12O6x").is_none());
        assert!(Formula::parse("Xy").is_none());
        assert!(Formula::parse("").is_none());
    }

    #[test]
    fn masses() {
        assert!((f("C6H12O6").mass() - 180.063_388_1).abs() < 1e-6);
        assert!((f("H2O").mass() - 18.010_564_7).abs() < 1e-6);
        // [M+H]+ of glucose
        assert!((f("C6H13O6").ion_mz(1) - 181.070_664_6).abs() < 1e-6);
        assert!((f("C6H11O6").ion_mz(-1) - 179.056_111_6).abs() < 1e-6);
        assert_eq!(f("C6H6").rdbe(), 4.0);
        assert_eq!(f("C6H13O6").rdbe(), 0.5);
    }

    #[test]
    fn isotopes_glucose() {
        let p = isotope_pattern(&f("C6H12O6"), 4);
        let r = p.ratios();
        // hand values: M+1 = 6 c + 12 h + 6 o17, M+2 from 13C2, 18O, 13C 17O ...
        let (c, h, o17, o18) = (0.0107 / 0.9893, 0.000_115 / 0.999_885, 0.000_38 / 0.997_57, 0.002_05 / 0.997_57);
        let m1 = 6.0 * c + 12.0 * h + 6.0 * o17;
        assert!((r[1] - m1).abs() < 1e-9, "{} {}", r[1], m1);
        let m2 = 15.0 * c * c + 66.0 * h * h + 15.0 * o17 * o17 + 6.0 * o18 + 72.0 * c * h + 36.0 * c * o17 + 72.0 * h * o17;
        assert!((r[2] - m2).abs() < 1e-9, "{} {}", r[2], m2);
        let total: f64 = p.abundance.iter().sum();
        assert!(total > 0.9999 && total <= 1.0 + 1e-12);
        // mean masses: M+1 between 15N-like and 13C spacing, mostly 13C
        let d1 = p.mass[1] - p.mass[0];
        let w = 6.0 * c * 1.003_354_835 + 12.0 * h * 1.006_276_746 + 6.0 * o17 * 1.004_217_137;
        assert!((d1 - w / m1).abs() < 1e-9);
    }

    #[test]
    fn isotopes_chlorine_bromine() {
        // chlorobenzene: M+2 / M close to 37Cl/35Cl, plus 13C2 and 2H
        let r = isotope_pattern(&f("C6H5Cl"), 3).ratios();
        let c = 0.0107 / 0.9893;
        let h = 0.000_115 / 0.999_885;
        let cl = 0.2424 / 0.7576;
        let m2 = cl + 15.0 * c * c + 10.0 * h * h + 30.0 * c * h;
        assert!((r[2] - m2).abs() < 1e-9, "{} {}", r[2], m2);
        // bromobenzene M+2 / M
        let p = isotope_pattern(&f("C6H5Br"), 3);
        let r = p.ratios();
        let br = 0.4931 / 0.5069;
        assert!((r[2] - (br + 15.0 * c * c + 10.0 * h * h + 30.0 * c * h)).abs() < 1e-9);
        // its M+2 mean mass is dominated by 81Br - 79Br = 1.99795
        let d2 = p.mass[2] - p.mass[0];
        assert!((d2 - 1.997_952).abs() < 2e-4, "{d2}");
        // CCl4: binomial 1 : 4x : 6x^2 at M, M+2, M+4
        let p = isotope_pattern(&f("CCl4"), 5);
        let r = p.ratios();
        assert!((r[2] - (4.0 * cl + 0.0)).abs() < 1e-3);
        assert!((r[4] - 6.0 * cl * cl).abs() < 1e-2);
    }

    #[test]
    fn decomposition_finds_glucose() {
        let c = candidates(180.063_388, 5.0, &ElementSet::chnops(), &Rules::default());
        assert!(c.contains(&f("C6H12O6")));
        for x in &c {
            assert!((x.mass() - 180.063_388).abs() <= 180.063_388 * 5e-6 + 1e-9);
            assert!(passes(x, &Rules::default()));
        }
        // exhaustive check against brute force over small bounds
        let max = f("C12H30N4O8P1S2");
        let mut fast = Vec::new();
        decompose(180.063_388, 0.01, &max, -100.0, &mut fast);
        let mut slow = Vec::new();
        for c in 0..=12 {
            for h in 0..=30 {
                for n in 0..=4 {
                    for o in 0..=8 {
                        for p in 0..=1 {
                            for s in 0..=2 {
                                let x = Formula::new()
                                    .with(El::C, c)
                                    .with(El::H, h)
                                    .with(El::N, n)
                                    .with(El::O, o)
                                    .with(El::P, p)
                                    .with(El::S, s);
                                if (x.mass() - 180.063_388).abs() <= 0.01 {
                                    slow.push(x);
                                }
                            }
                        }
                    }
                }
            }
        }
        fast.sort();
        slow.sort();
        assert_eq!(fast, slow);
    }

    #[test]
    fn rdbe_bound_in_decomposition() {
        let max = f("C20H60N5O10");
        let mut out = Vec::new();
        decompose(300.0, 0.05, &max, 0.0, &mut out);
        assert!(!out.is_empty());
        assert!(out.iter().all(|x| x.rdbe() >= 0.0));
        let mut all = Vec::new();
        decompose(300.0, 0.05, &max, -100.0, &mut all);
        assert_eq!(out.len(), all.iter().filter(|x| x.rdbe() >= 0.0).count());
    }

    #[test]
    fn rules() {
        let r = Rules::default();
        assert!(passes(&f("C6H12O6"), &r));
        assert!(!passes(&f("C6H13O6"), &r)); // odd electron
        assert!(!passes(&f("C6H16O3"), &r)); // RDBE < 0
        assert!(!passes(&f("CH6N2O8"), &r)); // O/C
        assert!(passes(&f("C10H16N5O13P3"), &r)); // ATP
        let common = Rules {
            ratios: RatioRange::Common,
            ..r.clone()
        };
        assert!(!passes(&f("C10H16N5O13P3"), &common)); // O/C 1.3 > 1.2
        assert!(passes(&f("C21H26N2S2"), &r));
        assert!(!passes(&f("C26H28N17OP3S8"), &r)); // the paper's rule #6 example
        assert!(passes(
            &f("C6Cl6"),
            &Rules {
                ratios: RatioRange::Off,
                ..r.clone()
            }
        ));
        assert!(!passes(&f("C6Cl6"), &r)); // H/C < 0.1
    }

    #[test]
    fn element_sets() {
        let s = ElementSet::parse("CHNOP2S").unwrap();
        assert_eq!(s.to_string(), "CHNOP2S");
        let m = s.max_counts(300.0, true);
        assert_eq!(m.get(El::P), 2);
        assert_eq!(m.get(El::C), 39);
        assert_eq!(m.get(El::Cl), 0);
    }

    /// Against pyopenms 3.6.0 (tools/isotope_fixture.py): ratios to the
    /// monoisotopic peak (Coarse generator) and mean mass offsets (Fine
    /// generator aggregated by nominal shift).
    #[test]
    fn isotopes_match_openms() {
        let text = include_str!("../tests/data/isotope_fixture.txt");
        let mut rows: Vec<(String, usize, f64, f64)> = Vec::new();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let w: Vec<&str> = line.split('\t').collect();
            rows.push((w[0].to_string(), w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse().unwrap()));
        }
        let mut n = 0;
        for chunk in rows.chunk_by(|a, b| a.0 == b.0) {
            let p = isotope_pattern(&f(&chunk[0].0), chunk.len());
            let r = p.ratios();
            let (p0, m0) = (chunk[0].2, chunk[0].3);
            for (_, k, prob, mean) in chunk {
                let want = prob / p0;
                // OpenMS has older S, N and Si abundances (32S 0.9493, 34S
                // 0.0429, 36S 0.0002; 15N 0.00368; 29Si 0.0467)
                let old_table = chunk[0].0.contains('S');
                if old_table && *k > 2 {
                    continue;
                }
                let tol = if old_table { 2e-2 } else { 5e-3 };
                assert!((r[*k] - want).abs() <= tol * want + 1e-7, "{} M+{k}: {} vs {}", chunk[0].0, r[*k], want);
                if want > 1e-4 {
                    let d = (p.mass[*k] - p.mass[0]) - (mean - m0);
                    assert!(
                        d.abs() < if old_table { 1e-4 } else { 2e-5 },
                        "{} M+{k}: mass offset differs by {d}",
                        chunk[0].0
                    );
                }
                n += 1;
            }
        }
        assert!(n >= 50);
    }

    /// The C/H/O table and the loop solver give the same decompositions.
    #[test]
    fn table_matches_loops() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for _ in 0..100 {
            let mass = 50.0 + 450.0 * rnd();
            let tol = mass * 5e-6;
            let rdbe_min = if rnd() < 0.5 { 0.0 } else { -0.5 };
            let max = ElementSet::all()
                .max_counts(mass, true)
                .with(El::O, (5.0 + 20.0 * rnd()) as i32)
                .with(El::C, (10.0 + 60.0 * rnd()) as i32);
            let mut a = Vec::new();
            decompose(mass, tol, &max, rdbe_min, &mut a);
            let mut b = Vec::new();
            let hetero: Vec<El> = {
                let mut h: Vec<El> = ELEMENTS.iter().copied().filter(|&e| e != El::C && e != El::H && max.get(e) > 0).collect();
                h.sort_by(|x, y| y.mass().total_cmp(&x.mass()));
                h
            };
            rec(mass, tol, &max, rdbe_min, &hetero, 0, &mut Formula::new(), Leaf::Loop, &mut |f| b.push(f));
            a.sort();
            b.sort();
            assert_eq!(a, b, "mass {mass}");
        }
    }
}
