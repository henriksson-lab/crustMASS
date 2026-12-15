//! Alignment of features across runs of one polarity: retention time
//! warping onto a reference run, clustering into consensus features, and
//! gap filling from the raw MS1 signal.
//!
//! 1. Warping: landmarks are features with an isotope pattern that are each
//!    other's unique match (m/z within `ppm`, RT within `landmark_rt`)
//!    between a run and the reference run (the one with most features). A
//!    LOESS fit of reference RT on run RT, made monotone, maps every run
//!    onto the reference time scale.
//! 2. Clustering: features of all runs, most intense first, each take the
//!    nearest unassigned feature of every other run within `ppm` and
//!    `rt_tol` (corrected RT; widened to half the FWHM for broad peaks); at
//!    most one feature per run per consensus. Consensus features at one
//!    m/z with overlapping RT ranges and no run in common are then merged
//!    (apex drift of overloaded peaks).
//! 3. Gap filling: a run without a feature in a consensus gets the area of
//!    its MS1 signal at the consensus m/z over the consensus RT window,
//!    mapped back to the run's own time scale.

use crate::features::Feature;
use crate::run::Ms1;

#[derive(Debug, Clone)]
pub struct AlignParams {
    pub ppm: f64,
    /// Maximum distance of corrected apexes within a consensus, seconds.
    pub rt_tol: f32,
    /// Search window for landmarks before warping, seconds.
    pub landmark_rt: f32,
    /// LOESS span as a fraction of the landmarks.
    pub loess_span: f32,
    /// Fewer landmarks than this: no warping (identity).
    pub min_landmarks: usize,
}

impl Default for AlignParams {
    fn default() -> Self {
        Self { ppm: 10.0, rt_tol: 10.0, landmark_rt: 60.0, loess_span: 0.3, min_landmarks: 20 }
    }
}

/// A monotone piecewise-linear map of retention times, from knots.
#[derive(Debug, Clone, Default)]
pub struct Warp {
    /// Run RT at the knots, ascending.
    pub x: Vec<f32>,
    /// Reference RT at the knots, non-decreasing.
    pub y: Vec<f32>,
}

fn interp(x: &[f32], y: &[f32], t: f32) -> f32 {
    if x.is_empty() {
        return t;
    }
    if x.len() == 1 {
        return t + y[0] - x[0];
    }
    // linear inside, constant offset outside
    if t <= x[0] {
        return t + y[0] - x[0];
    }
    let n = x.len();
    if t >= x[n - 1] {
        return t + y[n - 1] - x[n - 1];
    }
    let k = x.partition_point(|&v| v <= t);
    let (x0, x1, y0, y1) = (x[k - 1], x[k], y[k - 1], y[k]);
    if x1 > x0 {
        y0 + (t - x0) / (x1 - x0) * (y1 - y0)
    } else {
        y0
    }
}

impl Warp {
    pub fn identity() -> Self {
        Self::default()
    }

    /// Run time to reference time.
    pub fn apply(&self, t: f32) -> f32 {
        interp(&self.x, &self.y, t)
    }

    /// Reference time to run time.
    pub fn invert(&self, t: f32) -> f32 {
        // y is non-decreasing; ties make the inverse a step, which is fine
        // for windows
        interp(&self.y, &self.x, t)
    }

    /// Largest absolute correction at the knots, seconds.
    pub fn max_shift(&self) -> f32 {
        self.x.iter().zip(&self.y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    }
}

/// LOESS (local linear, tricube weights) of `y` on `x`, evaluated at `at`.
/// `x` ascending.
pub fn loess(x: &[f32], y: &[f32], span: f32, at: &[f32]) -> Vec<f32> {
    let n = x.len();
    let k = ((span * n as f32).ceil() as usize).clamp(3.min(n), n);
    at.iter()
        .map(|&t| {
            // the k nearest points: a window of x around t
            let mut lo = x.partition_point(|&v| v < t).saturating_sub(1);
            let mut hi = lo + 1; // exclusive
            if hi > n {
                lo = n - 1;
                hi = n;
            }
            while hi - lo < k {
                let left = if lo > 0 { t - x[lo - 1] } else { f32::INFINITY };
                let right = if hi < n { x[hi] - t } else { f32::INFINITY };
                if left <= right {
                    lo -= 1;
                } else {
                    hi += 1;
                }
            }
            let d = (t - x[lo]).abs().max((x[hi - 1] - t).abs()) * 1.0001 + 1e-6;
            let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for i in lo..hi {
                let u = ((x[i] - t).abs() / d) as f64;
                let w = (1.0 - u * u * u).powi(3);
                let (xi, yi) = ((x[i] - t) as f64, y[i] as f64);
                sw += w;
                sx += w * xi;
                sy += w * yi;
                sxx += w * xi * xi;
                sxy += w * xi * yi;
            }
            let den = sw * sxx - sx * sx;
            if den.abs() < 1e-12 * sw * sw.max(1.0) {
                (sy / sw) as f32
            } else {
                // value of the local line at t (x centred on t)
                ((sy * sxx - sx * sxy) / den) as f32
            }
        })
        .collect()
}

/// Landmark pairs (run RT, reference RT): isotope-confirmed features that
/// are each other's only candidate.
pub fn landmarks(run: &[Feature], reference: &[Feature], p: &AlignParams) -> Vec<(f32, f32)> {
    let good = |f: &Feature| !f.isotopes.is_empty();
    let mut ref_sorted: Vec<&Feature> = reference.iter().filter(|f| good(f)).collect();
    ref_sorted.sort_by(|a, b| a.mz().total_cmp(&b.mz()));
    let mut run_sorted: Vec<&Feature> = run.iter().filter(|f| good(f)).collect();
    run_sorted.sort_by(|a, b| a.mz().total_cmp(&b.mz()));
    let candidates = |from: &Feature, pool: &[&Feature]| -> Vec<usize> {
        let tol = from.mz() * p.ppm * 1e-6;
        let lo = pool.partition_point(|f| f.mz() < from.mz() - tol);
        (lo..pool.len()).take_while(|&j| pool[j].mz() <= from.mz() + tol).filter(|&j| (pool[j].rt() - from.rt()).abs() <= p.landmark_rt).collect()
    };
    let mut out = Vec::new();
    for f in &run_sorted {
        let c = candidates(f, &ref_sorted);
        if c.len() != 1 {
            continue;
        }
        let g = ref_sorted[c[0]];
        if candidates(g, &run_sorted).len() == 1 {
            out.push((f.rt(), g.rt()));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Fit a warp from landmarks: LOESS on a grid of knots, made monotone.
pub fn fit_warp(marks: &[(f32, f32)], p: &AlignParams) -> Warp {
    if marks.len() < p.min_landmarks {
        return Warp::identity();
    }
    let x: Vec<f32> = marks.iter().map(|m| m.0).collect();
    let d: Vec<f32> = marks.iter().map(|m| m.1 - m.0).collect();
    // robustness: one pass, then drop landmarks far from the fit
    let fit0 = loess(&x, &d, p.loess_span, &x);
    let mut res: Vec<f32> = d.iter().zip(&fit0).map(|(a, b)| (a - b).abs()).collect();
    let mut sorted = res.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mad = sorted[sorted.len() / 2].max(0.5);
    let keep: Vec<usize> = (0..x.len()).filter(|&i| res[i] <= 4.0 * mad).collect();
    res.clear();
    let x2: Vec<f32> = keep.iter().map(|&i| x[i]).collect();
    let d2: Vec<f32> = keep.iter().map(|&i| d[i]).collect();
    let (lo, hi) = (x2[0], x2[x2.len() - 1]);
    let n_knots = 50.min(x2.len());
    let knots: Vec<f32> = (0..n_knots).map(|i| lo + (hi - lo) * i as f32 / (n_knots - 1).max(1) as f32).collect();
    let fit = loess(&x2, &d2, p.loess_span, &knots);
    let mut y: Vec<f32> = knots.iter().zip(&fit).map(|(k, f)| k + f).collect();
    for i in 1..y.len() {
        if y[i] < y[i - 1] {
            y[i] = y[i - 1];
        }
    }
    Warp { x: knots, y }
}

/// One run's part of a consensus feature.
#[derive(Debug, Clone, Copy)]
pub struct Cell {
    /// Index of the feature in its run, or `None` when gap-filled.
    pub feature: Option<usize>,
    pub area: f32,
    pub height: f32,
    /// Retention time in the run's own time scale.
    pub rt: f32,
    /// Height over the run's noise level (`traces::noise_level`); for a
    /// detected feature its peak S/N.
    pub snr: f32,
}

/// A gap-filled cell whose apex is below this many times the run's noise
/// level holds no peak: its area is noise (`detected` -1 in the matrix).
pub const FILL_MIN_SNR: f32 = 3.0;

impl Cell {
    /// Gap-filled with an apex at noise level.
    pub fn is_noise(&self) -> bool {
        self.feature.is_none() && self.snr < FILL_MIN_SNR
    }
}

#[derive(Debug, Clone)]
pub struct Consensus {
    pub mz: f64,
    /// Median corrected (reference) RT.
    pub rt: f32,
    /// Median corrected peak bounds.
    pub rt_start: f32,
    pub rt_end: f32,
    pub charge: i32,
    /// Per run.
    pub cells: Vec<Option<Cell>>,
}

impl Consensus {
    pub fn n_detected(&self) -> usize {
        self.cells.iter().filter(|c| c.is_some_and(|c| c.feature.is_some())).count()
    }
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Warps of each run onto the reference (the run with most features).
pub fn warps(runs: &[Vec<Feature>], p: &AlignParams) -> (usize, Vec<Warp>, Vec<usize>) {
    let reference = (0..runs.len()).max_by_key(|&r| runs[r].len()).unwrap_or(0);
    let mut out = Vec::new();
    let mut n_marks = Vec::new();
    for (r, f) in runs.iter().enumerate() {
        if r == reference {
            out.push(Warp::identity());
            n_marks.push(0);
            continue;
        }
        let m = landmarks(f, &runs[reference], p);
        n_marks.push(m.len());
        out.push(fit_warp(&m, p));
    }
    (reference, out, n_marks)
}

/// Cluster the features of all runs into consensus features.
pub fn cluster(runs: &[Vec<Feature>], warps: &[Warp], p: &AlignParams) -> Vec<Consensus> {
    struct Item {
        run: usize,
        idx: usize,
        mz: f64,
        rt: f32,
        fwhm: f32,
        height: f32,
    }
    let mut items: Vec<Item> = Vec::new();
    for (r, fs) in runs.iter().enumerate() {
        for (i, f) in fs.iter().enumerate() {
            items.push(Item { run: r, idx: i, mz: f.mz(), rt: warps[r].apply(f.rt()), fwhm: f.mono.fwhm, height: f.mono.height });
        }
    }
    items.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    let mut by_height: Vec<usize> = (0..items.len()).collect();
    by_height.sort_by(|&a, &b| items[b].height.total_cmp(&items[a].height));
    let mut used = vec![false; items.len()];
    let mut out = Vec::new();
    for &s in &by_height {
        if used[s] {
            continue;
        }
        used[s] = true;
        let (smz, srt) = (items[s].mz, items[s].rt);
        let tol = smz * p.ppm * 1e-6;
        let lo = items.partition_point(|it| it.mz < smz - tol);
        // best per run: smallest normalised distance
        let mut best: Vec<Option<(usize, f64)>> = vec![None; runs.len()];
        best[items[s].run] = Some((s, 0.0));
        for j in lo..items.len() {
            let it = &items[j];
            if it.mz > smz + tol {
                break;
            }
            // broad peaks have unstable apexes: the RT tolerance grows to
            // half the narrower peak's FWHM
            let rt_tol = p.rt_tol.max(0.5 * items[s].fwhm.min(it.fwhm));
            if used[j] || it.run == items[s].run || (it.rt - srt).abs() > rt_tol {
                continue;
            }
            let d = ((it.mz - smz) / tol).powi(2) + (((it.rt - srt) / rt_tol) as f64).powi(2);
            if best[it.run].is_none_or(|b| d < b.1) {
                best[it.run] = Some((j, d));
            }
        }
        let members: Vec<usize> = best.iter().flatten().map(|b| b.0).collect();
        for &j in &members {
            used[j] = true;
        }
        let mut mzs: Vec<f32> = Vec::new();
        let (mut rts, mut starts, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        let mut cells: Vec<Option<Cell>> = vec![None; runs.len()];
        let mut charges: Vec<i32> = Vec::new();
        let mut wmz = (0f64, 0f64);
        for &j in &members {
            let it = &items[j];
            let f = &runs[it.run][it.idx];
            let w = &warps[it.run];
            wmz.0 += f.mz() * f.mono.height as f64;
            wmz.1 += f.mono.height as f64;
            mzs.push(f.mz() as f32);
            rts.push(it.rt);
            starts.push(w.apply(f.mono.rt_start));
            ends.push(w.apply(f.mono.rt_end));
            if f.charge > 0 {
                charges.push(f.charge);
            }
            cells[it.run] = Some(Cell {
                feature: Some(it.idx),
                area: f.mono.area,
                height: f.mono.height,
                rt: f.rt(),
                snr: f.mono.snr,
            });
        }
        charges.sort_unstable();
        out.push(Consensus {
            mz: wmz.0 / wmz.1,
            rt: median(&mut rts),
            rt_start: median(&mut starts),
            rt_end: median(&mut ends),
            charge: charges.get(charges.len() / 2).copied().unwrap_or(0),
            cells,
        });
    }
    let mut out = merge_complementary(out, p);
    out.sort_by(|a, b| a.rt.total_cmp(&b.rt).then(a.mz.total_cmp(&b.mz)));
    out
}

/// Merge consensus features that are one compound split by apex drift:
/// m/z within `ppm`, overlapping RT ranges, apexes within `3 * rt_tol`, and
/// no run in common. Closest pairs first; a merge is refused once the runs
/// would overlap. (Overloaded peaks move their apex with the amount
/// injected, so a chain of runs can exceed `rt_tol` end to end.)
pub fn merge_complementary(cons: Vec<Consensus>, p: &AlignParams) -> Vec<Consensus> {
    let n = cons.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cons[a].mz.total_cmp(&cons[b].mz));
    let runs_of = |c: &Consensus| -> Vec<bool> { c.cells.iter().map(|x| x.is_some()).collect() };
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (oi, &i) in order.iter().enumerate() {
        let tol = cons[i].mz * p.ppm * 1e-6;
        for &j in &order[oi + 1..] {
            if cons[j].mz - cons[i].mz > tol {
                break;
            }
            let (a, b) = (&cons[i], &cons[j]);
            let d = (a.rt - b.rt).abs();
            let overlap = a.rt_start < b.rt_end && b.rt_start < a.rt_end;
            let disjoint = a.cells.iter().zip(&b.cells).all(|(x, y)| x.is_none() || y.is_none());
            if overlap && disjoint && d <= 3.0 * p.rt_tol {
                pairs.push((d, i, j));
            }
        }
    }
    if pairs.is_empty() {
        return cons;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut occupied: Vec<Vec<bool>> = cons.iter().map(runs_of).collect();
    let mut size: Vec<f32> = cons.iter().map(|c| c.cells.iter().filter(|x| x.is_some()).count() as f32).collect();
    let mut cons = cons;
    for (_, i, j) in pairs {
        let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
        if ri == rj || occupied[ri].iter().zip(&occupied[rj]).any(|(x, y)| *x && *y) {
            continue;
        }
        // fold rj into ri
        let (wi, wj) = (size[ri], size[rj]);
        let other = cons[rj].clone();
        let c = &mut cons[ri];
        let w = wi + wj;
        c.mz = (c.mz * wi as f64 + other.mz * wj as f64) / w as f64;
        c.rt = (c.rt * wi + other.rt * wj) / w;
        c.rt_start = c.rt_start.min(other.rt_start);
        c.rt_end = c.rt_end.max(other.rt_end);
        if c.charge == 0 {
            c.charge = other.charge;
        }
        for (x, y) in c.cells.iter_mut().zip(other.cells) {
            if x.is_none() {
                *x = y;
            }
        }
        let occ_j = occupied[rj].clone();
        for (x, y) in occupied[ri].iter_mut().zip(occ_j) {
            *x |= y;
        }
        size[ri] = w;
        parent[rj] = ri;
    }
    cons.into_iter().enumerate().filter(|(k, _)| find(&mut parent, *k) == *k).map(|(_, c)| c).collect()
}

/// Area and height of the MS1 signal at `mz` (+- `ppm`) over `[t0, t1]`
/// (seconds, run time): per scan the most intense centroid in tolerance,
/// integrated by trapezoids. Returns (area, height, apex RT).
pub fn integrate(ms1: &Ms1, mz: f64, ppm: f64, t0: f32, t1: f32) -> (f32, f32, f32) {
    let lo = ms1.rt.partition_point(|&t| t < t0);
    let hi = ms1.rt.partition_point(|&t| t <= t1);
    let tol = mz * ppm * 1e-6;
    let mut prev: Option<(f32, f32)> = None;
    let (mut area, mut height, mut apex) = (0f32, 0f32, (t0 + t1) / 2.0);
    for s in lo..hi {
        let r = ms1.range(s);
        let m = &ms1.mz[r.clone()];
        let a = m.partition_point(|&x| x < mz - tol);
        let b = m.partition_point(|&x| x <= mz + tol);
        let v = (a..b).map(|k| ms1.intensity[r.start + k]).fold(0f32, f32::max);
        let t = ms1.rt[s];
        if let Some((pt, pv)) = prev {
            area += (pv + v) * 0.5 * (t - pt);
        }
        if v > height {
            height = v;
            apex = t;
        }
        prev = Some((t, v));
    }
    (area, height, apex)
}

/// Fill the missing cells from the runs' MS1 data. Each filled cell gets
/// its apex height over the run's noise level ([`Cell::snr`]). Returns the
/// number of cells filled and of those at noise level.
pub fn gap_fill(cons: &mut [Consensus], ms1: &[&Ms1], warps: &[Warp], ppm: f64) -> (usize, usize) {
    use rayon::prelude::*;
    let noise: Vec<f32> = ms1.par_iter().map(|m| crate::traces::noise_level(m)).collect();
    cons.par_iter_mut().for_each(|c| {
        for (r, cell) in c.cells.iter_mut().enumerate() {
            if cell.is_some() {
                continue;
            }
            let (t0, t1) = (warps[r].invert(c.rt_start), warps[r].invert(c.rt_end));
            let (area, height, apex) = integrate(ms1[r], c.mz, ppm, t0, t1);
            let snr = if noise[r] > 0.0 { height / noise[r] } else { 0.0 };
            *cell = Some(Cell { feature: None, area, height, rt: apex, snr });
        }
    });
    let filled = cons.iter().flat_map(|c| c.cells.iter()).flatten().filter(|x| x.feature.is_none());
    let (n, n_noise) = filled.fold((0, 0), |(n, k), x| (n + 1, k + usize::from(x.is_noise())));
    (n, n_noise)
}

/// Write the consensus features as a table: one row per consensus, then
/// per run the area, and a flag block: 1 detected, 0 gap-filled, -1
/// gap-filled with the apex at noise level (below [`FILL_MIN_SNR`] times
/// the run's noise: no peak; the area is an upper bound).
pub fn write_matrix(w: &mut impl std::io::Write, cons: &[Consensus], names: &[String], polarity: i8, first_id: usize, header: bool) -> std::io::Result<()> {
    if header {
        write!(w, "consensus_id\tpolarity\tmz\trt\trt_start\trt_end\tcharge\tn_detected")?;
        for n in names {
            write!(w, "\tarea:{n}")?;
        }
        for n in names {
            write!(w, "\tdetected:{n}")?;
        }
        writeln!(w)?;
    }
    for (k, c) in cons.iter().enumerate() {
        write!(w, "C{}\t{}\t{:.5}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}", first_id + k, polarity, c.mz, c.rt, c.rt_start, c.rt_end, c.charge, c.n_detected())?;
        for cell in &c.cells {
            match cell {
                Some(x) => write!(w, "\t{:.4e}", x.area)?,
                None => write!(w, "\t")?,
            }
        }
        for cell in &c.cells {
            let flag = match cell {
                Some(x) if x.feature.is_some() => 1,
                Some(x) if x.is_noise() => -1,
                _ => 0,
            };
            write!(w, "\t{flag}")?;
        }
        writeln!(w)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peaks::Peak;
    use crate::run::LcmsRun;

    fn feat(mz: f64, rt: f32, iso: bool) -> Feature {
        let mono = Peak {
            trace: 0,
            mz,
            mz_sd_ppm: 0.0,
            rt,
            rt_start: rt - 5.0,
            rt_end: rt + 5.0,
            fwhm: 4.0,
            height: 1e6,
            area: 1e7,
            snr: 100.0,
            n_points: 20,
            first_scan: 0,
            profile: vec![],
        };
        let isotopes = if iso { vec![mono.clone()] } else { vec![] };
        Feature { mono, charge: if iso { 1 } else { 0 }, isotopes, ms2: vec![], adduct: None }
    }

    #[test]
    fn loess_reproduces_a_line() {
        let x: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let y: Vec<f32> = x.iter().map(|v| 2.0 * v + 3.0).collect();
        let f = loess(&x, &y, 0.3, &[0.0, 50.5, 99.0]);
        assert!((f[0] - 3.0).abs() < 1e-3 && (f[1] - 104.0).abs() < 1e-3 && (f[2] - 201.0).abs() < 1e-3, "{f:?}");
    }

    #[test]
    fn warp_recovers_drift() {
        // run 1 is the reference shifted by 1% + 8 s
        let reference: Vec<Feature> = (0..200).map(|i| feat(200.0 + i as f64 * 2.37, 60.0 + i as f32 * 5.0, true)).collect();
        let shifted: Vec<Feature> = reference.iter().map(|f| feat(f.mz(), f.rt() * 1.01 + 8.0, true)).collect();
        let p = AlignParams::default();
        let m = landmarks(&shifted, &reference, &p);
        assert!(m.len() > 150, "{}", m.len());
        let w = fit_warp(&m, &p);
        for t in [100.0f32, 500.0, 1000.0] {
            let back = w.apply(t * 1.01 + 8.0);
            assert!((back - t).abs() < 0.5, "{t} -> {back}");
            assert!((w.invert(t) - (t * 1.01 + 8.0)).abs() < 0.5);
        }
    }

    #[test]
    fn merges_drifting_chain() {
        // apex drifts 4 s per run over 6 runs: 20 s end to end
        let runs: Vec<Vec<Feature>> = (0..6).map(|r| vec![feat(300.0, 100.0 - 4.0 * r as f32, false)]).collect();
        let w = vec![Warp::identity(); 6];
        let p = AlignParams { rt_tol: 6.0, ..Default::default() };
        let c = cluster(&runs, &w, &p);
        assert_eq!(c.len(), 1, "{c:?}");
        assert_eq!(c[0].n_detected(), 6);
        // two compounds 40 s apart stay apart
        let runs = vec![vec![feat(300.0, 100.0, false)], vec![feat(300.0, 140.0, false)]];
        assert_eq!(cluster(&runs, &w[..2], &p).len(), 2);
    }

    #[test]
    fn clusters_and_fills() {
        let a = vec![feat(300.0, 100.0, false), feat(400.0, 200.0, false)];
        let b = vec![feat(300.0 * (1.0 + 3e-6), 104.0, false)];
        let runs = vec![a, b];
        let w = vec![Warp::identity(), Warp::identity()];
        let mut c = cluster(&runs, &w, &AlignParams::default());
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].n_detected(), 2);
        assert_eq!(c[1].n_detected(), 1);
        // run b has signal at 400 around 200 s: a triangle of height 1e5
        let scans: Vec<(f32, Vec<(f64, f32)>)> =
            (0..100).map(|i| (150.0 + i as f32, vec![(400.0001, (1e5 - 1e4 * (150.0 + i as f32 - 200.0).abs()).max(0.0))])).collect();
        let rb = LcmsRun::from_ms1(scans);
        let ra = LcmsRun::from_ms1(vec![(0.0, vec![])]);
        let (n_filled, _) = gap_fill(&mut c, &[&ra.ms1, &rb.ms1], &w, 10.0);
        assert!(n_filled > 0);
        let cell = c[1].cells[1].unwrap();
        assert!(cell.feature.is_none());
        assert!((cell.height - 1e5).abs() < 1.0);
        // window 195..205 s of a triangle 190..210 s
        assert!((cell.area - 7.5e5).abs() < 1e3, "{}", cell.area);
    }

    #[test]
    fn fills_at_noise_level_are_flagged() {
        // noise centroids of intensity 100 everywhere; a peak at 400 (1e5)
        // and only noise-level signal (150) at 500
        let scans: Vec<(f32, Vec<(f64, f32)>)> = (0..100)
            .map(|i| {
                let t = 150.0 + i as f32;
                let mut v: Vec<(f64, f32)> = (0..50).map(|k| (100.0 + 17.3 * k as f64, 100.0)).collect();
                v.push((400.0001, (1e5 - 1e4 * (t - 200.0).abs()).max(100.0)));
                v.push((500.0002, 150.0));
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                (t, v)
            })
            .collect();
        let run = LcmsRun::from_ms1(scans);
        let cons = |mz: f64| Consensus {
            mz,
            rt: 200.0,
            rt_start: 195.0,
            rt_end: 205.0,
            charge: 1,
            cells: vec![None],
        };
        let mut c = vec![cons(400.0), cons(500.0)];
        let (n, n_noise) = gap_fill(&mut c, &[&run.ms1], &[Warp::identity()], 10.0);
        assert_eq!((n, n_noise), (2, 1));
        assert!(!c[0].cells[0].unwrap().is_noise());
        assert!(c[1].cells[0].unwrap().is_noise());
        let mut out = Vec::new();
        write_matrix(&mut out, &c, &["r".into()], 1, 1, false).unwrap();
        let text = String::from_utf8(out).unwrap();
        let flags: Vec<&str> = text.lines().map(|l| l.rsplit('\t').next().unwrap()).collect();
        assert_eq!(flags, ["0", "-1"]);
    }
}
