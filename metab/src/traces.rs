//! Mass trace detection: centroids of consecutive MS1 scans with the same
//! m/z, followed from intense seeds outwards in retention time.
//!
//! The algorithm follows the idea of OpenMS `MassTraceDetection` (BSD-3,
//! Kenar et al. 2014): seeds in decreasing intensity, each extended in both
//! directions with the nearest unused centroid within a ppm tolerance of the
//! trace's running weighted mean m/z, until too many consecutive scans miss.
//! It is a re-implementation, not a port of that code.

use crate::run::Ms1;

#[derive(Debug, Clone)]
pub struct TraceParams {
    /// m/z tolerance around the running trace m/z, ppm.
    pub ppm: f64,
    /// A seed must be at least this intense.
    pub min_seed_intensity: f32,
    /// Consecutive scans without a matching centroid that end a trace.
    pub max_gap: usize,
    /// Minimum number of centroids in a trace.
    pub min_points: usize,
}

impl Default for TraceParams {
    fn default() -> Self {
        Self {
            ppm: 10.0,
            min_seed_intensity: 0.0,
            max_gap: 2,
            min_points: 5,
        }
    }
}

/// A mass trace: one centroid per scan over `first_scan..first_scan +
/// mz.len()`. Scans without a centroid hold m/z `NaN` and intensity 0.
#[derive(Debug, Clone)]
pub struct MassTrace {
    pub first_scan: usize,
    pub mz: Vec<f64>,
    pub intensity: Vec<f32>,
    /// Intensity-weighted mean m/z.
    pub centroid_mz: f64,
}

impl MassTrace {
    pub fn last_scan(&self) -> usize {
        self.first_scan + self.mz.len() - 1
    }

    pub fn n_points(&self) -> usize {
        self.intensity.iter().filter(|&&i| i > 0.0).count()
    }
}

/// Median of the MS1 centroid intensities: a rough noise level for
/// instrument-centroided data, where most centroids are noise.
pub fn noise_level(ms1: &Ms1) -> f32 {
    if ms1.intensity.is_empty() {
        return 0.0;
    }
    let mut v = ms1.intensity.clone();
    let mid = v.len() / 2;
    let (_, m, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *m
}

/// Weighted mean m/z accumulator.
#[derive(Default)]
struct Mean {
    wm: f64,
    w: f64,
}

impl Mean {
    fn add(&mut self, mz: f64, i: f32) {
        self.wm += mz * i as f64;
        self.w += i as f64;
    }
    fn get(&self) -> f64 {
        self.wm / self.w
    }
}

/// Detect mass traces in the MS1 scans.
pub fn detect(ms1: &Ms1, p: &TraceParams) -> Vec<MassTrace> {
    let n = ms1.n_peaks();
    let mut seeds: Vec<u32> = (0..n as u32).filter(|&k| ms1.intensity[k as usize] >= p.min_seed_intensity).collect();
    seeds.sort_unstable_by(|a, b| ms1.intensity[*b as usize].total_cmp(&ms1.intensity[*a as usize]));
    let mut used = vec![false; n];
    let scan_of: Vec<u32> = {
        let mut v = vec![0u32; n];
        for i in 0..ms1.len() {
            for k in ms1.range(i) {
                v[k] = i as u32;
            }
        }
        v
    };
    let mut traces = Vec::new();
    // (scan, peak) of the trace being built, per direction
    let mut fwd: Vec<(usize, usize)> = Vec::new();
    let mut bwd: Vec<(usize, usize)> = Vec::new();
    for &seed in &seeds {
        let seed = seed as usize;
        if used[seed] {
            continue;
        }
        used[seed] = true;
        let s0 = scan_of[seed] as usize;
        let mut mean = Mean::default();
        mean.add(ms1.mz[seed], ms1.intensity[seed]);
        fwd.clear();
        bwd.clear();
        // extend alternately in both directions so the running mean grows
        // around the apex
        let (mut up, mut down) = (s0 + 1, s0 as isize - 1);
        let (mut gap_up, mut gap_down) = (0usize, 0usize);
        let (mut open_up, mut open_down) = (true, true);
        while open_up || open_down {
            if open_up {
                if up >= ms1.len() {
                    open_up = false;
                } else {
                    let c = mean.get();
                    match ms1.nearest(up, c, c * p.ppm * 1e-6).filter(|&k| !used[k]) {
                        Some(k) => {
                            used[k] = true;
                            mean.add(ms1.mz[k], ms1.intensity[k]);
                            fwd.push((up, k));
                            gap_up = 0;
                        }
                        None => {
                            gap_up += 1;
                            open_up = gap_up <= p.max_gap;
                        }
                    }
                    up += 1;
                }
            }
            if open_down {
                if down < 0 {
                    open_down = false;
                } else {
                    let c = mean.get();
                    match ms1.nearest(down as usize, c, c * p.ppm * 1e-6).filter(|&k| !used[k]) {
                        Some(k) => {
                            used[k] = true;
                            mean.add(ms1.mz[k], ms1.intensity[k]);
                            bwd.push((down as usize, k));
                            gap_down = 0;
                        }
                        None => {
                            gap_down += 1;
                            open_down = gap_down <= p.max_gap;
                        }
                    }
                    down -= 1;
                }
            }
        }
        let npts = 1 + fwd.len() + bwd.len();
        if npts < p.min_points {
            continue;
        }
        let first = bwd.last().map(|x| x.0).unwrap_or(s0);
        let last = fwd.last().map(|x| x.0).unwrap_or(s0);
        let len = last - first + 1;
        let mut mz = vec![f64::NAN; len];
        let mut intensity = vec![0f32; len];
        for &(s, k) in bwd.iter().chain(fwd.iter()).chain(std::iter::once(&(s0, seed))) {
            mz[s - first] = ms1.mz[k];
            intensity[s - first] = ms1.intensity[k];
        }
        traces.push(MassTrace {
            first_scan: first,
            mz,
            intensity,
            centroid_mz: mean.get(),
        });
    }
    traces
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::LcmsRun;

    #[test]
    fn two_traces_and_noise() {
        // 30 scans; a Gaussian at m/z 200.1 and one at 200.1 + 15 ppm, both
        // apex at scan 15, plus a lone peak
        let mut scans = Vec::new();
        for s in 0..30 {
            let g = (-((s as f32 - 15.0) / 3.0).powi(2) / 2.0).exp();
            let mut p = vec![(200.1, 1e6 * g), (200.1 * (1.0 + 15e-6), 5e5 * g)];
            if s == 3 {
                p.push((300.0, 1e7));
            }
            p.retain(|x| x.1 > 1e3);
            scans.push((s as f32, p));
        }
        let run = LcmsRun::from_ms1(scans);
        let t = detect(
            &run.ms1,
            &TraceParams {
                ppm: 5.0,
                ..Default::default()
            },
        );
        assert_eq!(t.len(), 2);
        assert!((t[0].centroid_mz - 200.1).abs() < 1e-6);
        assert!(t.iter().all(|t| t.n_points() >= 15));
    }
}
