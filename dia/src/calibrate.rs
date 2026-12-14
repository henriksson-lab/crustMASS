//! Retention time calibration: a monotone curve from predicted (normalised)
//! to observed retention time, fitted as running medians of equal-count
//! bins with linear interpolation; plus robust location and spread
//! estimates for mass errors.

/// Piecewise linear map through `(x, y)` knots, extrapolated linearly
/// from the outer segments.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Curve {
    pub knots: Vec<(f32, f32)>,
}

impl Curve {
    pub fn linear(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { knots: vec![(x0, y0), (x1, y1)] }
    }

    pub fn eval(&self, x: f32) -> f32 {
        let k = &self.knots;
        if k.len() == 1 {
            return k[0].1;
        }
        let i = k.partition_point(|p| p.0 < x).clamp(1, k.len() - 1);
        let (a, b) = (k[i - 1], k[i]);
        if b.0 == a.0 {
            return a.1;
        }
        a.1 + (x - a.0) * (b.1 - a.1) / (b.0 - a.0)
    }

    /// Fit through points: sorted by x, cut into bins of `per_bin` points,
    /// each bin contributing (median x, median y); then made monotone
    /// increasing (pool adjacent violators on the knot values).
    pub fn fit(points: &[(f32, f32)], per_bin: usize) -> Option<Self> {
        if points.len() < 2 * per_bin.max(1) {
            return None;
        }
        let mut p = points.to_vec();
        p.sort_by(|a, b| a.0.total_cmp(&b.0));
        let bins = (p.len() / per_bin).max(2);
        let mut knots: Vec<(f32, f32)> = (0..bins)
            .map(|b| {
                let s = &p[b * p.len() / bins..(b + 1) * p.len() / bins];
                let mut xs: Vec<f32> = s.iter().map(|q| q.0).collect();
                let mut ys: Vec<f32> = s.iter().map(|q| q.1).collect();
                (median(&mut xs), median(&mut ys))
            })
            .collect();
        // pool adjacent violators on y
        let mut blocks: Vec<(f32, usize)> = Vec::new();
        for &(_, y) in &knots {
            blocks.push((y, 1));
            while blocks.len() > 1 && blocks[blocks.len() - 2].0 > blocks[blocks.len() - 1].0 {
                let (y2, n2) = blocks.pop().unwrap();
                let (y1, n1) = blocks.pop().unwrap();
                blocks.push(((y1 * n1 as f32 + y2 * n2 as f32) / (n1 + n2) as f32, n1 + n2));
            }
        }
        let ys: Vec<f32> = blocks.iter().flat_map(|(y, n)| std::iter::repeat(*y).take(*n)).collect();
        for (k, y) in knots.iter_mut().zip(ys) {
            k.1 = y;
        }
        knots.dedup_by(|a, b| a.0 == b.0);
        Some(Self { knots })
    }
}

/// Median (sorts the slice); 0 for empty input.
pub fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// The `q` quantile (nearest rank; sorts the slice).
pub fn quantile(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let i = ((v.len() - 1) as f32 * q).round() as usize;
    v[i.min(v.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve() {
        let c = Curve::linear(0.0, 0.0, 1.0, 100.0);
        assert_eq!(c.eval(0.5), 50.0);
        assert_eq!(c.eval(2.0), 200.0);
        // noisy quadratic, with a few outliers
        let pts: Vec<(f32, f32)> = (0..1000)
            .map(|i| {
                let x = i as f32 / 1000.0;
                let y = 600.0 * x * x + if i % 97 == 0 { 300.0 } else { ((i * 7919) % 13) as f32 - 6.0 };
                (x, y)
            })
            .collect();
        let c = Curve::fit(&pts, 50).unwrap();
        assert!((c.eval(0.5) - 150.0).abs() < 8.0, "{}", c.eval(0.5));
        assert!(c.knots.windows(2).all(|w| w[0].1 <= w[1].1));
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
    }
}

const AMINO_ACIDS: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

/// Sequence features of the retention time correction: intercept,
/// composition, length, modification counts, the residues at the first two
/// and last two positions, and the calibrated prediction (in ks).
pub fn rt_features(pep: &crate::peptide::Peptide, n_mods: usize, calibrated: f32) -> Vec<f64> {
    let s = &pep.sequence;
    let mut v = vec![1.0];
    v.extend(AMINO_ACIDS.iter().map(|a| s.iter().filter(|r| *r == a).count() as f64));
    v.push(s.len() as f64);
    let mut mods = vec![0f64; n_mods];
    for &(_, k) in &pep.mods {
        mods[k as usize] += 1.0;
    }
    v.extend(mods);
    for pos in [0, 1, s.len() - 2, s.len() - 1] {
        v.extend(AMINO_ACIDS.iter().map(|a| (s[pos] == *a) as u8 as f64));
    }
    v.push(calibrated as f64 / 1000.0);
    v
}

/// A ridge regression of the calibrated retention time's residual on
/// sequence features ([`rt_features`]): the predictor's errors are partly
/// specific to the chromatography, and composition explains about a third
/// of them (Astral HYE: |error| q95 55 s to 40 s).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RtCorrection {
    pub n_mods: usize,
    pub w: Vec<f64>,
}

impl RtCorrection {
    pub fn fit(x: &[Vec<f64>], r: &[f64], n_mods: usize, lambda: f64) -> Option<Self> {
        let d = x.first()?.len();
        let mut a = vec![0f64; d * d];
        let mut b = vec![0f64; d];
        for (row, y) in x.iter().zip(r) {
            for i in 0..d {
                b[i] += row[i] * y;
                for j in 0..=i {
                    a[i * d + j] += row[i] * row[j];
                }
            }
        }
        for i in 0..d {
            for j in 0..i {
                a[j * d + i] = a[i * d + j];
            }
            a[i * d + i] += lambda;
        }
        Some(Self { n_mods, w: crate::fdr::solve_spd(&a, &b)? })
    }

    pub fn eval(&self, x: &[f64]) -> f32 {
        self.w.iter().zip(x).map(|(w, v)| w * v).sum::<f64>() as f32
    }
}
