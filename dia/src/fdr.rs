//! Target-decoy scoring: a semi-supervised linear discriminant (as
//! Percolator and PyProphet) and q-values.

/// q-values of scores (higher is better): for each item, the smallest
/// `decoys / targets` among score thresholds that include it.
pub fn qvalues(scores: &[f32], decoy: &[bool]) -> Vec<f32> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let mut q = vec![1.0f32; scores.len()];
    let (mut t, mut d) = (0usize, 0usize);
    let mut fdr = vec![0f32; order.len()];
    for (k, &i) in order.iter().enumerate() {
        if decoy[i] {
            d += 1;
        } else {
            t += 1;
        }
        fdr[k] = d as f32 / t.max(1) as f32;
    }
    let mut min = f32::INFINITY;
    for k in (0..order.len()).rev() {
        min = min.min(fdr[k]);
        q[order[k]] = min.min(1.0);
    }
    q
}

/// Solve `A x = b` for a symmetric positive definite `A` (row-major, n x n)
/// by Cholesky decomposition.
pub(crate) fn solve_spd(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut y = vec![0f64; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i * n + k] * y[k]).sum();
        y[i] = (b[i] - s) / l[i * n + i];
    }
    let mut x = vec![0f64; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| l[k * n + i] * x[k]).sum();
        x[i] = (y[i] - s) / l[i * n + i];
    }
    Some(x)
}

/// Linear discriminant direction separating `pos` from `neg` rows of `x`
/// (`n` features each), with a ridge term for stability.
pub fn lda(x: &[Vec<f32>], pos: &[usize], neg: &[usize]) -> Option<Vec<f64>> {
    let n = x.first()?.len();
    let mean = |idx: &[usize]| -> Vec<f64> {
        let mut m = vec![0f64; n];
        for &i in idx {
            for (a, v) in m.iter_mut().zip(&x[i]) {
                *a += *v as f64;
            }
        }
        m.iter_mut().for_each(|a| *a /= idx.len().max(1) as f64);
        m
    };
    let (mp, mn) = (mean(pos), mean(neg));
    let mut s = vec![0f64; n * n];
    for (idx, m) in [(pos, &mp), (neg, &mn)] {
        for &i in idx {
            for a in 0..n {
                let da = x[i][a] as f64 - m[a];
                for b in 0..=a {
                    s[a * n + b] += da * (x[i][b] as f64 - m[b]);
                }
            }
        }
    }
    let total = (pos.len() + neg.len()).max(1) as f64;
    for a in 0..n {
        for b in 0..=a {
            s[a * n + b] /= total;
            s[b * n + a] = s[a * n + b];
        }
        s[a * n + a] += 1e-3;
    }
    let d: Vec<f64> = mp.iter().zip(&mn).map(|(p, q)| p - q).collect();
    solve_spd(&s, &d)
}

/// Standardise columns in place (zero mean, unit variance over all rows).
pub fn standardise(x: &mut [Vec<f32>]) {
    let Some(n) = x.first().map(|r| r.len()) else { return };
    for j in 0..n {
        let m = x.iter().map(|r| r[j] as f64).sum::<f64>() / x.len() as f64;
        let v = x.iter().map(|r| (r[j] as f64 - m).powi(2)).sum::<f64>() / x.len() as f64;
        let sd = if v > 0.0 { v.sqrt() } else { 1.0 };
        for r in x.iter_mut() {
            r[j] = ((r[j] as f64 - m) / sd) as f32;
        }
    }
}

/// Semi-supervised scoring of precursors. `x[i]` are the (standardised)
/// features of the best candidate of precursor `i`. Starts from feature
/// `initial` and refits an LDA on targets at `train_fdr` against all
/// decoys `iterations` times. Returns the scores and the weights.
pub fn semi_supervised(x: &[Vec<f32>], decoy: &[bool], initial: usize, train_fdr: f32, iterations: usize) -> (Vec<f32>, Vec<f64>) {
    let n = x.first().map(|r| r.len()).unwrap_or(0);
    let mut w = vec![0f64; n];
    if n > initial {
        w[initial] = 1.0;
    }
    let score = |w: &[f64]| -> Vec<f32> { x.iter().map(|r| r.iter().zip(w).map(|(a, b)| *a as f64 * b).sum::<f64>() as f32).collect() };
    let mut s = score(&w);
    let neg: Vec<usize> = (0..x.len()).filter(|&i| decoy[i]).collect();
    for _ in 0..iterations {
        let q = qvalues(&s, decoy);
        let pos: Vec<usize> = (0..x.len()).filter(|&i| !decoy[i] && q[i] <= train_fdr).collect();
        if pos.len() < 10 || neg.len() < 10 {
            break;
        }
        match lda(x, &pos, &neg) {
            Some(v) => w = v,
            None => break,
        }
        s = score(&w);
    }
    (s, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qvalue_basic() {
        let s = [5.0, 4.0, 3.0, 2.0, 1.0];
        let d = [false, false, true, false, true];
        let q = qvalues(&s, &d);
        assert_eq!(q[0], 0.0);
        assert_eq!(q[1], 0.0);
        // at score 2: 1 decoy / 3 targets
        assert!((q[3] - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn lda_separates() {
        // feature 1 separates; feature 0 is noise
        let mut x: Vec<Vec<f32>> = (0..400).map(|i| vec![((i * 37) % 11) as f32, if i < 200 { 2.0 } else { 0.0 } + ((i * 13) % 7) as f32 * 0.1]).collect();
        let decoy: Vec<bool> = (0..400).map(|i| i >= 200).collect();
        standardise(&mut x);
        let (s, w) = semi_supervised(&x, &decoy, 0, 0.1, 3);
        assert!(w[1].abs() > w[0].abs() * 5.0, "{w:?}");
        let q = qvalues(&s, &decoy);
        assert!(q.iter().zip(&decoy).filter(|(q, d)| !**d && **q < 0.01).count() > 150);
        assert!(solve_spd(&[4.0, 2.0, 2.0, 3.0], &[2.0, 1.0]).unwrap().iter().zip([0.5, 0.0]).all(|(a, b)| (a - b).abs() < 1e-9));
    }
}
