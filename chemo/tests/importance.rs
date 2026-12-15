//! Selectivity ratio and sMC: definitions and exact identities.

#![allow(clippy::needless_range_loop)]

use chemo::stats::{f_cdf, Rng};
use chemo::{LatentModel, Mat, Opls, OplsOptions, Pls, PlsOptions, Scaling};

/// 40 x 15 data; variables 0..4 carry y, 4..8 a structured y-orthogonal
/// factor, the rest noise.
fn data(seed: u64) -> (Mat, Vec<f64>) {
    let mut r = Rng::new(seed);
    let n = 40;
    let y: Vec<f64> = (0..n).map(|_| r.normal()).collect();
    let o: Vec<f64> = (0..n).map(|_| 2.0 * r.normal()).collect();
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..15)
                .map(|j| {
                    5.0 + if j < 4 { y[i] * (1.0 + j as f64 * 0.2) } else { 0.0 }
                        + if (2..8).contains(&j) { o[i] } else { 0.0 }
                        + 0.4 * r.normal()
                })
                .collect()
        })
        .collect();
    (Mat::from_rows(&rows).unwrap(), y)
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    let d = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>();
    d(a, b) / (d(a, a) * d(b, b)).sqrt()
}

/// Scaled X as a dense matrix.
fn scaled(x: &Mat, m: &impl LatentModel) -> Mat {
    let s = m.x_scaler();
    let mut z = x.clone();
    for j in 0..z.ncols() {
        let (mu, sd) = (s.mean[j], s.scale[j]);
        z.col_mut(j).iter_mut().for_each(|v| *v = (*v - mu) / sd);
    }
    z
}

#[test]
fn selectivity_ratio_of_one_component_pls_is_r2_over_one_minus_r2() {
    let (x, y) = data(1);
    let m = Pls::fit(&x, &Mat::from_column(&y), &PlsOptions { n_components: Some(1), folds: None, ..Default::default() })
        .unwrap();
    let sr = m.selectivity_ratio(&x, 0).unwrap();
    let r2 = m.r2_per_variable();
    let res = m.residuals();
    for j in 0..15 {
        assert!(close(sr.explained[j] + sr.residual[j], res.col_ss_total[j], 1e-10));
        assert!(close(sr.residual[j], res.col_ss[j], 1e-9), "residual {j}");
        assert!(close(sr.statistic[j], r2[j] / (1.0 - r2[j]), 1e-8), "SR {j}");
        assert!(close(sr.p_value[j], 1.0 - f_cdf(sr.statistic[j], 39.0, 38.0), 1e-12));
    }
    assert!(corr(&sr.scores, m.scores.col(0)).abs() > 1.0 - 1e-12);
}

#[test]
fn opls_target_projection_is_the_predictive_component() {
    let (x, y) = data(2);
    let o = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), folds: None, ..Default::default() }).unwrap();
    let sr = o.selectivity_ratio(&x, 0).unwrap();
    assert!(corr(&sr.scores, o.scores.col(0)).abs() > 1.0 - 1e-10);
    // y variables rank first; the orthogonal factor does not lift 4..8.
    let min_y = (0..4).map(|j| sr.statistic[j]).fold(f64::INFINITY, f64::min);
    let max_other = (4..15).map(|j| sr.statistic[j]).fold(0.0, f64::max);
    assert!(min_y > 5.0 * max_other, "{:?}", sr.statistic);
    // Same as PLS with the same total number of components.
    let p = Pls::fit(&x, &Mat::from_column(&y), &PlsOptions { n_components: Some(2), folds: None, ..Default::default() })
        .unwrap();
    let sp = p.selectivity_ratio(&x, 0).unwrap();
    for j in 0..15 {
        assert!(close(sr.statistic[j], sp.statistic[j], 1e-7), "{j}");
    }
}

#[test]
fn smc_matches_its_definition() {
    let (x, y) = data(3);
    let o = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), folds: None, ..Default::default() }).unwrap();
    let s = o.smc(&x, 0).unwrap();
    let z = scaled(&x, &o);
    let b = o.coefficients();
    let bb: f64 = b.col(0).iter().map(|v| v * v).sum();
    for j in 0..15 {
        let (mut e, mut r) = (0.0, 0.0);
        for i in 0..40 {
            let xb: f64 = (0..15).map(|k| z.get(i, k) * b.get(k, 0)).sum();
            let fit = xb * b.get(j, 0) / bb;
            e += fit * fit;
            r += (z.get(i, j) - fit).powi(2);
        }
        assert!(close(s.explained[j], e, 1e-9) && close(s.residual[j], r, 1e-9), "{j}");
        let f = e / (r / 38.0);
        assert!(close(s.statistic[j], f, 1e-9));
        assert!(close(s.p_value[j], 1.0 - f_cdf(f, 1.0, 38.0), 1e-9));
    }
    // Variables 2 and 3 also carry the orthogonal factor, which sMC counts
    // as residual.
    for j in 0..4 {
        assert!(s.p_value[j] < if j < 2 { 1e-6 } else { 0.05 }, "{j}: {}", s.p_value[j]);
    }
    let noise_sig = (8..15).filter(|&j| s.p_value[j] < 0.01).count();
    assert!(noise_sig <= 1, "{:?}", s.p_value);
}

#[test]
fn importance_checks_its_input() {
    let (x, y) = data(4);
    let o = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), folds: None, ..Default::default() }).unwrap();
    assert!(o.smc(&x, 1).is_err());
    assert!(o.smc(&x.select_cols(&[0, 1, 2]), 0).is_err());
    // Missing values and Pareto scaling go through the kernel.
    let mut xm = x.clone();
    xm.set(3, 2, f64::NAN);
    let op = OplsOptions { n_ortho: Some(1), folds: None, scaling: Scaling::Pareto, ..Default::default() };
    let o = Opls::fit(&xm, &y, &op).unwrap();
    let s = o.selectivity_ratio(&xm, 0).unwrap();
    assert!(s.statistic.iter().all(|v| v.is_finite() && *v >= 0.0));
}
