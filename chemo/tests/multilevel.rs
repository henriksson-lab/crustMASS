//! Multilevel models and OPLS-EP: definitions and exact identities.

#![allow(clippy::needless_range_loop)]

use chemo::multilevel::{self, paired_differences, paired_differences_by, Subjects};
use chemo::pls::dummy_y;
use chemo::stats::Rng;
use chemo::validation::permutation_test_ep;
use chemo::{Folds, Mat, Opls, OplsOptions, PlsOptions, Scaling};

/// `s` subjects measured before and after; the effect raises the first
/// three of 8 variables by `effect`; subjects differ by `between` sd.
fn paired(s: usize, effect: f64, between: f64, seed: u64) -> (Mat, Vec<String>, Vec<&'static str>) {
    let mut r = Rng::new(seed);
    let (mut rows, mut subject, mut cond) = (vec![], vec![], vec![]);
    for k in 0..s {
        let base: Vec<f64> = (0..8).map(|_| between * r.normal()).collect();
        for (t, name) in ["before", "after"].iter().enumerate() {
            rows.push(
                (0..8)
                    .map(|j| base[j] + if j < 3 { t as f64 * effect } else { 0.0 } + 0.3 * r.normal())
                    .collect::<Vec<_>>(),
            );
            subject.push(format!("s{k}"));
            cond.push(*name);
        }
    }
    (Mat::from_rows(&rows).unwrap(), subject, cond)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// `a` and `b` are proportional (up to sign).
fn proportional(a: &[f64], b: &[f64]) -> bool {
    let (na, nb) = (a.iter().map(|v| v * v).sum::<f64>().sqrt(), b.iter().map(|v| v * v).sum::<f64>().sqrt());
    let c: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (na * nb);
    (c.abs() - 1.0).abs() < 1e-10
}

#[test]
fn subjects_within_matrix_and_folds() {
    let (mut x, subject, _) = paired(5, 1.0, 3.0, 1);
    x.set(3, 2, f64::NAN);
    let s = Subjects::new(&subject).unwrap();
    assert_eq!(s.n_subjects(), 5);
    let w = s.within(&x).unwrap();
    for k in 0..5 {
        for j in 0..8 {
            let v: Vec<f64> =
                (0..10).filter(|&i| s.index[i] == k).map(|i| w.get(i, j)).filter(|v| !v.is_nan()).collect();
            assert!(v.iter().sum::<f64>().abs() < 1e-12, "subject {k} variable {j}");
        }
    }
    assert!(w.get(3, 2).is_nan());
    // Subject 1 has one observed value in variable 2: it becomes 0.
    assert_eq!(w.get(2, 2), 0.0);
    match s.folds(7).unwrap() {
        Folds::Custom(f) => {
            for i in 0..10 {
                assert_eq!(f[i], s.index[i] % 5);
            }
        }
        f => panic!("{f:?}"),
    }
    assert!(Subjects::new(&["a", "a", "b"]).is_err());
    assert!(s.within(&x.select_rows(&[0, 1])).is_err());
}

#[test]
fn multilevel_pls_da_weight_is_the_mean_difference() {
    // With two conditions per subject the within matrix has rows -d/2 and
    // +d/2, so with centring only the first PLS weight is the mean paired
    // difference (normalised).
    let (x, subject, cond) = paired(9, 0.7, 4.0, 2);
    let s = Subjects::new(&subject).unwrap();
    let opts = PlsOptions { n_components: Some(1), scaling: Scaling::Center, ..Default::default() };
    let m = multilevel::fit_pls_da(&x, &cond, &s, &opts).unwrap();
    let (d, _) = paired_differences_by(&x, &subject, &cond, "before", "after").unwrap();
    let mean_d: Vec<f64> = (0..8).map(|j| d.col(j).iter().sum::<f64>() / 9.0).collect();
    assert!(proportional(m.weights.col(0), &mean_d));
}

#[test]
fn opls_ep_weights_are_paired_t_statistics() {
    let (x, subject, cond) = paired(10, 0.5, 4.0, 3);
    let (d, names) = paired_differences_by(&x, &subject, &cond, "before", "after").unwrap();
    assert_eq!(names.len(), 10);
    let m = Opls::fit_ep(&d, &OplsOptions { n_ortho: Some(0), ..Default::default() }).unwrap();
    let t: Vec<f64> = (0..8)
        .map(|j| {
            let c = d.col(j);
            let mean = c.iter().sum::<f64>() / 10.0;
            let sd = (c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 9.0).sqrt();
            mean / (sd / 10f64.sqrt())
        })
        .collect();
    assert!(proportional(m.weights.col(0), &t), "EP weights {:?} vs t {:?}", m.weights.col(0), t);
    // The scaler did not centre.
    assert!(m.x_scaler.mean.iter().all(|&v| v == 0.0));
    assert_eq!(m.x_scaler.scaling, Scaling::UnitVarianceUncentred);
}

#[test]
fn paired_differences_match() {
    let (x, subject, cond) = paired(4, 1.0, 1.0, 4);
    let before = x.select_rows(&[0, 2, 4, 6]);
    let after = x.select_rows(&[1, 3, 5, 7]);
    let (d, _) = paired_differences_by(&x, &subject, &cond, "before", "after").unwrap();
    assert_eq!(d, paired_differences(&before, &after).unwrap());
    // Shuffled rows give the same differences.
    let order = [5, 2, 7, 0, 3, 6, 1, 4];
    let xs = x.select_rows(&order);
    let ss: Vec<String> = order.iter().map(|&i| subject[i].clone()).collect();
    let cs: Vec<&str> = order.iter().map(|&i| cond[i]).collect();
    let (d2, names) = paired_differences_by(&xs, &ss, &cs, "before", "after").unwrap();
    for (k, name) in names.iter().enumerate() {
        let orig = subject.iter().step_by(2).position(|s| s == name).unwrap();
        assert!(max_abs_diff(&d2.row(k), &d.row(orig)) < 1e-15);
    }
    let bad: Vec<&str> = vec!["before"; 8];
    assert!(paired_differences_by(&x, &subject, &bad, "before", "after").is_err());
}

#[test]
fn multilevel_finds_a_within_subject_effect_that_plain_models_miss() {
    let (x, subject, cond) = paired(14, 0.6, 6.0, 5);
    let s = Subjects::new(&subject).unwrap();
    let opts = OplsOptions { n_ortho: Some(0), ..Default::default() };
    let ml = multilevel::fit_opls_da(&x, &cond, &s, &opts).unwrap();
    let plain = Opls::fit_da(&x, &cond, &opts).unwrap();
    assert!(ml.q2.unwrap() > 0.5, "multilevel Q2 {}", ml.q2.unwrap());
    assert!(plain.q2.unwrap() < 0.2, "plain Q2 {}", plain.q2.unwrap());
    let p = multilevel::permutation_test_opls_da(&x, &cond, &s, &opts, 60, 1).unwrap();
    assert!(p.p_q2 < 0.05);
    let pls = multilevel::permutation_test_pls_da(
        &x,
        &cond,
        &s,
        &PlsOptions { n_components: Some(1), ..Default::default() },
        60,
        1,
    )
    .unwrap();
    assert!(pls.p_q2 < 0.05);
    // Without an effect the permutation test does not reject.
    let (x0, subject0, cond0) = paired(14, 0.0, 6.0, 6);
    let s0 = Subjects::new(&subject0).unwrap();
    let p0 = multilevel::permutation_test_opls_da(&x0, &cond0, &s0, &opts, 60, 1).unwrap();
    assert!(p0.p_q2 > 0.01, "null p = {}", p0.p_q2);
    // The same test from the fitted model: within-subject data, labels
    // exchanged within subjects.
    let (y, _) = dummy_y(&cond).unwrap();
    let pm = ml.permutation_test(&s.within(&x).unwrap(), &y, Some(&s.index), 60, 1).unwrap();
    assert_eq!(pm.perm_q2, p.perm_q2);
    assert_eq!(pm.q2, p.q2);
}

#[test]
fn opls_ep_permutation_test() {
    let (x, subject, cond) = paired(14, 0.6, 6.0, 7);
    let (d, _) = paired_differences_by(&x, &subject, &cond, "before", "after").unwrap();
    let opts = OplsOptions { n_ortho: Some(0), ..Default::default() };
    let m = Opls::fit_ep(&d, &opts).unwrap();
    assert!(m.q2.unwrap() > 0.5);
    let p = permutation_test_ep(&d, &opts, 60, 2).unwrap();
    assert!(p.p_q2 < 0.05 && p.p_r2y < 0.05);
    assert_eq!(m.permutation_test_ep(&d, 60, 2).unwrap().perm_q2, p.perm_q2);
    assert!(p.similarity.iter().all(|&v| (0.0..=1.0).contains(&v)));
    let (x0, s0, c0) = paired(14, 0.0, 6.0, 8);
    let (d0, _) = paired_differences_by(&x0, &s0, &c0, "before", "after").unwrap();
    let p0 = permutation_test_ep(&d0, &opts, 60, 2).unwrap();
    assert!(p0.p_q2 > 0.01, "null p = {}", p0.p_q2);
}
