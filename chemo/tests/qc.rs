//! QC-based correction and feature filters: LOWESS against R's
//! stats::lowess (tests/reference/gen_qc.R), drift and batch removal on
//! simulated injection sequences, and the filters on small hand-made tables.

#![allow(clippy::needless_range_loop)]

use chemo::qc::{
    batch_median_correct, blank_ratio, d_ratio, filter_blank, filter_missing, lowess, missing_fraction, qc_correct,
    rsd, Correction, QcOptions, Trend, TrendFit,
};
use chemo::stats::Rng;
use chemo::Mat;
use serde_json::Value;

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

#[test]
fn lowess_matches_r() {
    let path = format!("{}/tests/data/lowess.json", env!("CARGO_MANIFEST_DIR"));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (x, y) = (nums(&v["x"]), nums(&v["y"]));
    for case in v["cases"].as_array().unwrap() {
        let span = case["span"].as_f64().unwrap();
        let iter = case["iter"].as_u64().unwrap() as usize;
        let want = nums(&case["fit"]);
        let got = lowess(&x, &y, span, iter).unwrap();
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-12, "span {span} iter {iter} point {i}: {a} vs {b}");
        }
    }
    // Input order does not matter.
    let mut idx: Vec<usize> = (0..x.len()).rev().collect();
    idx.swap(0, 5);
    let xp: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
    let yp: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
    let a = lowess(&x, &y, 0.4, 3).unwrap();
    let b = lowess(&xp, &yp, 0.4, 3).unwrap();
    for (k, &i) in idx.iter().enumerate() {
        assert!((b[k] - a[i]).abs() < 1e-12);
    }
}

/// Three batches of 30 injections, a QC every fifth injection (and first),
/// two sample groups. Feature j has a smooth multiplicative drift within
/// each batch and a batch factor; returns (observed, true, order, qc,
/// batch).
#[allow(clippy::type_complexity)]
fn sequence(p: usize, seed: u64) -> (Mat, Mat, Vec<f64>, Vec<bool>, Vec<usize>) {
    let mut r = Rng::new(seed);
    let n = 90;
    let order: Vec<f64> = (0..n).map(|i| i as f64 + 1.0).collect();
    let batch: Vec<usize> = (0..n).map(|i| 10 + i / 30).collect();
    let qc: Vec<bool> = (0..n).map(|i| (i % 30) % 5 == 0 || i % 30 == 29).collect();
    let base: Vec<f64> = (0..p).map(|_| 1000.0 * (1.0 + 4.0 * r.uniform())).collect();
    let mut truth = Mat::zeros(n, p);
    let mut obs = Mat::zeros(n, p);
    for j in 0..p {
        let factors = [1.0, 0.6 + 0.2 * r.uniform(), 1.3 + 0.2 * r.uniform()];
        let slope = 0.5 * (r.uniform() - 0.5);
        for i in 0..n {
            let t = (i % 30) as f64 / 29.0;
            let drift = factors[i / 30] * (1.0 + slope * t + 0.1 * (3.0 * t).sin());
            let level = if qc[i] {
                base[j]
            } else {
                let g = if i % 2 == 0 { 1.0 } else { 1.5 };
                base[j] * g * (1.0 + 0.2 * r.normal()).max(0.2)
            };
            let v = level * (1.0 + 0.01 * r.normal());
            truth.set(i, j, v);
            obs.set(i, j, v * drift);
        }
    }
    (obs, truth, order, qc, batch)
}

#[test]
fn qc_correction_removes_drift_and_batches() {
    let (x, truth, order, qc, batch) = sequence(8, 5);
    let before = rsd(&x, &qc).unwrap();
    let c = qc_correct(&x, &order, &qc, Some(&batch), &QcOptions::default()).unwrap();
    let after = rsd(&c.corrected, &qc).unwrap();
    assert_eq!(c.batches, vec![10, 11, 12]);
    for j in 0..x.ncols() {
        assert!(before[j] > 10.0, "feature {j}: drift visible before ({})", before[j]);
        assert!(after[j] < 3.0, "feature {j}: QC RSD {} after", after[j]);
        assert!(c.fits.iter().all(|f| f[j] == TrendFit::Lowess));
        // Study samples come back proportional to their true values, on the
        // scale of the observed QC median.
        let samples: Vec<usize> = (0..x.nrows()).filter(|&i| !qc[i]).collect();
        let ratios: Vec<f64> = samples.iter().map(|&i| c.corrected.get(i, j) / truth.get(i, j)).collect();
        let k = chemo::preprocess::median(&ratios);
        for (&i, r) in samples.iter().zip(&ratios) {
            assert!((r / k - 1.0).abs() < 0.06, "feature {j} row {i}: ratio {}", r / k);
        }
    }
    // trend * corrected = x * reference
    for i in 0..x.nrows() {
        let lhs = c.corrected.get(i, 3) * c.trend.get(i, 3);
        assert!((lhs - x.get(i, 3) * c.reference[3]).abs() < 1e-8 * lhs.abs());
    }
    // QC RSD within a batch by the median trend only: drift stays.
    let m = qc_correct(&x, &order, &qc, Some(&batch), &QcOptions { trend: Trend::Median, ..QcOptions::default() }).unwrap();
    let mr = rsd(&m.corrected, &qc).unwrap();
    assert!(mr.iter().zip(&after).all(|(a, b)| a > b));
    assert!(mr.iter().zip(&before).all(|(a, b)| a < b));
}

#[test]
fn additive_correction_on_log_data() {
    let (x, _, order, qc, batch) = sequence(4, 9);
    let mut lx = x.clone();
    lx.as_mut_slice().iter_mut().for_each(|v| *v = v.ln());
    let opts = QcOptions { correction: Correction::Additive, ..QcOptions::default() };
    let c = qc_correct(&lx, &order, &qc, Some(&batch), &opts).unwrap();
    for i in 0..x.nrows() {
        let d = c.corrected.get(i, 0) - (lx.get(i, 0) - c.trend.get(i, 0) + c.reference[0]);
        assert!(d.abs() < 1e-12);
    }
    let sd = |m: &Mat| {
        let v: Vec<f64> = (0..m.nrows()).filter(|&i| qc[i]).map(|i| m.get(i, 0)).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        (v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
    };
    assert!(sd(&c.corrected) < 0.03 && sd(&lx) > 0.1);
}

#[test]
fn too_few_or_missing_qc_values() {
    let (mut x, _, order, qc, batch) = sequence(3, 2);
    let qc_rows: Vec<usize> = (0..90).filter(|&i| qc[i]).collect();
    // Feature 0: only three QC values in batch 11 -> median there.
    for &i in qc_rows.iter().filter(|&&i| (30..60).contains(&i)).skip(3) {
        x.set(i, 0, f64::NAN);
    }
    // Feature 1: no QC value in batch 12 -> left as it was there.
    for &i in qc_rows.iter().filter(|&&i| i >= 60) {
        x.set(i, 1, f64::NAN);
    }
    // Feature 2: no QC value at all -> untouched.
    for &i in &qc_rows {
        x.set(i, 2, f64::NAN);
    }
    let c = qc_correct(&x, &order, &qc, Some(&batch), &QcOptions::default()).unwrap();
    assert_eq!(c.fits[1][0], TrendFit::Median);
    assert_eq!(c.fits[0][0], TrendFit::Lowess);
    assert_eq!(c.fits[2][1], TrendFit::None);
    assert!(c.fits.iter().all(|f| f[2] == TrendFit::None));
    for i in 60..90 {
        assert!(x.get(i, 1).is_nan() && c.corrected.get(i, 1).is_nan() || x.get(i, 1) == c.corrected.get(i, 1));
        assert!(c.trend.get(i, 1).is_nan());
    }
    assert!(c.reference[2].is_nan());
    assert!((0..90).all(|i| x.get(i, 2).is_nan() == c.corrected.get(i, 2).is_nan()
        && (x.get(i, 2).is_nan() || x.get(i, 2) == c.corrected.get(i, 2))));
}

#[test]
fn qc_correct_checks_its_input() {
    let (x, _, order, qc, batch) = sequence(2, 1);
    let o = QcOptions::default();
    assert!(qc_correct(&x, &order[1..], &qc, None, &o).is_err());
    assert!(qc_correct(&x, &order, &qc[1..], None, &o).is_err());
    assert!(qc_correct(&x, &order, &qc, Some(&batch[1..]), &o).is_err());
    assert!(qc_correct(&x, &order, &[false; 90], None, &o).is_err());
    let bad = QcOptions { trend: Trend::Lowess { span: 0.0, iterations: 3 }, ..o };
    assert!(qc_correct(&x, &order, &qc, None, &bad).is_err());
}

#[test]
fn median_batch_correction() {
    let x = Mat::from_rows(&[[1.0, 10.0], [3.0, 30.0], [4.0, f64::NAN], [12.0, 60.0]]).unwrap();
    let b = [1, 1, 2, 2];
    let m = batch_median_correct(&x, &b, None, Correction::Multiplicative).unwrap();
    // medians: col 0: 2 and 8, target 5; col 1: 20 and 60, target 40.
    assert_eq!(m.row(0), vec![2.5, 20.0]);
    assert_eq!(m.row(3), vec![7.5, 40.0]);
    assert!(m.get(2, 1).is_nan());
    let a = batch_median_correct(&x, &b, Some(&[true, false, true, false]), Correction::Additive).unwrap();
    // reference medians col 0: 1 and 4, target 2.5.
    assert_eq!(a.get(0, 0), 2.5);
    assert_eq!(a.get(3, 0), 10.5);
}

#[test]
fn metrics_and_filters() {
    let nan = f64::NAN;
    // rows: 2 QC, 2 group-A samples, 2 group-B samples, 2 blanks
    let x = Mat::from_rows(&[
        [10.0, 5.0, nan, 1.0],
        [12.0, 5.0, nan, 1.0],
        [8.0, nan, 4.0, 2.0],
        [20.0, nan, 6.0, 2.0],
        [9.0, 7.0, nan, 2.0],
        [11.0, 0.0, nan, 2.0],
        [1.0, nan, nan, 1.0],
        [nan, nan, nan, 1.0],
    ])
    .unwrap();
    let qc = [true, true, false, false, false, false, false, false];
    let samples = [false, false, true, true, true, true, false, false];
    let blank = [false, false, false, false, false, false, true, true];
    let r = rsd(&x, &qc).unwrap();
    assert!((r[0] - 100.0 * 2f64.sqrt() / 11.0).abs() < 1e-12);
    assert_eq!(r[1], 0.0);
    assert!(r[2].is_nan());
    let d = d_ratio(&x, &qc, &samples).unwrap();
    let sd_s = {
        let v = [8.0, 20.0, 9.0, 11.0];
        let m = 12.0;
        (v.iter().map(|a: &f64| (a - m).powi(2)).sum::<f64>() / 3.0).sqrt()
    };
    assert!((d[0] - 100.0 * 2f64.sqrt() / sd_s).abs() < 1e-12);

    let groups = [0, 0, 1, 1, 2, 2, 3, 3];
    let (f, levels) = missing_fraction(&x, &groups, false).unwrap();
    assert_eq!(levels, vec![0, 1, 2, 3]);
    assert_eq!(f.row(1), vec![0.0, 1.0, 0.0, 1.0]);
    let (fz, _) = missing_fraction(&x, &groups, true).unwrap();
    assert_eq!(fz.get(1, 2), 0.5);
    let s_groups = [1, 1, 2, 2];
    let sx = x.select_rows(&[2, 3, 4, 5]);
    assert_eq!(filter_missing(&sx, &s_groups, 0.8, false).unwrap(), vec![0, 1, 2, 3]);
    assert_eq!(filter_missing(&sx, &s_groups, 0.8, true).unwrap(), vec![0, 2, 3]);
    assert!(filter_missing(&sx, &s_groups, 1.5, false).is_err());

    let b = blank_ratio(&x, &blank, &samples).unwrap();
    assert_eq!(b[0], 10.0 / 0.5);
    assert_eq!(b[2], f64::INFINITY);
    assert_eq!(b[3], 2.0);
    assert_eq!(filter_blank(&x, &blank, &samples, 3.0).unwrap(), vec![0, 1, 2]);
    assert!(blank_ratio(&x, &[false; 8], &samples).is_err());
}
