//! Internal consistency checks that do not need a reference implementation.

use chemo::{Folds, Mat, MissingScores, Opls, OplsOptions, Pca, PcaOptions, Pls, PlsOptions};

/// Deterministic pseudo-random data with two latent factors.
fn data(n: usize, p: usize) -> (Mat, Vec<f64>) {
    let mut s = 12345u64;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let l1: Vec<f64> = (0..n).map(|_| r()).collect();
    let l2: Vec<f64> = (0..n).map(|_| 3.0 * r()).collect();
    let (a, b): (Vec<f64>, Vec<f64>) = (0..p).map(|_| (r(), r())).unzip();
    let mut rows = vec![];
    for i in 0..n {
        rows.push((0..p).map(|j| 10.0 + l1[i] * a[j] + l2[i] * b[j] + 0.1 * r()).collect::<Vec<_>>());
    }
    let y = l1.iter().map(|v| 2.0 * v + 0.05 * r()).collect();
    (Mat::from_rows(&rows).unwrap(), y)
}

#[test]
fn opls_fit_equals_pls_with_same_number_of_components() {
    let (x, y) = data(30, 12);
    for k in 0..3 {
        let o = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(k), folds: None, ..Default::default() }).unwrap();
        let p = Pls::fit(
            &x,
            &Mat::from_column(&y),
            &PlsOptions { n_components: Some(k + 1), folds: None, ..Default::default() },
        )
        .unwrap();
        let (fo, fp) = (o.fitted(), p.fitted());
        for (i, v) in fo.col(0).iter().enumerate() {
            assert!((v - fp.get(i, 0)).abs() < 1e-8, "k={k} i={i}");
        }
        assert!((o.r2y - p.r2y_cum[k]).abs() < 1e-10);
        assert!((o.r2x_total() - p.r2x_cum[k]).abs() < 1e-10);
    }
}

/// OPLS is a rotation of PLS with the same number of components (Ergon
/// 2005; Kemsley & Tapp 2009): the regression vector is the same, the
/// predictive score is proportional to the fitted (scaled) y, the orthogonal
/// scores span the rest of the PLS score space, and the X residuals agree.
#[test]
fn opls_is_a_post_transformation_of_pls() {
    let (x, y) = data(30, 12);
    for k in 1..4 {
        let o = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(k), folds: None, ..Default::default() }).unwrap();
        let p = Pls::fit(
            &x,
            &Mat::from_column(&y),
            &PlsOptions { n_components: Some(k + 1), folds: None, ..Default::default() },
        )
        .unwrap();
        let (bo, bp) = (o.coefficients(), &p.coefficients);
        let scale = bp.col(0).iter().map(|v| v.abs()).fold(0.0, f64::max);
        for j in 0..12 {
            assert!((bo.get(j, 0) - bp.get(j, 0)).abs() < 1e-8 * scale, "k={k} b_{j}");
        }
        // Fitted scaled y from PLS: T C'.
        let yhat: Vec<f64> =
            (0..30).map(|i| (0..=k).map(|a| p.scores.get(i, a) * p.y_weights.get(0, a)).sum()).collect();
        let tp = o.scores.col(0);
        assert!((cosine(tp, &yhat).abs() - 1.0).abs() < 1e-10, "k={k}");
        // Each orthogonal score is orthogonal to t_p and lies in span(T_PLS).
        let tq = orthonormal(&p.scores);
        for a in 0..k {
            let to = o.ortho_scores.col(a);
            assert!(cosine(to, tp).abs() < 1e-10);
            let proj: f64 = tq.iter().map(|q| dot(q, to).powi(2)).sum();
            assert!((proj / dot(to, to) - 1.0).abs() < 1e-10, "k={k} a={a}");
        }
        for (a, b) in o.residuals.col_ss.iter().zip(&p.residuals.col_ss) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b));
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// Orthonormal basis of the column space (modified Gram-Schmidt).
fn orthonormal(t: &Mat) -> Vec<Vec<f64>> {
    let mut q: Vec<Vec<f64>> = vec![];
    for a in 0..t.ncols() {
        let mut v = t.col(a).to_vec();
        for b in &q {
            let c = dot(&v, b);
            v.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
        }
        let n = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= n);
        q.push(v);
    }
    q
}

#[test]
fn predictions_on_new_rows() {
    let (x, y) = data(40, 10);
    let train: Vec<usize> = (0..30).collect();
    let test: Vec<usize> = (30..40).collect();
    let xt = x.select_rows(&train);
    let yt: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    let o = Opls::fit(&xt, &yt, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let pred = o.predict(&x.select_rows(&test)).unwrap();
    let rmsep = (test.iter().zip(pred.col(0)).map(|(&i, p)| (y[i] - p).powi(2)).sum::<f64>() / 10.0).sqrt();
    assert!(rmsep < 0.1, "RMSEP {rmsep}");
    assert!(o.q2.unwrap() > 0.9);
    assert_eq!(o.q2_by_ortho.len(), 2);
}

#[test]
fn missing_modes_agree_without_missing_values() {
    let (x, _) = data(20, 8);
    let fit = |m| Pca::fit(&x, &PcaOptions { n_components: Some(2), missing: m, ..Default::default() }).unwrap();
    let (a, b) = (fit(MissingScores::Rescale), fit(MissingScores::Zero));
    assert_eq!(a.scores, b.scores);
}

#[test]
fn pca_projection_with_missing_values() {
    let (x, _) = data(25, 8);
    let m = Pca::fit(&x, &PcaOptions { n_components: Some(2), ..Default::default() }).unwrap();
    let mut xm = x.clone();
    xm.set(3, 2, f64::NAN);
    let t = m.transform(&xm).unwrap();
    // One missing value out of eight barely moves the dominant score.
    assert!((t.get(3, 0) - m.scores.get(3, 0)).abs() < 0.2 * m.variance[0].sqrt());
}

#[test]
fn folds() {
    assert_eq!(Folds::Interleaved(3).assign(7).unwrap(), vec![0, 1, 2, 0, 1, 2, 0]);
    assert_eq!(Folds::Contiguous(3).assign(7).unwrap(), vec![0, 0, 0, 1, 1, 2, 2]);
    assert!(Folds::Interleaved(8).assign(7).is_err());
    let s = Folds::Interleaved(7).splits(42).unwrap();
    assert_eq!(s.len(), 7);
    assert!(s.iter().all(|(tr, te)| tr.len() == 36 && te.len() == 6));
}

#[test]
fn discriminant_classes() {
    let (x, y) = data(30, 10);
    let labels: Vec<&str> = y.iter().map(|&v| if v > 0.0 { "case" } else { "ctrl" }).collect();
    let m = Opls::fit_da(&x, &labels, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let pred = m.predict_class(&x).unwrap();
    let ok = pred.iter().zip(&labels).filter(|(a, b)| a == b).count();
    assert!(ok >= 27, "{ok}/30 correct");
    let three: Vec<&str> = y
        .iter()
        .map(|&v| {
            if v > 0.3 {
                "a"
            } else if v < -0.3 {
                "c"
            } else {
                "b"
            }
        })
        .collect();
    assert!(Opls::fit_da(&x, &three, &OplsOptions::default()).is_err());
    let pls = Pls::fit_da(&x, &three, &PlsOptions { n_components: Some(2), ..Default::default() }).unwrap();
    assert_eq!(pls.y_weights.nrows(), 3);
}

#[test]
fn sparse_transpose() {
    let x = chemo::CsrMat::from_triplets(3, 4, &[(0, 1, 2.0), (0, 3, -1.0), (2, 0, 5.0), (2, 1, 0.5)]).unwrap();
    let t = x.transpose();
    assert_eq!(t.to_dense(), x.to_dense().transpose());
    assert_eq!(t.transpose().to_dense(), x.to_dense());
}
