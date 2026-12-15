//! Degenerate inputs: clear errors instead of panics or NaN results, and
//! sensible models for constant or empty variables, missing values and tiny
//! designs.

#![allow(clippy::needless_range_loop)]

use chemo::multiblock::BlockWeight;
use chemo::stats::Rng;
use chemo::{
    ChemoError, CsrMat, Folds, LatentModel, Mat, MbPca, MbPls, O2pls, O2plsOptions, Opls, OplsOptions, Pca, PcaOptions,
    Pls, PlsOptions, SizeFactors, Vst,
};

fn data(n: usize, p: usize, seed: u64) -> (Mat, Vec<f64>) {
    let mut r = Rng::new(seed);
    let t: Vec<f64> = (0..n).map(|_| r.normal()).collect();
    let mut x = Mat::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            x.set(i, j, 3.0 + t[i] * (j as f64 - 2.0) + 0.3 * r.normal());
        }
    }
    (x, t)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn pca(a: usize) -> PcaOptions {
    PcaOptions { n_components: Some(a), ..Default::default() }
}
fn pls(a: usize) -> PlsOptions {
    PlsOptions { n_components: Some(a), ..Default::default() }
}
fn opls(k: usize) -> OplsOptions {
    OplsOptions { n_ortho: Some(k), ..Default::default() }
}

fn is_shape<T>(r: chemo::Result<T>) -> bool {
    matches!(r, Err(ChemoError::Shape(_)))
}
fn is_param<T>(r: chemo::Result<T>) -> bool {
    matches!(r, Err(ChemoError::Param(_)))
}
fn is_domain<T>(r: chemo::Result<T>) -> bool {
    matches!(r, Err(ChemoError::Domain(_)))
}

#[test]
fn sizes_and_component_counts_are_checked() {
    let (x, y) = data(30, 8, 1);
    let ym = Mat::from_column(&y);
    let (xs, ys) = data(5, 8, 2);
    // Fewer observations than segments.
    assert!(is_param(Pca::fit(&xs, &pca(1))));
    assert!(is_param(Pls::fit(&xs, &Mat::from_column(&ys), &pls(1))));
    assert!(is_param(Opls::fit(&xs, &ys, &opls(1))));
    let no_cv = PcaOptions { folds: None, ..pca(1) };
    assert!(is_shape(Pca::fit(&data(1, 8, 3).0, &no_cv)));
    assert!(is_shape(Pca::fit(&Mat::zeros(0, 8), &no_cv)));
    assert!(is_shape(Pca::fit(&Mat::zeros(30, 0), &pca(1))));
    assert!(is_shape(Pls::fit(&Mat::zeros(30, 0), &ym, &pls(1))));
    // More components than the rank allows.
    let x1 = x.select_cols(&[0]);
    assert!(is_param(Pca::fit(&x1, &pca(2))));
    assert!(is_param(Pls::fit(&x1, &ym, &pls(2))));
    assert!(is_param(Opls::fit(&x1, &y, &opls(1))));
    assert!(is_param(Pca::fit(&x, &pca(50))));
    assert!(is_param(Opls::fit(&x, &y, &opls(40))));
    let o2 = O2plsOptions { n_joint: 6, n_x_ortho: 1, n_y_ortho: 0, ..Default::default() };
    assert!(is_param(O2pls::fit(&x, &data(30, 5, 7).0, &o2)));
    // Mismatched shapes.
    assert!(is_shape(Pls::fit(&x, &Mat::from_column(&y[..10]), &pls(1))));
    assert!(is_shape(Opls::fit(&x, &y[..10], &opls(1))));
    assert!(is_shape(O2pls::fit(&x, &xs, &O2plsOptions::default())));
    let m = Pls::fit(&x, &ym, &pls(1)).unwrap();
    assert!(is_shape(m.predict(&xs.select_cols(&[0, 1]))));
    assert!(is_shape(MbPls::fit(&[x.clone(), xs.clone()], &ym, BlockWeight::SqrtVariables, &pls(1))));
    assert!(is_param(MbPls::fit(&[], &ym, BlockWeight::SqrtVariables, &pls(1))));
}

#[test]
fn bad_values_are_rejected() {
    let (x, y) = data(30, 8, 1);
    let mut xi = x.clone();
    xi.set(1, 1, f64::INFINITY);
    assert!(is_domain(Pca::fit(&xi, &pca(1))));
    assert!(is_domain(Opls::fit(&xi, &y, &opls(1))));
    assert!(CsrMat::from_dense(&xi).is_err());
    let mut yn = y.clone();
    yn[2] = f64::NAN;
    assert!(is_param(Pls::fit(&x, &Mat::from_column(&yn), &pls(1))));
    assert!(is_param(Opls::fit(&x, &yn, &opls(1))));
    yn[2] = f64::NEG_INFINITY;
    assert!(is_param(Opls::fit(&x, &yn, &opls(1))));
    let yc = vec![1.0; 30];
    assert!(is_param(Pls::fit(&x, &Mat::from_column(&yc), &pls(1))));
    assert!(is_param(Opls::fit(&x, &yc, &opls(1))));
    let one = vec!["a"; 30];
    assert!(is_param(Pls::fit_da(&x, &one, &pls(1))));
    assert!(is_param(Opls::fit_da(&x, &one, &opls(1))));
    // Counts.
    let neg = Mat::from_rows(&[[1.0, -2.0], [3.0, 4.0]]).unwrap();
    assert!(is_domain(Vst::fit(&neg, SizeFactors::PosCounts)));
    assert!(is_domain(Vst::fit(&Mat::zeros(10, 20), SizeFactors::PosCounts)));
    assert!(is_domain(Vst::fit(&Mat::zeros(10, 20), SizeFactors::MedianRatio)));
}

#[test]
fn constant_column_gets_zero_weight() {
    let (mut x, y) = data(30, 8, 1);
    for i in 0..30 {
        x.set(i, 2, 7.0);
    }
    let p = Pls::fit(&x, &Mat::from_column(&y), &pls(2)).unwrap();
    assert_eq!(p.coefficients.get(2, 0), 0.0);
    assert_eq!(p.vip[2], 0.0);
    assert!(finite(p.coefficients.as_slice()) && finite(&p.vip));
    let o = Opls::fit(&x, &y, &opls(1)).unwrap();
    assert_eq!(o.vip_pred[2], 0.0);
    let (cov, corr) = o.s_plot();
    assert_eq!(cov.get(2, 0), 0.0);
    assert!(finite(corr.as_slice()), "S-plot correlation of a constant column");
    assert!(finite(&o.dmodx()));
    let (b0, b) = o.coefficients_original();
    assert!(finite(&b0) && finite(b.as_slice()));
    // Sparse, with the constant at zero and at a nonzero value, agrees.
    for c in [0.0, 7.0] {
        for i in 0..30 {
            x.set(i, 2, c);
        }
        let d = Opls::fit(&x, &y, &opls(1)).unwrap();
        let s = Opls::fit(&CsrMat::from_dense(&x).unwrap(), &y, &opls(1)).unwrap();
        assert!(max_abs_diff(d.scores.as_slice(), s.scores.as_slice()) < 1e-9);
        assert!(max_abs_diff(&d.dmodx(), &s.dmodx()) < 1e-9);
        let (pd, ps) = (Pca::fit(&x, &pca(2)).unwrap(), Pca::fit(&CsrMat::from_dense(&x).unwrap(), &pca(2)).unwrap());
        assert!(max_abs_diff(pd.loadings.as_slice(), ps.loadings.as_slice()) < 1e-9);
        assert!(ps.loadings.get(2, 0).abs() < 1e-12);
    }
}

#[test]
fn all_missing_column_is_ignored() {
    let (x, y) = data(30, 8, 1);
    let mut xn = x.clone();
    for i in 0..30 {
        xn.set(i, 3, f64::NAN);
    }
    let keep = [0, 1, 2, 4, 5, 6, 7];
    let xr = x.select_cols(&keep);
    let a = Pca::fit(&xn, &pca(2)).unwrap();
    let b = Pca::fit(&xr, &pca(2)).unwrap();
    assert!(max_abs_diff(a.scores.as_slice(), b.scores.as_slice()) < 1e-8);
    assert_eq!(a.loadings.get(3, 0), 0.0);
    let a = Opls::fit(&xn, &y, &opls(1)).unwrap();
    let b = Opls::fit(&xr, &y, &opls(1)).unwrap();
    assert!(max_abs_diff(a.scores.as_slice(), b.scores.as_slice()) < 1e-8);
    assert!((a.q2.unwrap() - b.q2.unwrap()).abs() < 1e-10);
    assert!(finite(&a.vip_pred));
    let pa = a.predict(&xn).unwrap();
    let pb = b.predict(&xr).unwrap();
    assert!(max_abs_diff(pa.as_slice(), pb.as_slice()) < 1e-8);
}

#[test]
fn rows_with_missing_values() {
    let (x, y) = data(30, 8, 1);
    let m = Pls::fit(&x, &Mat::from_column(&y), &pls(2)).unwrap();
    // A partly missing row is still predicted; a fully missing one gives NaN
    // rather than a made-up number or a panic.
    let mut xr = x.select_rows(&[0, 1]);
    xr.set(0, 5, f64::NAN);
    for j in 0..8 {
        xr.set(1, j, f64::NAN);
    }
    let p = m.predict(&xr).unwrap();
    assert!(p.get(0, 0).is_finite());
    assert!((p.get(0, 0) - m.predict(&x.select_rows(&[0])).unwrap().get(0, 0)).abs() < 0.5);
    // Fitting with a fully missing training row works and leaves it out.
    let mut xt = x.clone();
    for j in 0..8 {
        xt.set(4, j, f64::NAN);
    }
    let pc = Pca::fit(&xt, &pca(2)).unwrap();
    let rest: Vec<usize> = (0..30).filter(|&i| i != 4).collect();
    assert!(finite(&rest.iter().map(|&i| pc.scores.get(i, 0)).collect::<Vec<_>>()));
}

#[test]
fn tiny_designs() {
    let (x, y) = data(30, 8, 1);
    let ym = Mat::from_column(&y);
    // Leave-one-out and segments with gaps in their numbering.
    let loo = Pls::fit(&x, &ym, &PlsOptions { folds: Some(Folds::Interleaved(30)), ..pls(1) }).unwrap();
    assert!(loo.q2[0] > 0.5);
    let jk = loo.coefficient_jackknife(Default::default()).unwrap();
    assert_eq!(jk.segments, 30);
    assert!(finite(jk.se.as_slice()));
    let gaps = Folds::Custom((0..30).map(|i| (i % 3) * 2).collect());
    let g = Pls::fit(&x, &ym, &PlsOptions { folds: Some(gaps), ..pls(1) }).unwrap();
    let three = Pls::fit(&x, &ym, &PlsOptions { folds: Some(Folds::Interleaved(3)), ..pls(1) }).unwrap();
    assert!((g.q2[0] - three.q2[0]).abs() < 1e-12);
    assert!(is_param(Pls::fit(&x, &ym, &PlsOptions { folds: Some(Folds::Custom(vec![0; 30])), ..pls(1) })));
    assert!(is_param(Pls::fit(&x, &ym, &PlsOptions { folds: Some(Folds::Interleaved(1)), ..pls(1) })));
    // A class with a single member.
    let mut lab = vec!["a"; 30];
    lab[0] = "b";
    let m = Opls::fit_da(&x, &lab, &opls(1)).unwrap();
    assert!(m.q2.unwrap().is_finite());
}

#[test]
fn multiblock_with_missing_values() {
    let (x, y) = data(30, 8, 1);
    let (x2, _) = data(30, 5, 7);
    let mut x2n = x2.clone();
    x2n.set(3, 1, f64::NAN);
    x2n.set(9, 4, f64::NAN);
    let ym = Mat::from_column(&y);
    let full = MbPls::fit(&[x.clone(), x2.clone()], &ym, BlockWeight::SqrtVariables, &pls(2)).unwrap();
    let miss = MbPls::fit(&[x.clone(), x2n.clone()], &ym, BlockWeight::SqrtVariables, &pls(2)).unwrap();
    assert!(finite(miss.model.coefficients.as_slice()));
    // Two missing cells out of 390 barely move the model.
    let d = max_abs_diff(full.model.coefficients.as_slice(), miss.model.coefficients.as_slice());
    assert!(d < 0.05, "coefficients moved by {d}");
    let pm = miss.predict(&[x.clone(), x2n.clone()]).unwrap();
    assert!(finite(pm.as_slice()));
    let mp = MbPca::fit(&[x.clone(), x2n], BlockWeight::SqrtVariables, &pca(2)).unwrap();
    assert!(finite(mp.model.scores.as_slice()));
}
