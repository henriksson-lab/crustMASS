//! GPU backend agrees with the CPU (run with `--features cuda`; skipped when
//! no CUDA device is available).
#![cfg(feature = "cuda")]

use chemo::gpu::GpuMat;
use chemo::stats::Rng;
use chemo::{CsrMat, LatentModel, Mat, O2pls, O2plsOptions, Opls, OplsOptions, Pca, PcaOptions, Pls, PlsOptions};

fn data(n: usize, p: usize, seed: u64) -> (Mat, Vec<f64>) {
    let mut r = Rng::new(seed);
    let t: Vec<f64> = (0..n).map(|_| r.normal()).collect();
    let t2: Vec<f64> = (0..n).map(|_| r.normal() * 2.0).collect();
    let (l, l2): (Vec<f64>, Vec<f64>) = (0..p).map(|_| (r.normal(), r.normal())).unzip();
    let mut x = Mat::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            let v: f64 = 3.0 + t[i] * l[j] + t2[i] * l2[j] + 0.3 * r.normal();
            x.set(i, j, if r.uniform() < 0.3 { 0.0 } else { v.max(0.0) });
        }
    }
    (x, t.iter().map(|v| v + 0.1 * r.normal()).collect())
}

fn diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn gpu_matches_cpu() {
    let (x, y) = data(60, 40, 1);
    let xs = CsrMat::from_dense(&x).unwrap();
    let gd = match GpuMat::from_dense(&x, 0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let gs = GpuMat::from_sparse(&xs, 0).unwrap();
    let ym = Mat::from_column(&y);
    let po = PcaOptions { n_components: Some(3), ..Default::default() };
    let pc = Pca::fit(&x, &po).unwrap();
    let plo = PlsOptions { n_components: Some(2), ..Default::default() };
    let lc = Pls::fit(&x, &ym, &plo).unwrap();
    let oo = OplsOptions { n_ortho: Some(1), ..Default::default() };
    let oc = Opls::fit(&x, &y, &oo).unwrap();
    for g in [&gd, &gs] {
        let p = Pca::fit(g, &po).unwrap();
        assert!(diff(p.scores.as_slice(), pc.scores.as_slice()) < 1e-8, "PCA scores");
        assert!(diff(&p.q2, &pc.q2) < 1e-8, "PCA Q2");
        assert!(diff(&p.dmodx(), &pc.dmodx()) < 1e-8, "PCA DModX");
        let l = Pls::fit(g, &ym, &plo).unwrap();
        assert!(diff(&l.q2, &lc.q2) < 1e-8, "PLS Q2");
        assert!(diff(l.predict(g).unwrap().as_slice(), lc.predict(&x).unwrap().as_slice()) < 1e-8, "PLS predict");
        let o = Opls::fit(g, &y, &oo).unwrap();
        assert!(diff(o.scores.as_slice(), oc.scores.as_slice()) < 1e-8, "OPLS scores");
        assert!((o.q2.unwrap() - oc.q2.unwrap()).abs() < 1e-10, "OPLS Q2");
    }
    let (yb, _) = data(60, 8, 2);
    let o2 = O2plsOptions { n_joint: 2, n_x_ortho: 1, n_y_ortho: 1, ..Default::default() };
    let a = O2pls::fit(&x, &yb, &o2).unwrap();
    let b = O2pls::fit(&gd, &yb, &o2).unwrap();
    assert!((a.r2x - b.r2x).abs() < 1e-9 && (a.q2y.unwrap() - b.q2y.unwrap()).abs() < 1e-9, "O2PLS");
}

/// Wide data: the device Lanczos works in the row space, also on the row
/// subsets of cross-validation, with deflation.
#[test]
fn gpu_pca_wide_matches_cpu() {
    let (x, _) = data(30, 90, 3);
    let gd = match GpuMat::from_dense(&x, 0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let gs = GpuMat::from_sparse(&CsrMat::from_dense(&x).unwrap(), 0).unwrap();
    let po = PcaOptions { n_components: Some(4), ..Default::default() };
    let pc = Pca::fit(&x, &po).unwrap();
    for g in [&gd, &gs] {
        let p = Pca::fit(g, &po).unwrap();
        assert!(diff(p.scores.as_slice(), pc.scores.as_slice()) < 1e-8, "PCA scores");
        assert!(diff(p.loadings.as_slice(), pc.loadings.as_slice()) < 1e-8, "PCA loadings");
        assert!(diff(&p.q2, &pc.q2) < 1e-8, "PCA Q2");
    }
}
