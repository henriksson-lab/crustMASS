//! Fitted models survive a serde round trip (JSON here) unchanged and give
//! the same predictions afterwards.

#![cfg(feature = "serde")]
#![allow(clippy::needless_range_loop)]

use chemo::multiblock::BlockWeight;
use chemo::stats::Rng;
use chemo::{Mat, MbPls, O2pls, O2plsOptions, Opls, OplsOptions, Pca, PcaOptions, Pls, PlsOptions, SizeFactors, Vst};
use serde::{de::DeserializeOwned, Serialize};

fn data(n: usize, p: usize, seed: u64) -> (Mat, Vec<f64>) {
    let mut r = Rng::new(seed);
    let t: Vec<f64> = (0..n).map(|_| r.normal()).collect();
    let l: Vec<f64> = (0..p).map(|_| r.normal()).collect();
    let mut x = Mat::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            x.set(i, j, 3.0 + t[i] * l[j] + 0.3 * r.normal());
        }
    }
    let y = t.iter().map(|v| v + 0.1 * r.normal()).collect();
    (x, y)
}

/// Round trip through JSON; the re-serialized text must be identical.
fn roundtrip<T: Serialize + DeserializeOwned>(m: &T) -> T {
    let s = serde_json::to_string(m).unwrap();
    let back: T = serde_json::from_str(&s).unwrap();
    assert_eq!(serde_json::to_string(&back).unwrap(), s);
    back
}

#[test]
fn matrix_keeps_missing_values() {
    let m = Mat::from_rows(&[[1.0, f64::NAN], [-0.0, 2.5e-300]]).unwrap();
    let s = serde_json::to_string(&m).unwrap();
    assert!(s.contains("null"));
    let back: Mat = serde_json::from_str(&s).unwrap();
    assert!(back.get(0, 1).is_nan());
    assert_eq!(back.get(1, 1), 2.5e-300);
    assert!(serde_json::from_str::<Mat>(r#"{"nrows":2,"ncols":2,"data":[1.0]}"#).is_err());
}

#[test]
fn models_roundtrip() {
    let (mut x, y) = data(40, 12, 1);
    x.set(3, 4, f64::NAN);
    let (xn, _) = data(5, 12, 2);
    let ym = Mat::from_column(&y);

    let pca = Pca::fit(&x, &PcaOptions { n_components: Some(2), ..Default::default() }).unwrap();
    let back = roundtrip(&pca);
    assert_eq!(pca.transform(&xn).unwrap(), back.transform(&xn).unwrap());

    let pls = Pls::fit(&x, &ym, &PlsOptions { n_components: Some(2), ..Default::default() }).unwrap();
    let back = roundtrip(&pls);
    assert_eq!(pls.predict(&xn).unwrap(), back.predict(&xn).unwrap());
    roundtrip(&PlsOptions::default());
    assert_eq!(back.options.n_components, Some(2));
    // Models saved before the fit options were stored still load.
    let mut v: serde_json::Value = serde_json::to_value(&pls).unwrap();
    v.as_object_mut().unwrap().remove("options").unwrap();
    let old: Pls = serde_json::from_value(v).unwrap();
    assert_eq!(old.predict(&xn).unwrap(), pls.predict(&xn).unwrap());
    assert!(old.options.n_components.is_none());

    let opls = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let back = roundtrip(&opls);
    assert_eq!(opls.predict(&xn).unwrap(), back.predict(&xn).unwrap());
    let jk = opls.coefficient_jackknife(Default::default()).unwrap();
    roundtrip(&jk);

    let labels: Vec<&str> = y.iter().map(|&v| if v > 0.0 { "high" } else { "low" }).collect();
    let da = Opls::fit_da(&x, &labels, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let back = roundtrip(&da);
    assert_eq!(da.predict_class(&xn).unwrap(), back.predict_class(&xn).unwrap());

    let (x2, _) = data(40, 6, 3);
    let o2 =
        O2pls::fit(&x, &x2, &O2plsOptions { n_joint: 1, n_x_ortho: 1, n_y_ortho: 0, ..Default::default() }).unwrap();
    let back = roundtrip(&o2);
    assert_eq!(o2.predict_y(&xn).unwrap(), back.predict_y(&xn).unwrap());

    let blocks = vec![x.clone(), x2.clone()];
    let mb = MbPls::fit(
        &blocks,
        &ym,
        BlockWeight::SqrtVariables,
        &PlsOptions { n_components: Some(2), ..Default::default() },
    )
    .unwrap();
    let back = roundtrip(&mb);
    assert_eq!(mb.predict(&blocks).unwrap(), back.predict(&blocks).unwrap());

    let mut r = Rng::new(9);
    let mu: Vec<f64> = (0..200).map(|g| 1.0 + 0.3 * g as f64).collect();
    let mut poisson = |lambda: f64| {
        // Knuth's method; the means here are small.
        let (l, mut k, mut p) = ((-lambda).exp(), 0.0, 1.0);
        loop {
            p *= r.uniform();
            if p <= l {
                return k;
            }
            k += 1.0;
        }
    };
    let data: Vec<f64> = (0..6000).map(|k| poisson(mu[k / 30] * (0.4 * Rng::new(k as u64).normal()).exp())).collect();
    let counts = Mat::from_col_major(30, 200, data).unwrap();
    let vst = Vst::fit(&counts, SizeFactors::PosCounts).unwrap();
    let back = roundtrip(&vst);
    assert_eq!(vst.transform(&counts).unwrap(), back.transform(&counts).unwrap());
}
