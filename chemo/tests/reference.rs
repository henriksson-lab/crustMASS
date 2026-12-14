//! Comparison with R: base distributions, DESeq2 (VST), OmicsPLS (O2PLS) and
//! multiblock (MB-PLS), pls (jack-knife). Fixtures come from `tests/reference/gen_reference.R`.

#![allow(clippy::needless_range_loop)]

use chemo::jackknife::Centre;
use chemo::multiblock::{BlockWeight, MbPls};
use chemo::stats::*;
use chemo::vst::{nb_cr_loglik, parametric_fit, vst_value, SizeFactors, Vst};
use chemo::{CsrMat, Folds, Mat, O2pls, O2plsOptions, Pls, PlsOptions, Scaling};
use serde_json::Value;

fn load(name: &str) -> Value {
    let path = format!("{}/tests/data/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

fn mat(v: &Value) -> Mat {
    let rows: Vec<Vec<f64>> = match v {
        Value::Array(rows) => rows
            .iter()
            .map(|r| match r {
                Value::Array(c) => c.iter().map(num).collect(),
                x => vec![num(x)],
            })
            .collect(),
        x => vec![vec![num(x)]],
    };
    Mat::from_rows(&rows).unwrap()
}

fn vec(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().map(num).collect(),
        x => vec![num(x)],
    }
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

/// Column-wise comparison up to sign, relative to each column's norm.
fn close_cols(what: &str, ours: &Mat, theirs: &Mat, tol: f64) {
    assert_eq!((ours.nrows(), ours.ncols()), (theirs.nrows(), theirs.ncols()), "{what}: shape");
    for j in 0..ours.ncols() {
        let (a, b) = (ours.col(j), theirs.col(j));
        let nb = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        let same: f64 = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        let flip: f64 = a.iter().zip(b).map(|(x, y)| (x + y).abs()).fold(0.0, f64::max);
        let err = same.min(flip) / nb;
        assert!(err <= tol, "{what} column {j}: relative error {err:e}");
    }
}

#[test]
fn distributions_match_r() {
    let d = load("dist");
    for r in d["f"].as_array().unwrap() {
        let r = vec(r);
        let (p, a, b) = (r[0], r[1], r[2]);
        // R's qf is itself accurate to ~1e-9 in the far tails.
        assert!(rel(f_quantile(p, a, b), r[3]) < 1e-7, "qf({p}, {a}, {b}) = {} vs {}", f_quantile(p, a, b), r[3]);
        assert!((f_cdf(r[3] * 1.1, a, b) - r[4]).abs() < 1e-12, "pf");
    }
    for r in d["t"].as_array().unwrap() {
        let r = vec(r);
        assert!(rel(t_quantile(r[0], r[1]), r[2]) < 1e-9, "qt({}, {})", r[0], r[1]);
        assert!((t_cdf(1.3, r[1]) - r[3]).abs() < 1e-12, "pt");
    }
    for r in d["chi2"].as_array().unwrap() {
        let r = vec(r);
        assert!(rel(chi2_quantile(r[0], r[1]), r[2]) < 1e-9, "qchisq({}, {})", r[0], r[1]);
        assert!((chi2_cdf(r[1] * 1.2, r[1]) - r[3]).abs() < 1e-12, "pchisq");
    }
    for r in d["norm"].as_array().unwrap() {
        let r = vec(r);
        assert!((normal_quantile(r[0]) - r[1]).abs() < 1e-9, "qnorm({})", r[0]);
        assert!((normal_cdf(r[1] / 2.0) - r[2]).abs() < 1e-13, "pnorm");
    }
}

/// `trend_tol`: relative tolerance of our own trend coefficients against
/// DESeq2's; `vst_tol`: of the resulting transform (log2 units).
fn check_vst(name: &str, method: SizeFactors, trend_tol: f64, vst_tol: f64) {
    let d = load(name);
    let counts = mat(&d["counts"]);
    let v = Vst::fit(&counts, method).unwrap();
    // Size factors and base means: exact.
    for (a, b) in v.size_factors.iter().zip(vec(&d["sizeFactors"])) {
        assert!(rel(*a, b) < 1e-12, "{name}: size factor {a} vs {b}");
    }
    for (a, b) in v.base_mean.iter().zip(vec(&d["baseMean"])) {
        assert!(rel(*a, b) < 1e-10, "{name}: base mean");
    }
    // Gene-wise dispersions maximise the same Cox-Reid adjusted likelihood.
    // DESeq2 stops its line search at a log-likelihood tolerance, so its
    // estimates are within a few percent of the maximum; ours must reach at
    // least the same likelihood for every gene.
    let theirs = vec(&d["dispGeneEst"]);
    let sf = vec(&d["sizeFactors"]);
    let mut close = 0;
    for (j, (a, b)) in v.gene_dispersion.iter().zip(&theirs).enumerate() {
        let k: Vec<f64> = (0..counts.nrows()).map(|i| counts.get(i, j)).collect();
        let mu: Vec<f64> = sf.iter().map(|s| s * v.base_mean[j]).collect();
        let (la, lb) = (nb_cr_loglik(&k, &mu, *a), nb_cr_loglik(&k, &mu, b.max(1e-8)));
        assert!(la >= lb - 1e-9 * lb.abs().max(1.0), "{name}: gene {j} likelihood {la} < DESeq2's {lb}");
        if rel(*a, *b) < 0.05 || *b < 1e-6 {
            close += 1;
        }
    }
    eprintln!("{name}: {close} of {} gene dispersions within 5% of DESeq2", theirs.len());
    // The trend fit, given DESeq2's gene estimates.
    let (a0, a1) = (num(&d["asymptDisp"]), num(&d["extraPois"]));
    let bm = vec(&d["baseMean"]);
    let use_fit: Vec<usize> = (0..theirs.len()).filter(|&g| theirs[g] > 1e-6).collect();
    let (f0, f1) = parametric_fit(
        &use_fit.iter().map(|&g| bm[g]).collect::<Vec<_>>(),
        &use_fit.iter().map(|&g| theirs[g]).collect::<Vec<_>>(),
    )
    .unwrap();
    // R's glm stops at a deviance tolerance of 1e-8.
    assert!(rel(f0, a0) < 1e-4 && rel(f1, a1) < 1e-4, "{name}: trend ({f0}, {f1}) vs DESeq2 ({a0}, {a1})");
    // With our own gene estimates the trend is close.
    // With our own gene estimates the trend is close. For low counts, DESeq2
    // returns the minimum dispersion for genes where its line search starts
    // on the flat boundary although the likelihood has an interior maximum;
    // those genes then drop out of its trend fit, so the trends differ more.
    assert!(
        rel(v.asymptotic, a0) < trend_tol && rel(v.extra_poisson, a1) < trend_tol,
        "{name}: trend ({}, {}) vs ({a0}, {a1})",
        v.asymptotic,
        v.extra_poisson
    );
    // The transform itself, given DESeq2's coefficients and size factors:
    // exact.
    let vst = mat(&d["vst"]);
    let sf = vec(&d["sizeFactors"]);
    for j in 0..counts.ncols() {
        for i in 0..counts.nrows() {
            let ours = vst_value(counts.get(i, j) / sf[i], a0, a1);
            assert!((ours - vst.get(i, j)).abs() < 1e-10, "{name}: vst[{i},{j}] {ours} vs {}", vst.get(i, j));
        }
    }
    // With our own fit, the transform agrees closely.
    let ours = v.transform(&counts).unwrap();
    let maxdiff = ours.as_slice().iter().zip(vst.as_slice()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    // log2 units; the largest differences are at the lowest counts.
    eprintln!("{name}: VST max difference {maxdiff}");
    assert!(maxdiff < vst_tol, "{name}: VST with our fit differs by {maxdiff}");
    // The sparse path gives the same up to the constant vst(0).
    let sp = Vst::fit_sparse(&CsrMat::from_dense(&counts).unwrap(), method).unwrap();
    assert!(rel(sp.asymptotic, v.asymptotic) < 1e-9);
    let st = sp.transform_sparse(&CsrMat::from_dense(&counts).unwrap()).unwrap().to_dense();
    let c0 = v.transform_value(0.0);
    for (a, b) in st.as_slice().iter().zip(ours.as_slice()) {
        assert!((a + c0 - b).abs() < 1e-9);
    }
}

#[test]
fn vst_matches_deseq2_ratio() {
    check_vst("deseq2_ratio", SizeFactors::MedianRatio, 0.1, 0.1);
}

#[test]
fn vst_matches_deseq2_poscounts() {
    check_vst("deseq2_poscounts", SizeFactors::PosCounts, 0.25, 0.5);
}

fn check_o2pls(name: &str) {
    let d = load(name);
    let (x, y) = (mat(&d["x"]), mat(&d["y"]));
    let opts = O2plsOptions {
        algorithm: chemo::o2pls::O2plsAlgorithm::Simultaneous,
        n_joint: num(&d["n"]) as usize,
        n_x_ortho: num(&d["nx"]) as usize,
        n_y_ortho: num(&d["ny"]) as usize,
        x_scaling: Scaling::Center,
        y_scaling: Scaling::Center,
        folds: None,
    };
    let m = O2pls::fit(&x, &y, &opts).unwrap();
    let tol = 1e-6;
    close_cols("W", &m.x_weights, &mat(&d["W"]), tol);
    close_cols("C", &m.y_weights, &mat(&d["C"]), tol);
    close_cols("T", &m.x_scores, &mat(&d["Tt"]), tol);
    close_cols("U", &m.y_scores, &mat(&d["U"]), tol);
    if opts.n_x_ortho > 0 {
        close_cols("W_Yosc", &m.x_ortho_weights, &mat(&d["W_Yosc"]), tol);
        close_cols("T_Yosc", &m.x_ortho_scores, &mat(&d["T_Yosc"]), tol);
        close_cols("P_Yosc", &m.x_ortho_loadings, &mat(&d["P_Yosc"]), tol);
    }
    if opts.n_y_ortho > 0 {
        close_cols("C_Xosc", &m.y_ortho_weights, &mat(&d["C_Xosc"]), tol);
        close_cols("U_Xosc", &m.y_ortho_scores, &mat(&d["U_Xosc"]), tol);
        close_cols("P_Xosc", &m.y_ortho_loadings, &mat(&d["P_Xosc"]), tol);
    }
    for (ours, key) in [
        (m.r2x, "R2X"),
        (m.r2y, "R2Y"),
        (m.r2x_joint, "R2Xcorr"),
        (m.r2y_joint, "R2Ycorr"),
        (m.r2x_ortho, "R2X_YO"),
        (m.r2y_ortho, "R2Y_XO"),
        (m.r2x_hat, "R2Xhat"),
        (m.r2y_hat, "R2Yhat"),
    ] {
        assert!((ours - num(&d[key])).abs() < 1e-9, "{name}: {key} {ours} vs {}", num(&d[key]));
    }
    // B_T and B_U agree up to the signs of the components.
    let (bt, rbt) = (&m.b_t, mat(&d["B_T"]));
    for i in 0..bt.nrows() {
        for j in 0..bt.ncols() {
            assert!((bt.get(i, j).abs() - rbt.get(i, j).abs()).abs() < 1e-8, "{name}: B_T");
        }
    }
    let yp = m.predict_y(&mat(&d["xtest"])).unwrap();
    let ryp = mat(&d["Ypred"]);
    // OmicsPLS predicts without adding back the column means.
    for k in 0..yp.ncols() {
        for i in 0..yp.nrows() {
            let ours = yp.get(i, k) - m.y_scaler.mean[k];
            assert!((ours - ryp.get(i, k)).abs() < 1e-8, "{name}: prediction [{i},{k}] {ours} vs {}", ryp.get(i, k));
        }
    }
}

#[test]
fn o2pls_matches_omicspls() {
    for name in ["o2pls_211", "o2pls_100", "o2pls_221", "o2pls_112"] {
        check_o2pls(name);
    }
}

#[test]
fn mbpls_matches_multiblock() {
    let d = load("mbpls");
    let blocks: Vec<Mat> = d["blocks"].as_array().unwrap().iter().map(mat).collect();
    let y = mat(&d["y"]);
    let opts = PlsOptions {
        n_components: Some(3),
        scaling: Scaling::UnitVariance,
        y_scaling: Scaling::Center,
        folds: None,
        ..Default::default()
    };
    let m = MbPls::fit(&blocks, &y, BlockWeight::SqrtVariables, &opts).unwrap();
    close_cols("super scores", &m.model.scores, &mat(&d["superScores"]), 1e-8);
    close_cols("loading weights", &m.model.weights, &mat(&d["loadingWeights"]), 1e-8);
    for (b, bs) in d["blockScores"].as_array().unwrap().iter().enumerate() {
        close_cols(&format!("block {b} scores"), &m.blocks.block_scores[b], &mat(bs), 1e-8);
    }
}

/// Largest absolute difference relative to the largest reference value.
fn mat_rel(ours: &Mat, theirs: &Mat) -> f64 {
    assert_eq!((ours.nrows(), ours.ncols()), (theirs.nrows(), theirs.ncols()));
    let top = theirs.as_slice().iter().fold(0.0f64, |a, b| a.max(b.abs()));
    ours.as_slice().iter().zip(theirs.as_slice()).fold(0.0f64, |a, (x, y)| a.max((x - y).abs())) / top
}

/// Jack-knife of PLS coefficients against R pls (`var.jack`) on sacurine.
fn check_jackknife(name: &str) {
    let fx = load(name);
    let x = mat(&load("sacurine_x")["x"]);
    let y = mat(&fx["y"]);
    let a = fx["ncomp"].as_u64().unwrap() as usize;
    let opts = PlsOptions { n_components: Some(a), folds: Some(Folds::Interleaved(7)), ..Default::default() };
    let m = Pls::fit(&x, &y, &opts).unwrap();
    let d = mat_rel(&m.coefficients, &mat(&fx["coef"]));
    assert!(d < 1e-8, "{name}: coefficients differ by {d}");
    let segs = &m.segment_models.as_ref().unwrap().coefficients;
    for (g, theirs) in fx["segmentCoef"].as_array().unwrap().iter().enumerate() {
        let d = mat_rel(&segs[g], &mat(theirs));
        assert!(d < 1e-8, "{name}: segment {g} coefficients differ by {d}");
    }
    for (centre, key) in [(Centre::Full, "varMartens"), (Centre::Mean, "varTukey")] {
        let j = m.coefficient_jackknife(centre).unwrap();
        let mut var = j.se.clone();
        var.as_mut_slice().iter_mut().for_each(|v| *v *= *v);
        let d = mat_rel(&var, &mat(&fx[key]));
        assert!(d < 1e-7, "{name}: {key} differs by {d}");
    }
}

#[test]
fn jackknife_matches_pls_single_response() {
    check_jackknife("jackknife_age");
}

#[test]
fn jackknife_matches_pls_two_responses() {
    check_jackknife("jackknife_age_bmi");
}
