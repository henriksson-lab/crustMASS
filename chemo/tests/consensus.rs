//! Consensus OPLS-DA against R ConsensusOPLS 1.1 (GPL; black-box numerical
//! reference, fixture from `tests/reference/gen_consensus.R`), and its
//! definitions.

#![allow(clippy::needless_range_loop)]

use chemo::consensus::{ConsensusOpls, ConsensusOptions, ConsensusWeight};
use chemo::{Folds, Mat, Opls, OplsOptions, Scaling};
use serde_json::Value;

fn load() -> Value {
    let path = format!("{}/tests/data/consensus.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn mat(v: &Value) -> Mat {
    let rows: Vec<Vec<f64>> =
        v.as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
    Mat::from_rows(&rows).unwrap()
}

fn vec(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut s, mut sa, mut sb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        s += (x - ma) * (y - mb);
        sa += (x - ma).powi(2);
        sb += (y - mb).powi(2);
    }
    s / (sa * sb).sqrt()
}

fn fixture() -> (Vec<Mat>, Vec<String>, Value) {
    let d = load();
    let blocks: Vec<Mat> = d["blocks"].as_object().unwrap().values().map(mat).collect();
    let classes: Vec<String> = d["classes"].as_array().unwrap().iter().map(|c| c.as_str().unwrap().to_string()).collect();
    (blocks, classes, d)
}

#[test]
fn matches_consensus_opls_given_its_block_weights() {
    let (blocks, classes, d) = fixture();
    let n_ortho = d["nOcomp"].as_u64().unwrap() as usize;
    let opts = ConsensusOptions {
        opls: OplsOptions { n_ortho: Some(n_ortho), folds: Some(Folds::Contiguous(20)), ..Default::default() },
        weight: ConsensusWeight::Custom(vec(&d["rv"])),
        kernel_offset: 1.0,
    };
    let m = ConsensusOpls::fit_da(&blocks, &classes, &opts).unwrap();
    // Normalised kernels: (X_k X_k' + 1) / norm.
    for (k, b) in blocks.iter().enumerate() {
        let s = chemo::ColumnScaler::fit(b, Scaling::UnitVariance).transform(b).unwrap();
        let g = s.matmul(&s.transpose());
        let theirs = mat(d["normKernels"].as_object().unwrap().values().nth(k).unwrap());
        for i in 0..20 {
            for j in 0..20 {
                let ours = (g.get(i, j) + 1.0) / m.kernel_norms[k];
                assert!((ours - theirs.get(i, j)).abs() < 1e-10, "kernel {k} ({i},{j})");
            }
        }
    }
    let contribution = mat(&d["contribution"]);
    for k in 0..3 {
        for a in 0..3 {
            assert!((m.contribution.get(k, a) - contribution.get(k, a)).abs() < 1e-8, "contribution {k},{a}");
        }
    }
    // Scores agree up to scale and sign.
    let scores = mat(&d["scores"]);
    assert!(corr(m.model.scores.col(0), scores.col(0)).abs() > 1.0 - 1e-10);
    for a in 0..n_ortho {
        assert!(corr(m.model.ortho_scores.col(a), scores.col(a + 1)).abs() > 1.0 - 1e-10, "ortho {a}");
    }
    // R2Y agrees exactly. ConsensusOPLS's R2X (from its kernels) is below
    // the R2X of the concatenated data by a constant 1.7e-4 here, the same
    // for every component, so the per-component values agree.
    let (r2x, r2y) = (vec(&d["R2X"]), vec(&d["R2Y"]));
    assert!((m.model.r2y - r2y[n_ortho]).abs() < 1e-8);
    let mut ours = vec![m.model.r2x_pred[0]];
    for a in 0..n_ortho {
        ours.push(ours[a] + m.model.r2x_ortho[a]);
    }
    let offset = ours[0] - r2x[0];
    assert!(offset.abs() < 5e-4);
    for a in 0..=n_ortho {
        assert!((ours[a] - r2x[a] - offset).abs() < 1e-5, "R2X {a}");
    }
    // Leave-one-out Q2: ConsensusOPLS re-centres each training fold, while
    // chemo keeps the global scaling during cross-validation (as SIMCA and
    // ropls), so Q2 differs a little; it rises with the same components.
    let q2 = vec(&d["Q2"]);
    for a in 0..=n_ortho {
        assert!((m.model.q2_by_ortho[a] - q2[a]).abs() < 0.05, "Q2 {a}: {} vs {}", m.model.q2_by_ortho[a], q2[a]);
    }
}

#[test]
fn consensus_is_opls_on_weighted_blocks() {
    let (blocks, classes, _) = fixture();
    let opls = OplsOptions { n_ortho: Some(1), folds: None, ..Default::default() };
    let m = ConsensusOpls::fit_da(&blocks, &classes, &ConsensusOptions { opls: opls.clone(), ..Default::default() })
        .unwrap();
    // Build X_k sqrt(w_k / |X_k X_k'|) by hand, w_k the RV with centred y.
    let y: Vec<f64> = classes.iter().map(|c| if c == "B" { 1.0 } else { 0.0 }).collect();
    let my = y.iter().sum::<f64>() / 20.0;
    let yc: Vec<f64> = y.iter().map(|v| v - my).collect();
    let yy = yc.iter().map(|v| v * v).sum::<f64>();
    let mut x = Mat::empty(20);
    for (k, b) in blocks.iter().enumerate() {
        let s = chemo::ColumnScaler::fit(b, Scaling::UnitVariance).transform(b).unwrap();
        let kn = s.matmul(&s.transpose()).as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
        let xty: f64 = (0..s.ncols()).map(|j| s.col(j).iter().zip(&yc).map(|(a, b)| a * b).sum::<f64>().powi(2)).sum();
        let rv = xty / (kn * yy);
        assert!((rv - m.rv[k]).abs() < 1e-12, "RV {k}");
        assert!((kn - m.kernel_norms[k]).abs() < 1e-9 * kn);
        let f = (rv / kn).sqrt();
        for j in 0..s.ncols() {
            x.push_col(&s.col(j).iter().map(|v| v * f).collect::<Vec<_>>());
        }
    }
    let o = Opls::fit_da(&x, &classes, &OplsOptions { scaling: Scaling::None, ..opls }).unwrap();
    for i in 0..20 {
        assert!((o.scores.get(i, 0) - m.model.scores.get(i, 0)).abs() < 1e-9);
        assert!((o.ortho_scores.get(i, 0) - m.model.ortho_scores.get(i, 0)).abs() < 1e-9);
    }
    // lambda_ka = t' X_k X_k' t / (|K_k| t't) and loadings X_k't / t't.
    for (k, (s0, e)) in m.ranges.iter().enumerate() {
        let t = m.model.scores.col(0);
        let tt: f64 = t.iter().map(|v| v * v).sum();
        let b = chemo::ColumnScaler::fit(&blocks[k], Scaling::UnitVariance).transform(&blocks[k]).unwrap();
        let xt: Vec<f64> = (0..e - s0).map(|j| b.col(j).iter().zip(t).map(|(a, c)| a * c).sum()).collect();
        let lam = xt.iter().map(|v| v * v).sum::<f64>() / (m.kernel_norms[k] * tt);
        assert!((lam - m.lambda.get(k, 0)).abs() < 1e-12);
        for j in 0..e - s0 {
            assert!((xt[j] / tt - m.block_loadings[k].get(j, 0)).abs() < 1e-12);
        }
    }
    let total: f64 = m.contribution.col(0).iter().sum();
    assert!((total - 1.0).abs() < 1e-12);
    // Prediction on the training blocks equals the fitted values.
    let p = m.predict(&blocks).unwrap();
    let f = m.model.fitted();
    for i in 0..20 {
        assert!((p.get(i, 0) - f.get(i, 0)).abs() < 1e-9);
    }
}

#[test]
fn bad_input_is_rejected() {
    let (blocks, classes, _) = fixture();
    let o = ConsensusOptions { opls: OplsOptions { n_ortho: Some(1), folds: None, ..Default::default() }, ..Default::default() };
    assert!(ConsensusOpls::fit_da(&[], &classes, &o).is_err());
    let mut bad = blocks.clone();
    bad[1].set(0, 0, f64::NAN);
    assert!(ConsensusOpls::fit_da(&bad, &classes, &o).is_err());
    let short = vec![blocks[0].clone(), blocks[1].select_rows(&(0..10).collect::<Vec<_>>())];
    assert!(ConsensusOpls::fit_da(&short, &classes, &o).is_err());
    let w = ConsensusOptions { weight: ConsensusWeight::Custom(vec![1.0, -1.0, 1.0]), ..o.clone() };
    assert!(ConsensusOpls::fit_da(&blocks, &classes, &w).is_err());
    let w = ConsensusOptions { weight: ConsensusWeight::Custom(vec![1.0]), ..o };
    assert!(ConsensusOpls::fit_da(&blocks, &classes, &w).is_err());
}

#[test]
fn permutation_test_refits_the_block_weights() {
    let (blocks, classes, _) = fixture();
    let opls = OplsOptions { n_ortho: Some(1), folds: Some(Folds::Interleaved(5)), ..Default::default() };
    let order = ["A", "B"];
    let (y, _) = chemo::pls::dummy_y_ordered(&classes, &order).unwrap();
    let m = ConsensusOpls::fit_da_ordered(&blocks, &classes, &order, &ConsensusOptions { opls: opls.clone(), ..Default::default() })
        .unwrap();
    assert_eq!(m.model.response_classes().unwrap(), ["B"]);
    let p = m.permutation_test(&blocks, &y, None, 30, 4).unwrap();
    assert_eq!(p.perm_q2.len(), 30);
    assert!(p.p_q2 < 0.05, "p(Q2) = {}", p.p_q2);
    assert_eq!(p.q2, m.model.q2.unwrap());
    // With equal weights the block scaling does not depend on Y, and the
    // test is that of the underlying OPLS model on the concatenated blocks.
    let eq = ConsensusOpls::fit(&blocks, &y, &ConsensusOptions { opls, weight: ConsensusWeight::Equal, ..Default::default() })
        .unwrap();
    let mut x = Mat::empty(20);
    blocks.iter().for_each(|b| (0..b.ncols()).for_each(|j| x.push_col(b.col(j))));
    let a = eq.permutation_test(&blocks, &y, None, 10, 9).unwrap();
    let b = eq.model.permutation_test(&x, &y, None, 10, 9).unwrap();
    for (u, v) in a.perm_q2.iter().zip(&b.perm_q2) {
        assert!((u - v).abs() < 1e-10);
    }
    assert!(m.permutation_test(&blocks, &Mat::zeros(20, 2), None, 3, 1).is_err());
}
