//! Behaviour of the features without an external reference: sparse and dense
//! paths agree, diagnostics satisfy their defining identities, model
//! selection and validation behave on data with known structure.

#![allow(clippy::needless_range_loop)]

use chemo::batch::{Alignment, BatchEvolution, BatchOptions};
use chemo::diagnostics::{t2_ellipse, t2_limit, LatentModel};
use chemo::io;
use chemo::multiblock::{BaseOptions, BlockWeight, Hierarchical, MbPca};
use chemo::o2pls::O2plsAlgorithm;
use chemo::stats::{f_quantile, Rng};
use chemo::validation::{confusion_matrix, cv_anova, permutation_test_opls, permutation_test_pls};
use chemo::{
    ChemoError, CsrMat, Folds, Mat, O2pls, O2plsOptions, Opls, OplsOptions, Pca, PcaOptions, Pls, PlsOptions, Scaling,
};

/// `n x p` data with `k` latent factors, noise `sd`, and a response on
/// factor 1. With `zeros > 0`, that fraction of entries and all negative
/// values are set to zero (sparse-like data; this adds structure beyond the
/// `k` factors).
fn latent(n: usize, p: usize, k: usize, sd: f64, zeros: f64, seed: u64) -> (Mat, Vec<f64>) {
    let mut r = Rng::new(seed);
    let t: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| r.normal()).collect()).collect();
    let l: Vec<Vec<f64>> = (0..k).map(|_| (0..p).map(|_| r.normal()).collect()).collect();
    let mut x = Mat::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            let mut v = 5.0 + (0..k).map(|a| t[a][i] * l[a][j] * (3.0 - a as f64)).sum::<f64>() + sd * r.normal();
            if zeros > 0.0 && (r.uniform() < zeros || v < 0.0) {
                v = 0.0;
            }
            x.set(i, j, v);
        }
    }
    let y = t[0].iter().map(|v| v + 0.2 * r.normal()).collect();
    (x, y)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn sparse_and_dense_give_the_same_models() {
    let (x, y) = latent(48, 30, 3, 0.5, 0.4, 1);
    let xs = CsrMat::from_dense(&x).unwrap();
    assert!(xs.nnz() < 48 * 30);
    let (xnew, _) = latent(6, 30, 3, 0.5, 0.4, 2);
    let xnew_s = CsrMat::from_dense(&xnew).unwrap();

    for scaling in [Scaling::UnitVariance, Scaling::Pareto, Scaling::Center] {
        let po = PcaOptions { n_components: Some(3), scaling, ..Default::default() };
        let (a, b) = (Pca::fit(&x, &po).unwrap(), Pca::fit(&xs, &po).unwrap());
        assert!(max_abs_diff(a.scores.as_slice(), b.scores.as_slice()) < 1e-8, "PCA scores ({scaling:?})");
        assert!(max_abs_diff(&a.q2, &b.q2) < 1e-8, "PCA Q2");
        assert!(max_abs_diff(&a.dmodx(), &b.dmodx()) < 1e-8, "PCA DModX");
        assert!(max_abs_diff(&a.r2_per_variable(), &b.r2_per_variable()) < 1e-8, "PCA R2 per variable");
        let (ta, tb) = (a.transform(&xnew).unwrap(), b.transform(&xnew_s).unwrap());
        assert!(max_abs_diff(ta.as_slice(), tb.as_slice()) < 1e-8, "PCA projection");
        let (pa, pb) = (a.project(&xnew).unwrap(), b.project(&xnew_s).unwrap());
        assert!(max_abs_diff(&a.dmodx_of(&pa), &b.dmodx_of(&pb)) < 1e-8, "PCA DModX of new rows");
    }

    let ym = Mat::from_column(&y);
    let po = PlsOptions { n_components: None, ..Default::default() };
    let (a, b) = (Pls::fit(&x, &ym, &po).unwrap(), Pls::fit(&xs, &ym, &po).unwrap());
    assert_eq!(a.n_components(), b.n_components());
    assert!(max_abs_diff(a.scores.as_slice(), b.scores.as_slice()) < 1e-8, "PLS scores");
    assert!(max_abs_diff(&a.q2, &b.q2) < 1e-8, "PLS Q2");
    let (ca, cb) = (a.cv_predictions.clone().unwrap(), b.cv_predictions.clone().unwrap());
    assert!(max_abs_diff(ca.as_slice(), cb.as_slice()) < 1e-8, "PLS CV predictions");
    let (pa, pb) = (a.predict(&xnew).unwrap(), b.predict(&xnew_s).unwrap());
    assert!(max_abs_diff(pa.as_slice(), pb.as_slice()) < 1e-8, "PLS predictions");

    let oo = OplsOptions { n_ortho: Some(2), ..Default::default() };
    let (a, b) = (Opls::fit(&x, &y, &oo).unwrap(), Opls::fit(&xs, &y, &oo).unwrap());
    assert!(max_abs_diff(a.scores.as_slice(), b.scores.as_slice()) < 1e-8, "OPLS scores");
    assert!((a.q2.unwrap() - b.q2.unwrap()).abs() < 1e-10, "OPLS Q2");
    assert!(max_abs_diff(&a.hotelling_t2(), &b.hotelling_t2()) < 1e-8, "OPLS T2");
    assert!(max_abs_diff(&a.dmodx(), &b.dmodx()) < 1e-8, "OPLS DModX");
    let (pa, pb) = (a.predict(&xnew).unwrap(), b.predict(&xnew_s).unwrap());
    assert!(max_abs_diff(pa.as_slice(), pb.as_slice()) < 1e-8, "OPLS predictions");

    let yb = latent(48, 7, 2, 0.5, 0.0, 3).0;
    let o2 = O2plsOptions { n_joint: 2, n_x_ortho: 1, n_y_ortho: 1, ..Default::default() };
    let (a, b) = (O2pls::fit(&x, &yb, &o2).unwrap(), O2pls::fit(&xs, &yb, &o2).unwrap());
    assert!((a.r2x - b.r2x).abs() < 1e-9 && (a.q2y.unwrap() - b.q2y.unwrap()).abs() < 1e-9, "O2PLS");
}

#[test]
fn diagnostics_identities() {
    let (x, y) = latent(40, 12, 2, 0.3, 0.0, 5);
    let m = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let n = 40usize;
    // T = X_s R for all components.
    let xs = m.x_scaler.transform(&x).unwrap();
    let t = xs.matmul(&m.projection_weights());
    assert!(max_abs_diff(t.as_slice(), m.all_scores().as_slice()) < 1e-9);
    // Contributions sum to scores and to T2.
    let rows: Vec<usize> = (0..n).collect();
    let sc = m.score_contributions(&x, &rows).unwrap();
    for i in 0..n {
        assert!((sc[0].row(i).iter().sum::<f64>() - m.scores.get(i, 0)).abs() < 1e-9);
    }
    let t2c = m.t2_contributions(&x, &rows).unwrap();
    let t2 = m.hotelling_t2();
    for i in 0..n {
        assert!((t2c.row(i).iter().sum::<f64>() - t2[i]).abs() < 1e-8);
    }
    // Residual contributions square-sum to the residual SS behind DModX.
    let rc = m.residual_contributions(&x, &rows).unwrap();
    for i in 0..n {
        let ss: f64 = rc.row(i).iter().map(|v| v * v).sum();
        assert!((ss - m.residuals.row_ss[i]).abs() < 1e-9 * ss.max(1.0));
    }
    // DModX of the training rows, projected as new rows, differs only by
    // the training correction factor sqrt(N / (N - A - A0)).
    let pr = m.project(&x).unwrap();
    let f = (n as f64 / (n as f64 - 2.0 - 1.0)).sqrt();
    for (a, b) in m.dmodx().iter().zip(m.dmodx_of(&pr)) {
        assert!((a - b * f).abs() < 1e-9);
    }
    // Pooled normalised DModX^2 averages ~ N / (N - A - A0) * (N - A - A0) / N = 1.
    let mean_sq: f64 = m.dmodx().iter().map(|d| d * d).sum::<f64>() / n as f64;
    assert!((mean_sq - 1.0).abs() < 1e-9 * 10.0, "mean DModX^2 = {mean_sq}");
    // T2 limit and ellipse.
    let lim = t2_limit(40, 2, 0.05);
    let expect = 2.0 * (1600.0 - 1.0) / (40.0 * 38.0) * f_quantile(0.95, 2.0, 38.0);
    assert!((lim - expect).abs() < 1e-12);
    let (ra, _) = t2_ellipse(4.0, 1.0, 40, 0.05);
    assert!((ra - (4.0 * lim).sqrt()).abs() < 1e-12);
    assert!(m.dmodx_limit(0.05) > 1.0);
    // S-plot correlation equals the direct correlation of t with X_s.
    let (_, corr) = m.s_plot();
    for (j, c) in corr.col(0).iter().enumerate() {
        let col = xs.col(j);
        let r = pearson(m.scores.col(0), col);
        assert!((c - r).abs() < 1e-9, "p(corr)[{j}]");
    }
    // Coefficients for unscaled data reproduce the predictions.
    let (b0, b) = m.coefficients_original();
    let fit = m.fitted();
    for i in 0..n {
        let yp = b0[0] + x.row(i).iter().zip(b.col(0)).map(|(a, c)| a * c).sum::<f64>();
        assert!((yp - fit.get(i, 0)).abs() < 1e-9);
    }
    let pls = Pls::fit(&x, &Mat::from_column(&y), &PlsOptions { n_components: Some(2), ..Default::default() }).unwrap();
    let (b0, b) = pls.coefficients_original();
    let fit = pls.fitted();
    for i in 0..n {
        let yp = b0[0] + x.row(i).iter().zip(b.col(0)).map(|(a, c)| a * c).sum::<f64>();
        assert!((yp - fit.get(i, 0)).abs() < 1e-9);
    }
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let sab: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let saa: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let sbb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    sab / (saa * sbb).sqrt()
}

#[test]
fn pca_cross_validation_finds_the_rank() {
    let (x, _) = latent(60, 25, 3, 0.3, 0.0, 9);
    let m = Pca::fit(&x, &PcaOptions::default()).unwrap();
    assert_eq!(m.n_components(), 3, "Q2 {:?}", m.q2);
    assert!(m.q2_cum[2] > 0.8);
    // Pure noise has no predictive component.
    let mut r = Rng::new(3);
    let noise = Mat::from_col_major(60, 25, (0..1500).map(|_| r.normal()).collect()).unwrap();
    assert_eq!(Pca::fit(&noise, &PcaOptions::default()).unwrap_err(), ChemoError::NoSignificantComponent);
    // Without cross-validation, the variance rule.
    let v = Pca::fit(&x, &PcaOptions { folds: None, ..Default::default() }).unwrap();
    assert!(v.q2.is_empty() && v.n_components() >= 2);
    // Missing values: still works and close to complete-data scores.
    let mut xm = x.clone();
    let mut rr = Rng::new(4);
    for _ in 0..40 {
        xm.set(rr.below(60), rr.below(25), f64::NAN);
    }
    let mm = Pca::fit(&xm, &PcaOptions { n_components: Some(3), ..Default::default() }).unwrap();
    assert!(pearson(mm.scores.col(0), m.scores.col(0)).abs() > 0.99);
}

#[test]
fn permutation_tests_and_cv_anova() {
    let (x, y) = latent(36, 15, 2, 0.3, 0.0, 11);
    let oo = OplsOptions { n_ortho: Some(1), ..Default::default() };
    let pt = permutation_test_opls(&x, &y, &oo, 40, 7).unwrap();
    assert_eq!(pt.perm_q2.len(), 40);
    assert!(pt.p_q2 <= 1.0 / 41.0 + 1e-12 && pt.p_r2y <= 1.0 / 41.0 + 1e-12);
    assert!(pt.intercept_q2 < 0.05, "Q2 intercept {}", pt.intercept_q2);
    // Deterministic for a seed.
    let pt2 = permutation_test_opls(&x, &y, &oo, 40, 7).unwrap();
    assert_eq!(pt.perm_q2, pt2.perm_q2);
    // A response unrelated to X.
    let mut r = Rng::new(99);
    let noise: Vec<f64> = (0..36).map(|_| r.normal()).collect();
    let pn = permutation_test_pls(
        &x,
        &Mat::from_column(&noise),
        &PlsOptions { n_components: Some(1), ..Default::default() },
        40,
        1,
    )
    .unwrap();
    // Under the null p(Q2) is uniform over permutations; with this seed
    // it is not extreme.
    assert!(pn.p_q2 > 0.01, "p(Q2) for noise = {}", pn.p_q2);
    assert!(pn.q2 < 0.1);

    let m = Opls::fit(&x, &y, &oo).unwrap();
    let a = m.cv_anova(&Mat::from_column(&y)).unwrap().remove(0);
    assert!(a.p < 1e-6 && a.f > 10.0);
    assert_eq!(a.df_regression, 4.0);
    assert_eq!(a.df_residual, 36.0 - 4.0 - 1.0);
    // CV-ANOVA is consistent with Q2: SS_res / SS_tot = 1 - Q2.
    assert!((a.ss_residual / a.ss_total - (1.0 - m.q2.unwrap())).abs() < 1e-9);
    assert!(cv_anova(&[1.0, 2.0], &[1.0, 2.0], 1).is_err());
}

#[test]
fn permutation_test_of_a_fitted_model() {
    let (x, y) = latent(36, 15, 2, 0.3, 0.0, 11);
    let ym = Mat::from_column(&y);
    // Components selected automatically: the model keeps its options and
    // the refits use the selected counts.
    let oo = OplsOptions::default();
    let m = Opls::fit(&x, &y, &oo).unwrap();
    assert!(m.options.n_ortho.is_none());
    let a = m.permutation_test(&x, &ym, None, 20, 3).unwrap();
    let b = permutation_test_opls(&x, &y, &oo, 20, 3).unwrap();
    assert_eq!(a.perm_q2, b.perm_q2);
    assert_eq!((a.r2y, a.q2), (b.r2y, b.q2));
    let po = PlsOptions::default();
    let p = Pls::fit(&x, &ym, &po).unwrap();
    assert_eq!(
        p.permutation_test(&x, &ym, None, 20, 3).unwrap().perm_r2y,
        permutation_test_pls(&x, &ym, &po, 20, 3).unwrap().perm_r2y
    );
    // Data that is not the training data's shape is refused.
    assert!(m.permutation_test(&x.select_rows(&(0..20).collect::<Vec<_>>()), &ym, None, 5, 1).is_err());
    assert!(m.permutation_test(&x, &Mat::zeros(36, 2), None, 5, 1).is_err());
    // Without cross-validation there is no Q2 to test.
    let nocv = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), folds: None, ..Default::default() }).unwrap();
    assert!(nocv.permutation_test(&x, &ym, None, 5, 1).is_err());
}

#[test]
fn response_classes_name_the_dummy_columns() {
    let (x, y) = latent(30, 12, 2, 0.3, 0.0, 13);
    let labels: Vec<&str> = y.iter().map(|&v| if v > 0.0 { "high" } else { "low" }).collect();
    let o = OplsOptions { n_ortho: Some(1), ..Default::default() };
    let m = Opls::fit_da_ordered(&x, &labels, &["low", "high"], &o).unwrap();
    assert_eq!(m.response_classes().unwrap(), ["high"]);
    assert_eq!(m.coefficients().ncols(), 1);
    let (x3, l3) = three_classes(4);
    let m3 = Pls::fit_da(&x3, &l3, &PlsOptions { n_components: Some(2), ..Default::default() }).unwrap();
    assert_eq!(m3.response_classes().unwrap(), m3.classes.as_deref().unwrap());
    assert_eq!(m3.coefficients.ncols(), 3);
    assert!(Opls::fit(&x, &y, &o).unwrap().response_classes().is_none());
}

#[test]
fn discriminant_cv_confusion() {
    let (x, y) = latent(40, 12, 2, 0.3, 0.0, 21);
    let labels: Vec<&str> = y.iter().map(|&v| if v > 0.0 { "case" } else { "control" }).collect();
    let m = Opls::fit_da(&x, &labels, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let cv = m.cv_classes().unwrap();
    let cm = confusion_matrix(&labels, &cv, m.classes.as_ref().unwrap());
    let correct = cm.get(0, 0) + cm.get(1, 1);
    assert_eq!(cm.as_slice().iter().sum::<f64>(), 40.0);
    assert!(correct >= 34.0, "{correct}/40 correct in cross-validation");
}

#[test]
fn batch_evolution_flags_a_deviating_batch() {
    let mut r = Rng::new(5);
    let mut make = |len: usize, fault: bool| {
        let mut rows = vec![];
        let mut mat = vec![];
        for k in 0..len {
            let tm = k as f64 / (len - 1) as f64;
            let mut v = [tm * 10.0, (tm * 3.0).sin() * 4.0, 2.0 - tm * 5.0, tm * tm * 6.0];
            if fault && tm > 0.5 {
                v[1] += 6.0;
                v[3] -= 5.0;
            }
            rows.push(v.iter().map(|a| a + 0.2 * r.normal()).collect::<Vec<_>>());
            mat.push(tm * len as f64);
        }
        (Mat::from_rows(&rows).unwrap(), mat)
    };
    let (mut batches, mut maturity) = (vec![], vec![]);
    for b in 0..8 {
        let (x, m) = make(30 + 3 * b, false);
        batches.push(x);
        maturity.push(m);
    }
    let opts = BatchOptions {
        pls: PlsOptions { n_components: Some(2), ..Default::default() },
        alignment: Alignment::Relative,
        grid_points: 50,
        limit_sd: 3.0,
    };
    let be = BatchEvolution::fit(&batches, &maturity, &opts).unwrap();
    assert_eq!(be.trajectories.len(), 8);
    let (good, gm) = make(33, false);
    let (bad, bm) = make(33, true);
    let mg = be.monitor(&good, &gm).unwrap();
    let mb = be.monitor(&bad, &bm).unwrap();
    assert!(mb.dmodx_alarms.len() + mb.score_alarms.len() > 10, "faulty batch not flagged");
    assert!(mb.dmodx_alarms.iter().all(|&g| be.grid[g] > 0.4), "alarms before the fault");
    assert!(mg.dmodx_alarms.len() + mg.score_alarms.len() < mb.dmodx_alarms.len() + mb.score_alarms.len());
    let blm = be.batch_level_pca(None, &PcaOptions { n_components: Some(2), folds: None, ..Default::default() });
    assert!(blm.is_ok());
    assert_eq!(be.batch_level_matrix(None).unwrap().ncols(), 2 * 50);
}

#[test]
fn multiblock_identities() {
    let (x1, y) = latent(30, 8, 2, 0.3, 0.0, 31);
    let (x2, _) = latent(30, 5, 2, 0.3, 0.0, 32);
    let blocks = vec![x1.clone(), x2.clone()];
    let po = PcaOptions { n_components: Some(2), folds: None, ..Default::default() };
    let m = MbPca::fit(&blocks, BlockWeight::SqrtVariables, &po).unwrap();
    // Super scores are the weighted sum of the deflated block scores.
    for a in 0..2 {
        for i in 0..30 {
            let s: f64 =
                (0..2).map(|b| m.blocks.super_weights.get(b, a) * m.blocks.block_scores_deflated[b].get(i, a)).sum();
            assert!((s - m.model.scores.get(i, a)).abs() < 1e-9);
        }
    }
    let sw: f64 = (0..2).map(|b| m.blocks.super_weights.get(b, 0).powi(2)).sum();
    assert!((sw - 1.0).abs() < 1e-12);
    let t = m.transform(&blocks).unwrap();
    assert!(max_abs_diff(t.as_slice(), m.model.scores.as_slice()) < 1e-9);

    let ym = Mat::from_column(&y);
    let h = Hierarchical::fit(
        &blocks,
        &[BaseOptions::Pca(po.clone()), BaseOptions::Pls(PlsOptions { n_components: Some(2), ..Default::default() })],
        Some(&ym),
        &po,
        &PlsOptions { n_components: Some(2), folds: None, ..Default::default() },
    )
    .unwrap();
    assert_eq!(h.top_variables, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    let p = h.predict(&blocks).unwrap();
    let r = pearson(p.col(0), &y);
    assert!(r > 0.9, "hierarchical fit r = {r}");
}

#[test]
fn o2pls_sequential_and_cv() {
    let (x, _) = latent(40, 12, 2, 0.3, 0.0, 41);
    let (y, _) = latent(40, 6, 2, 0.3, 0.0, 41);
    for algorithm in [O2plsAlgorithm::Simultaneous, O2plsAlgorithm::Sequential] {
        let o = O2plsOptions { algorithm, n_joint: 2, n_x_ortho: 1, n_y_ortho: 1, ..Default::default() };
        let m = O2pls::fit(&x, &y, &o).unwrap();
        assert!(m.r2x > 0.5 && m.r2y > 0.5);
        assert!(m.q2y.unwrap() > 0.0 && m.q2x.unwrap() > 0.0);
        let yp = m.predict_y(&x).unwrap();
        assert_eq!((yp.nrows(), yp.ncols()), (40, 6));
        let xp = m.predict_x(&y).unwrap();
        assert_eq!((xp.nrows(), xp.ncols()), (40, 12));
    }
    // Wide blocks use the implicit SVD.
    let (xw, _) = latent(30, 400, 2, 0.3, 0.0, 51);
    let (yw, _) = latent(30, 350, 2, 0.3, 0.0, 51);
    let o = O2plsOptions { n_joint: 2, n_x_ortho: 1, n_y_ortho: 0, folds: None, ..Default::default() };
    let m = O2pls::fit(&xw, &yw, &o).unwrap();
    // W is orthonormal.
    let wtw = m.x_weights.transpose().matmul(&m.x_weights);
    assert!((wtw.get(0, 0) - 1.0).abs() < 1e-9 && wtw.get(0, 1).abs() < 1e-9);
    assert!(m.r2x_joint > 0.3);
}

#[test]
fn io_roundtrip() {
    let dir = std::env::temp_dir().join(format!("chemo-io-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let x = Mat::from_rows(&[[1.0, f64::NAN, 3.5], [0.0, 2.0, -1.0]]).unwrap();
    let rn = vec!["a".to_string(), "b".to_string()];
    let cn = vec!["u".to_string(), "v".to_string(), "w".to_string()];
    for ext in ["tsv", "csv"] {
        let p = dir.join(format!("t.{ext}"));
        io::write_table(&p, "id", &rn, &cn, &x).unwrap();
        let t = io::read_table(&p).unwrap();
        assert_eq!(t.row_names, rn);
        assert_eq!(t.col_names, cn);
        assert!(t.data.get(0, 1).is_nan());
        assert_eq!(t.data.get(1, 2), -1.0);
    }
    let s = CsrMat::from_dense(&Mat::from_rows(&[[0.0, 2.0], [1.5, 0.0], [0.0, 0.0]]).unwrap()).unwrap();
    let p = dir.join("m.mtx");
    io::write_matrix_market(&p, &s).unwrap();
    let back = io::read_matrix_market(&p).unwrap();
    assert_eq!(back.to_dense(), s.to_dense());
    std::fs::write(dir.join("bad.tsv"), "id\tu\na\tx\n").unwrap();
    assert!(io::read_table(dir.join("bad.tsv")).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn folds_variants_run() {
    let (x, y) = latent(30, 10, 2, 0.3, 0.0, 61);
    for f in [Folds::Contiguous(5), Folds::Custom((0..30).map(|i| i % 3).collect())] {
        let m = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), folds: Some(f), ..Default::default() }).unwrap();
        assert!(m.q2.unwrap() > 0.5);
    }
}

/// Three classes along two latent directions, plus strong variation
/// unrelated to the classes.
fn three_classes(seed: u64) -> (Mat, Vec<String>) {
    let mut r = Rng::new(seed);
    let (n, p) = (60, 20);
    let l: Vec<Vec<f64>> = (0..3).map(|_| (0..p).map(|_| r.normal()).collect()).collect();
    let mut x = Mat::zeros(n, p);
    let mut labels = vec![];
    for i in 0..n {
        let g = i % 3;
        let centre = [[0.0, 0.0], [1.5, 0.0], [0.0, 1.5]][g];
        let (a, b) = (centre[0] + 0.5 * r.normal(), centre[1] + 0.5 * r.normal());
        let o = 3.0 * r.normal();
        for j in 0..p {
            x.set(i, j, 10.0 + a * l[0][j] + b * l[1][j] + o * l[2][j] + 0.3 * r.normal());
        }
        labels.push(["ctrl", "dose1", "dose2"][g].to_string());
    }
    (x, labels)
}

#[test]
fn multiclass_oplsda() {
    let (x, labels) = three_classes(71);
    let m = Opls::fit_da(&x, &labels, &OplsOptions::default()).unwrap();
    assert_eq!(m.n_pred(), 2, "G - 1 predictive components");
    assert!(m.n_ortho() >= 1, "the class-unrelated direction is orthogonal");
    assert_eq!(m.y_weights.nrows(), 3);
    // Orthogonal scores carry no class information: Y_s' t_o = 0.
    let (y, _) = chemo::pls::dummy_y(&labels).unwrap();
    let ys = m.y_scaler.transform(&y).unwrap();
    for k in 0..m.n_ortho() {
        for c in 0..3 {
            let d: f64 = ys.col(c).iter().zip(m.ortho_scores.col(k)).map(|(a, b)| a * b).sum();
            assert!(d.abs() < 1e-8, "Y'T_o[{c},{k}] = {d}");
        }
    }
    // Scores are mutually orthogonal and equal X_s R.
    let t = m.all_scores();
    let tt = t.transpose().matmul(&t);
    for a in 0..t.ncols() {
        for b in 0..a {
            assert!(tt.get(a, b).abs() < 1e-8 * tt.get(a, a), "t{a}'t{b}");
        }
    }
    let xs = m.x_scaler.transform(&x).unwrap();
    assert!(max_abs_diff(xs.matmul(&m.projection_weights()).as_slice(), t.as_slice()) < 1e-9);
    // Coefficients reproduce the fitted values; projection reproduces them.
    let (b0, b) = m.coefficients_original();
    let fit = m.fitted();
    for c in 0..3 {
        for i in 0..60 {
            let v = b0[c] + x.row(i).iter().zip(b.col(c)).map(|(a, w)| a * w).sum::<f64>();
            assert!((v - fit.get(i, c)).abs() < 1e-9);
        }
    }
    assert!(max_abs_diff(m.predict(&x).unwrap().as_slice(), fit.as_slice()) < 1e-9);
    // Cross-validated classification.
    let cv = m.cv_classes().unwrap();
    let cm = confusion_matrix(&labels, &cv, m.classes.as_ref().unwrap());
    let correct = (0..3).map(|k| cm.get(k, k)).sum::<f64>();
    assert!(correct >= 50.0, "{correct}/60 correct");
    assert_eq!(m.cv_anova(&y).unwrap().len(), 3);
    let (cov, corr) = m.s_plot();
    assert_eq!((cov.ncols(), corr.ncols()), (2, 2));
    assert_eq!(m.vip_pred.len(), 20);
    // Sparse data give the same model.
    let s = Opls::fit_da(&CsrMat::from_dense(&x).unwrap(), &labels, &OplsOptions::default()).unwrap();
    assert!(max_abs_diff(s.all_scores().as_slice(), t.as_slice()) < 1e-8);
}

#[test]
fn multi_response_opls() {
    let (x, y1) = latent(50, 15, 3, 0.3, 0.0, 81);
    let mut r = Rng::new(82);
    let y2: Vec<f64> = (0..50).map(|i| 0.5 * y1[i] + x.get(i, 3) * 0.2 + 0.3 * r.normal()).collect();
    let mut y = Mat::from_column(&y1);
    y.push_col(&y2);
    // Without orthogonal components OPLS is PLS.
    let o = Opls::fit_multi(&x, &y, &OplsOptions { n_ortho: Some(0), n_pred: Some(2), ..Default::default() }).unwrap();
    let p = Pls::fit(&x, &y, &PlsOptions { n_components: Some(2), ..Default::default() }).unwrap();
    assert!(max_abs_diff(o.fitted().as_slice(), p.fitted().as_slice()) < 1e-9);
    assert!((o.r2y - p.r2y_cum[1]).abs() < 1e-10);
    // With orthogonal components: scores uncorrelated with both responses.
    let m = Opls::fit_multi(&x, &y, &OplsOptions { n_ortho: Some(2), ..Default::default() }).unwrap();
    assert_eq!(m.n_pred(), 2);
    let ys = m.y_scaler.transform(&y).unwrap();
    for k in 0..2 {
        for c in 0..2 {
            let d: f64 = ys.col(c).iter().zip(m.ortho_scores.col(k)).map(|(a, b)| a * b).sum();
            assert!(d.abs() < 1e-8, "Y'T_o[{c},{k}] = {d}");
        }
    }
    assert!(m.q2.unwrap() > 0.5);
    assert_eq!(m.rmsee(&y).unwrap().len(), 2);
    // A single-column fit_multi is fit.
    let a =
        Opls::fit_multi(&x, &Mat::from_column(&y1), &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let b = Opls::fit(&x, &y1, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    assert_eq!(a.scores.as_slice(), b.scores.as_slice());
}

#[test]
fn jackknife_intervals() {
    use chemo::jackknife::Centre;
    let (x, y) = latent(42, 12, 3, 0.3, 0.0, 91);
    let ym = Mat::from_column(&y);
    // Single-y OPLS with k orthogonal components predicts like PLS with
    // k + 1, in every segment, so the coefficient jack-knives agree.
    let o = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), ..Default::default() }).unwrap();
    let p = Pls::fit(&x, &ym, &PlsOptions { n_components: Some(2), ..Default::default() }).unwrap();
    let (jo, jp) = (o.coefficient_jackknife(Centre::Full).unwrap(), p.coefficient_jackknife(Centre::Full).unwrap());
    assert!(max_abs_diff(jo.estimate.as_slice(), jp.estimate.as_slice()) < 1e-9);
    assert!(max_abs_diff(jo.se.as_slice(), jp.se.as_slice()) < 1e-9);
    assert_eq!(jo.segments, 7);
    // Interval: estimate +- t(0.975, 6) se.
    let (lo, hi) = jp.interval(0.05);
    let t = chemo::stats::t_quantile(0.975, 6.0);
    for j in 0..12 {
        let (e, s) = (jp.estimate.get(j, 0), jp.se.get(j, 0));
        assert!((lo.get(j, 0) - (e - t * s)).abs() < 1e-12 && (hi.get(j, 0) - (e + t * s)).abs() < 1e-12);
        let excl = jp.excludes_zero(0.05).get(j, 0) == 1.0;
        assert_eq!(excl, lo.get(j, 0) > 0.0 || hi.get(j, 0) < 0.0);
    }
    // Strong predictors have intervals excluding zero.
    assert!(jp.excludes_zero(0.05).as_slice().iter().sum::<f64>() >= 3.0);
    // Coefficients for unscaled data.
    let jo = p.coefficient_jackknife_original(Centre::Full).unwrap();
    let (_, b) = p.coefficients_original();
    assert!(max_abs_diff(jo.estimate.as_slice(), b.as_slice()) < 1e-12);
    // Loadings and VIP: finite, non-negative standard errors.
    for j in [
        p.loading_jackknife(Centre::Full).unwrap(),
        p.vip_jackknife(Centre::Mean).unwrap(),
        o.loading_jackknife(Centre::Full).unwrap(),
        o.vip_jackknife(Centre::Full).unwrap(),
    ] {
        assert!(j.se.as_slice().iter().all(|v| v.is_finite() && *v >= 0.0));
    }
    // Segment loadings are sign-aligned with the full model. The first
    // component is stable; the second (y depends on one factor only) fits
    // noise and may vary a lot, which the jack-knife reports.
    for l in &p.segment_models.as_ref().unwrap().loadings {
        for a in 0..2 {
            assert!(l.col(a).iter().zip(p.loadings.col(a)).map(|(u, v)| u * v).sum::<f64>() > 0.0);
        }
    }
    let lj = p.loading_jackknife(Centre::Full).unwrap();
    let top = p.loadings.col(0).iter().fold(0.0f64, |a, b| a.max(b.abs()));
    assert!(lj.se.col(0).iter().all(|s| *s < 0.25 * top), "first-component loadings unstable");
    // Without cross-validation there is no jack-knife.
    let nc = Pls::fit(&x, &ym, &PlsOptions { n_components: Some(2), folds: None, ..Default::default() }).unwrap();
    assert!(nc.coefficient_jackknife(Centre::Full).is_err());
}
