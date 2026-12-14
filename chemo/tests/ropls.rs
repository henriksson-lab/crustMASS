//! Numerical comparison with R ropls 1.44 (Bioconductor).
//!
//! Fixtures in `tests/data` are produced by `tests/ropls/gen_fixtures.R` from
//! synthetic data, and by `tests/ropls/gen_sacurine.R` from the real sacurine
//! urine LC-MS dataset (183 x 109; MetaboLights MTBLS404, CC0), which also
//! carries Hotelling T2 and DModX computed in R from ropls' model. ropls rounds R2X, R2Y and Q2 in its model tables to three
//! decimals, so those are compared to within 5e-4; scores, loadings and
//! weights are compared to 1e-6 (relative to the column norm), up to a sign
//! per component.

use chemo::diagnostics::LatentModel;
use chemo::preprocess::LogTransform;
use chemo::{Folds, Mat, MissingScores, Opls, OplsOptions, Pca, PcaOptions, Pls, PlsOptions, Scaling};
use serde_json::Value;

const ROUND_TOL: f64 = 5.0001e-4;
const TOL: f64 = 1e-6;
/// ropls stops its multi-response NIPALS iterations early, so its Y scores
/// carry ~1e-6 relative error.
const U_TOL: f64 = 1e-5;

fn load(name: &str) -> Value {
    let path = format!("{}/tests/data/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

/// jsonlite writes a matrix as an array of rows, and a scalar or length-one
/// vector unboxed.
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
        Value::Null => vec![],
        x => vec![num(x)],
    }
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect()
}

fn scaling(fx: &Value) -> Scaling {
    match fx["params"]["scaleC"].as_str() {
        Some("none") => Scaling::None,
        Some("center") => Scaling::Center,
        Some("pareto") => Scaling::Pareto,
        _ => Scaling::UnitVariance,
    }
}

fn x_of(fx: &Value) -> Mat {
    // Real-data fixtures refer to a shared data file.
    let x = match &fx["x"] {
        Value::String(file) => mat(&load(file)["x"]),
        v => mat(v),
    };
    if fx["params"]["log10L"].as_bool() == Some(true) {
        LogTransform::log10().apply(&x).unwrap()
    } else {
        x
    }
}

fn close_vec(what: &str, ours: &[f64], theirs: &[f64], tol: f64) {
    assert_eq!(ours.len(), theirs.len(), "{what}: length {} vs {}", ours.len(), theirs.len());
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!((a - b).abs() <= tol * b.abs().max(1.0), "{what}[{i}]: ours {a} ropls {b}");
    }
}

fn close_abs(what: &str, ours: &[f64], theirs: &[f64], tol: f64) {
    assert_eq!(ours.len(), theirs.len(), "{what}: length {} vs {}", ours.len(), theirs.len());
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!((a - b).abs() <= tol, "{what}[{i}]: ours {a} ropls {b}");
    }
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

/// ropls reports RMSEE to three significant digits.
fn close_signif(what: &str, ours: f64, theirs: f64) {
    let half_unit = 0.5 * 10f64.powf(theirs.abs().log10().floor() - 2.0);
    assert!((ours - theirs).abs() <= half_unit * 1.0001, "{what}: ours {ours} ropls {theirs}");
}

/// Class labels and, for an R factor, the class order.
fn classes_of(fx: &Value) -> Option<Vec<String>> {
    fx["levels"].as_array().map(|_| strings(&fx["levels"]))
}

fn check_scaler(fx: &Value, s: &chemo::ColumnScaler) {
    close_vec("xMean", &s.mean, &vec(&fx["xMean"]), 1e-10);
    close_vec("xSd", &s.scale, &vec(&fx["xSd"]), 1e-10);
}

/// Hotelling T2, DModX and their 95% limits, where the fixture has them.
fn check_diagnostics<M: LatentModel>(fx: &Value, m: &M) {
    if fx["t2"].is_null() {
        return;
    }
    close_vec("T2", &m.hotelling_t2(), &vec(&fx["t2"]), TOL);
    close_vec("DModX", &m.dmodx(), &vec(&fx["dmodx"]), TOL);
    close_vec("T2 limit", &[m.t2_limit(0.05)], &[num(&fx["t2Limit"])], 1e-9);
    close_vec("DModX limit", &[m.dmodx_limit(0.05)], &[num(&fx["dmodxLimit"])], 1e-9);
}

fn run_pca(name: &str) -> Pca {
    let fx = load(name);
    let x = x_of(&fx);
    let a = fx["params"]["predI"].as_u64().map(|v| v as usize);
    let m = Pca::fit(
        &x,
        &PcaOptions {
            n_components: a,
            scaling: scaling(&fx),
            // ropls PCA treats missing entries as zero when computing scores
            // (its PLS and OPLS rescale, our default).
            missing: MissingScores::Zero,
            ..Default::default()
        },
    )
    .unwrap();
    check_scaler(&fx, &m.scaler);
    close_cols("scores", &m.scores, &mat(&fx["scores"]), TOL);
    close_cols("loadings", &m.loadings, &mat(&fx["loadings"]), TOL);
    close_vec("pcaVar", &m.variance, &vec(&fx["pcaVar"]), TOL);
    // With missing values, ropls PCA reports t't p'p / SS(X), which also
    // counts the model at the missing entries; we sum over observed entries.
    let r2x: Vec<f64> = if x.has_missing() {
        m.variance.iter().map(|v| v * (x.nrows() - 1) as f64 / m.ss_x).collect()
    } else {
        m.r2x.clone()
    };
    close_abs("R2X", &r2x, &vec(&fx["modelDF"]["R2X"]), ROUND_TOL);
    // Projection of the training data reproduces the scores.
    close_cols("transform", &m.transform(&x).unwrap(), &m.scores, 1e-9);
    check_diagnostics(&fx, &m);
    m
}

#[test]
fn pca_uv() {
    run_pca("pca_svd");
}
#[test]
fn pca_pareto() {
    run_pca("pca_pareto");
}
#[test]
fn pca_center() {
    run_pca("pca_center");
}
#[test]
fn pca_log10() {
    run_pca("pca_log10");
}
#[test]
fn pca_missing() {
    run_pca("pca_na");
}

fn y_of(fx: &Value) -> (Mat, Option<Vec<String>>) {
    match &fx["y"] {
        Value::Array(a) if a[0].is_string() => {
            let labels = strings(&fx["y"]);
            (Mat::zeros(0, 0), Some(labels))
        }
        v => {
            let m = mat(v);
            // A vector comes back as a single row from `mat`.
            if m.nrows() == 1 {
                (Mat::from_column(&vec(v)), None)
            } else {
                (m, None)
            }
        }
    }
}

fn run_pls(name: &str) -> Pls {
    let fx = load(name);
    let x = x_of(&fx);
    let opts = PlsOptions {
        n_components: fx["params"]["predI"].as_u64().map(|v| v as usize),
        scaling: scaling(&fx),
        y_scaling: scaling(&fx),
        folds: Some(Folds::Interleaved(7)),
        ..Default::default()
    };
    let (y, labels) = y_of(&fx);
    let m = match (&labels, classes_of(&fx)) {
        (Some(l), Some(c)) => Pls::fit_da_ordered(&x, l, &c, &opts).unwrap(),
        (Some(l), None) => Pls::fit_da(&x, l, &opts).unwrap(),
        (None, _) => Pls::fit(&x, &y, &opts).unwrap(),
    };
    let mdf = &fx["modelDF"];
    assert_eq!(m.n_components(), vec(&mdf["R2X"]).len(), "number of components");
    check_scaler(&fx, &m.x_scaler);
    close_vec("yMean", &m.y_scaler.mean, &vec(&fx["yMean"]), 1e-10);
    close_vec("ySd", &m.y_scaler.scale, &vec(&fx["ySd"]), 1e-10);
    close_cols("scores", &m.scores, &mat(&fx["scores"]), TOL);
    close_cols("loadings", &m.loadings, &mat(&fx["loadings"]), TOL);
    close_cols("weights", &m.weights, &mat(&fx["weights"]), TOL);
    close_cols("weightStar", &m.weights_star, &mat(&fx["weightStar"]), TOL);
    // ropls gives u = F c / (c'c) for several responses, as we do, but the
    // deflated y itself (u c) for a single response.
    let mut u = m.y_scores.clone();
    if m.y_weights.nrows() == 1 {
        for a in 0..u.ncols() {
            let c = m.y_weights.get(0, a);
            u.col_mut(a).iter_mut().for_each(|v| *v *= c);
        }
    }
    close_cols("u", &u, &mat(&fx["u"]), U_TOL);
    close_cols("c", &m.y_weights, &mat(&fx["c"]), TOL);
    close_abs("R2X", &m.r2x, &vec(&mdf["R2X"]), ROUND_TOL);
    close_abs("R2Y", &m.r2y, &vec(&mdf["R2Y"]), ROUND_TOL);
    close_abs("Q2", &m.q2, &vec(&mdf["Q2"]), ROUND_TOL);
    close_abs("Q2cum", &m.q2_cum, &vec(&mdf["Q2cum"]), ROUND_TOL);
    close_vec("VIP", &m.vip, &vec(&fx["vip"]), TOL);
    if labels.is_none() {
        // ropls pools RMSEE over the responses.
        let r = m.rmsee(&y).unwrap();
        let pooled = (r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64).sqrt();
        close_signif("RMSEE", pooled, num(&fx["summary"]["RMSEE"]));
        close_cols("fitted", &m.fitted().unwrap(), &mat(&fx["yPredTrain"]), TOL);
    }
    close_cols("transform", &m.transform(&x).unwrap(), &m.scores, 1e-9);
    check_diagnostics(&fx, &m);
    m
}

#[test]
fn pls_single() {
    run_pls("pls_1");
}
#[test]
fn pls_autofit() {
    run_pls("pls_auto");
}
#[test]
fn pls_multi_response() {
    run_pls("pls_multi");
}
#[test]
fn pls_missing() {
    run_pls("pls_na");
}
#[test]
fn plsda() {
    run_pls("plsda");
}

fn run_opls(name: &str) -> Opls {
    let fx = load(name);
    let x = x_of(&fx);
    let ortho = fx["params"]["orthoI"].as_u64().map(|v| v as usize);
    let opts = OplsOptions {
        n_ortho: ortho,
        scaling: scaling(&fx),
        y_scaling: scaling(&fx),
        folds: Some(Folds::Interleaved(7)),
        ..Default::default()
    };
    let (y, labels) = y_of(&fx);
    let m = match (&labels, classes_of(&fx)) {
        (Some(l), Some(c)) => Opls::fit_da_ordered(&x, l, &c, &opts).unwrap(),
        (Some(l), None) => Opls::fit_da(&x, l, &opts).unwrap(),
        (None, _) => Opls::fit(&x, y.col(0), &opts).unwrap(),
    };
    let mdf = &fx["modelDF"];
    let r2x = vec(&mdf["R2X"]);
    assert_eq!(m.n_ortho(), num(&fx["summary"]["ort"]) as usize, "number of orthogonal components");
    check_scaler(&fx, &m.x_scaler);
    close_cols("scores", &Mat::from_column(&m.scores), &mat(&fx["scores"]), TOL);
    close_cols("loadings", &Mat::from_column(&m.loadings), &mat(&fx["loadings"]), TOL);
    close_cols("weights", &Mat::from_column(&m.weights), &mat(&fx["weights"]), TOL);
    close_cols("orthoScores", &m.ortho_scores, &mat(&fx["orthoScores"]), TOL);
    close_cols("orthoLoadings", &m.ortho_loadings, &mat(&fx["orthoLoadings"]), TOL);
    close_cols("orthoWeights", &m.ortho_weights, &mat(&fx["orthoWeights"]), TOL);
    close_cols("u", &Mat::from_column(&m.y_scores), &mat(&fx["u"]), TOL);
    close_vec("c", &[m.y_weight.abs()], &[mat(&fx["c"]).get(0, 0).abs()], TOL);
    close_abs("R2X pred", &[m.r2x_pred], &r2x[..1], ROUND_TOL);
    close_abs("R2X ortho", &m.r2x_ortho, &r2x[1..1 + m.n_ortho()], ROUND_TOL);
    close_vec("VIP pred", &m.vip_pred, &vec(&fx["vip"]), TOL);
    close_vec("VIP ortho", &m.vip_ortho, &vec(&fx["orthoVip"]), TOL);
    let s = &fx["summary"];
    close_abs("R2X(cum)", &[m.r2x_total()], &[num(&s["R2X(cum)"])], ROUND_TOL);
    close_abs("R2Y(cum)", &[m.r2y], &[num(&s["R2Y(cum)"])], ROUND_TOL);
    close_abs("Q2(cum)", &[m.q2.unwrap()], &[num(&s["Q2(cum)"])], ROUND_TOL);
    if labels.is_none() {
        close_signif("RMSEE", m.rmsee(y.col(0)).unwrap(), num(&s["RMSEE"]));
        close_vec("fitted", &m.fitted(), mat(&fx["yPredTrain"]).col(0), TOL);
        close_vec("predict", &m.predict(&x).unwrap(), &m.fitted(), 1e-9);
    }
    check_diagnostics(&fx, &m);
    m
}

#[test]
fn opls_two_ortho() {
    run_opls("opls_2");
}
#[test]
fn opls_autofit() {
    run_opls("opls_auto");
}
#[test]
fn oplsda_one_ortho() {
    run_opls("oplsda_1");
}
#[test]
fn oplsda_autofit() {
    run_opls("oplsda_auto");
}
#[test]
fn opls_pareto() {
    run_opls("opls_pareto");
}
#[test]
fn opls_missing() {
    run_opls("opls_na");
}

// Real data: sacurine.

#[test]
fn sacurine_pca() {
    run_pca("sacurine_pca");
}
#[test]
fn sacurine_pca_pareto() {
    run_pca("sacurine_pca_pareto");
}
#[test]
fn sacurine_plsda() {
    run_pls("sacurine_plsda");
}
#[test]
fn sacurine_oplsda() {
    run_opls("sacurine_oplsda");
}
#[test]
fn sacurine_pls_age() {
    run_pls("sacurine_pls_age");
}
#[test]
fn sacurine_opls_age() {
    run_opls("sacurine_opls_age");
}
#[test]
fn sacurine_pls_age_bmi() {
    run_pls("sacurine_pls_age_bmi");
}

/// ropls builds no OPLS model for age on the first 20 metabolites: the first
/// orthogonal component raises Q2 by only 0.005 (< 0.01).
#[test]
fn sacurine_opls_no_orthogonal_component() {
    let d = load("sacurine_x");
    let x = mat(&d["x"]);
    let cols: Vec<usize> = (0..20).collect();
    let x20 = x.select_cols(&cols);
    let r = Opls::fit(&x20, &vec(&d["age"]), &OplsOptions::default());
    assert_eq!(r.unwrap_err(), chemo::ChemoError::NoSignificantComponent);
    // With all metabolites, one orthogonal component (as in sacurine_opls_age).
    assert_eq!(Opls::fit(&x, &vec(&d["age"]), &OplsOptions::default()).unwrap().n_ortho(), 1);
}
