//! R bindings for massrust-chemo.
//!
//! The R side turns formulas, data frames and factors into plain matrices,
//! label vectors and a named list of options; everything else happens here.
//! A fitted model travels to R as a JSON string (see [`Saved`]), so R objects
//! survive `saveRDS` and models can be exchanged with Rust programs.

use std::collections::HashMap;

use chemo::consensus::{ConsensusOpls, ConsensusOptions, ConsensusWeight};
use chemo::importance::Importance;
use chemo::jackknife::Centre;
use chemo::multiblock::BlockWeight;
use chemo::multilevel::{self, Subjects};
use chemo::o2pls::O2plsAlgorithm;
use chemo::pls::dummy_y_ordered;
use chemo::validation::{CvAnova, PermutationTest};
use chemo::{
    ChemoError, Folds, LatentModel, Mat, MbPls, MissingScores, O2pls, O2plsOptions, Opls, OplsOptions, Pca, PcaOptions,
    Pls, PlsOptions, Scaling,
};
use extendr_api::prelude::*;
use serde::{Deserialize, Serialize};

type R<T> = extendr_api::Result<T>;

/// Version of the saved-model format. Format 1 kept the fit options next
/// to the model; from format 2 the models hold them.
const FORMAT: u32 = 2;

fn err(e: ChemoError) -> Error {
    Error::Other(e.to_string())
}

fn other(s: impl Into<String>) -> Error {
    Error::Other(s.into())
}

// ---------------------------------------------------------------------------
// Conversions

/// A numeric R matrix (NA becomes NaN, which chemo treats as missing).
fn mat_in(x: Robj) -> R<Mat> {
    let m = RMatrix::<f64>::try_from(x).map_err(|_| other("expected a numeric (double) matrix"))?;
    Mat::from_col_major(m.nrows(), m.ncols(), m.data().to_vec()).map_err(err)
}

fn mat_out(m: &Mat) -> Robj {
    RMatrix::new_matrix(m.nrows(), m.ncols(), |i, j| m.get(i, j)).into()
}

fn mats_out(ms: &[Mat]) -> Robj {
    List::from_values(ms.iter().map(mat_out)).into()
}

fn vec_out(v: &[f64]) -> Robj {
    v.to_vec().into()
}

fn usize_out(v: &[usize]) -> Robj {
    v.iter().map(|&x| x as f64).collect::<Vec<f64>>().into()
}

fn opt_f64(v: Option<f64>) -> Robj {
    v.map_or_else(|| ().into(), |x| x.into())
}

fn opt_mat(m: Option<&Mat>) -> Robj {
    m.map_or_else(|| ().into(), mat_out)
}

fn opt_strings(v: Option<Vec<String>>) -> Robj {
    v.map_or_else(|| ().into(), |s| s.into())
}

/// Named list builder.
#[derive(Default)]
struct Out(Vec<(String, Robj)>);

impl Out {
    fn put(&mut self, k: &str, v: impl Into<Robj>) -> &mut Self {
        self.0.push((k.to_string(), v.into()));
        self
    }
    fn done(self) -> R<Robj> {
        let (n, v): (Vec<String>, Vec<Robj>) = self.0.into_iter().unzip();
        Ok(List::from_names_and_values(n, v)?.into())
    }
}

/// Options passed from R as a named list.
struct Opts(HashMap<String, Robj>);

impl Opts {
    fn new(l: List) -> Self {
        Opts(l.iter().map(|(k, v)| (k.to_string(), v)).collect())
    }
    fn get(&self, k: &str) -> Option<&Robj> {
        self.0.get(k).filter(|r| !r.is_null())
    }
    /// A non-negative count, or `None` for NULL / NA / negative.
    fn count(&self, k: &str) -> Option<usize> {
        let v = self.get(k)?;
        let x = v.as_integer().map(|i| i as f64).or_else(|| v.as_real())?;
        (x.is_finite() && x >= 0.0).then_some(x as usize)
    }
    fn real(&self, k: &str, default: f64) -> f64 {
        self.get(k).and_then(|v| v.as_real().or_else(|| v.as_integer().map(f64::from))).unwrap_or(default)
    }
    fn str(&self, k: &str) -> Option<&str> {
        self.get(k).and_then(|v| v.as_str())
    }
    fn scaling(&self, k: &str, default: Scaling) -> R<Scaling> {
        self.str(k).map_or(Ok(default), scaling)
    }
    /// `folds`: NULL or 0 for none, one number `k` for `k` interleaved
    /// segments, or one 1-based segment per observation.
    fn folds(&self) -> R<Option<Folds>> {
        let Some(v) = self.get("folds") else { return Ok(None) };
        let f: Vec<f64> = match (v.as_integer_slice(), v.as_real_slice()) {
            (Some(i), _) => i.iter().map(|&x| x as f64).collect(),
            (_, Some(r)) => r.to_vec(),
            _ => return Err(other("folds must be numeric")),
        };
        match f.len() {
            0 => Ok(None),
            1 if f[0] == 0.0 => Ok(None),
            1 if f[0] >= 2.0 => Ok(Some(Folds::Interleaved(f[0] as usize))),
            1 => Err(other("the number of cross-validation segments must be at least 2")),
            _ => {
                if f.iter().any(|&x| x.is_nan() || x < 1.0) {
                    return Err(other("custom segments are numbered from 1"));
                }
                Ok(Some(Folds::Custom(f.iter().map(|&x| x as usize - 1).collect())))
            }
        }
    }
    fn missing(&self) -> R<MissingScores> {
        match self.str("missing").unwrap_or("rescale") {
            "rescale" => Ok(MissingScores::Rescale),
            "zero" => Ok(MissingScores::Zero),
            s => Err(other(format!("unknown missing-value method {s:?}"))),
        }
    }
    fn pca(&self) -> R<PcaOptions> {
        let d = PcaOptions::default();
        Ok(PcaOptions {
            n_components: self.count("ncomp"),
            scaling: self.scaling("scaling", d.scaling)?,
            folds: self.folds()?,
            column_groups: self.count("column_groups").unwrap_or(d.column_groups),
            min_q2: self.real("min_q2", d.min_q2),
            tol: self.real("tol", d.tol),
            max_iter: self.count("max_iter").unwrap_or(d.max_iter),
            missing: self.missing()?,
        })
    }
    fn pls(&self) -> R<PlsOptions> {
        let d = PlsOptions::default();
        Ok(PlsOptions {
            n_components: self.count("ncomp"),
            scaling: self.scaling("scaling", d.scaling)?,
            y_scaling: self.scaling("y_scaling", d.y_scaling)?,
            folds: self.folds()?,
            tol: self.real("tol", d.tol),
            max_iter: self.count("max_iter").unwrap_or(d.max_iter),
            missing: self.missing()?,
        })
    }
    fn opls(&self) -> R<OplsOptions> {
        let d = OplsOptions::default();
        Ok(OplsOptions {
            n_ortho: self.count("ortho"),
            n_pred: self.count("pred"),
            scaling: self.scaling("scaling", d.scaling)?,
            y_scaling: self.scaling("y_scaling", d.y_scaling)?,
            folds: self.folds()?,
            tol: self.real("tol", d.tol),
            max_iter: self.count("max_iter").unwrap_or(d.max_iter),
            missing: self.missing()?,
        })
    }
    fn o2pls(&self) -> R<O2plsOptions> {
        let d = O2plsOptions::default();
        Ok(O2plsOptions {
            algorithm: match self.str("algorithm").unwrap_or("simultaneous") {
                "simultaneous" => O2plsAlgorithm::Simultaneous,
                "sequential" => O2plsAlgorithm::Sequential,
                s => return Err(other(format!("unknown O2PLS algorithm {s:?}"))),
            },
            n_joint: self.count("joint").unwrap_or(d.n_joint),
            n_x_ortho: self.count("x_ortho").unwrap_or(d.n_x_ortho),
            n_y_ortho: self.count("y_ortho").unwrap_or(d.n_y_ortho),
            x_scaling: self.scaling("scaling", d.x_scaling)?,
            y_scaling: self.scaling("y_scaling", d.y_scaling)?,
            folds: self.folds()?,
        })
    }
}

fn scaling(s: &str) -> R<Scaling> {
    Ok(match s {
        "none" => Scaling::None,
        "center" | "centre" => Scaling::Center,
        "pareto" => Scaling::Pareto,
        "uv" | "standard" => Scaling::UnitVariance,
        "uv_uncentred" | "uv_uncentered" => Scaling::UnitVarianceUncentred,
        "pareto_uncentred" | "pareto_uncentered" => Scaling::ParetoUncentred,
        _ => return Err(other(format!("unknown scaling {s:?}"))),
    })
}

fn scaling_name(s: Scaling) -> &'static str {
    match s {
        Scaling::None => "none",
        Scaling::Center => "center",
        Scaling::Pareto => "pareto",
        Scaling::UnitVariance => "uv",
        Scaling::UnitVarianceUncentred => "uv_uncentred",
        Scaling::ParetoUncentred => "pareto_uncentred",
    }
}

fn block_weight(s: &str) -> R<BlockWeight> {
    Ok(match s {
        "none" => BlockWeight::None,
        "sqrt_variables" => BlockWeight::SqrtVariables,
        "total_variance" => BlockWeight::TotalVariance,
        _ => return Err(other(format!("unknown block weighting {s:?}"))),
    })
}

/// Split concatenated columns into blocks of the given widths.
fn split_blocks(x: &Mat, widths: &[i32]) -> R<Vec<Mat>> {
    let mut out = vec![];
    let mut start = 0usize;
    for &w in widths {
        let w = usize::try_from(w).map_err(|_| other("negative block width"))?;
        if start + w > x.ncols() {
            return Err(other("block widths exceed the number of columns"));
        }
        out.push(x.select_cols(&(start..start + w).collect::<Vec<_>>()));
        start += w;
    }
    if start != x.ncols() {
        return Err(other("block widths do not add up to the number of columns"));
    }
    Ok(out)
}

/// 1-based group indices from R to 0-based.
fn groups_in(g: &[i32]) -> R<Option<Vec<usize>>> {
    if g.is_empty() {
        return Ok(None);
    }
    g.iter()
        .map(|&v| if v >= 1 { Ok(v as usize - 1) } else { Err(other("groups are numbered from 1")) })
        .collect::<R<Vec<_>>>()
        .map(Some)
}

// ---------------------------------------------------------------------------
// Saved models

#[derive(Serialize, Deserialize)]
enum Model {
    Pca(Pca),
    Pls(Pls),
    Opls(Opls),
    O2pls(O2pls),
    MbPls(MbPls),
    Consensus(ConsensusOpls),
}

/// The options of a format-1 model (read only, to fill in the model's own).
#[derive(Serialize, Deserialize)]
enum Options {
    Pca(PcaOptions),
    Pls(PlsOptions),
    Opls(OplsOptions),
    O2pls(O2plsOptions),
}

/// What R keeps of a fitted model.
#[derive(Serialize, Deserialize)]
struct Saved {
    format: u32,
    /// The kind of fit: "pca", "pls", "plsda", "opls", "oplsda", "ep",
    /// "multilevel-plsda", "multilevel-oplsda", "o2pls", "mbpls".
    kind: String,
    model: Model,
    /// The response the model was fitted to (dummy matrix for DA, ones for
    /// OPLS-EP), for RMSEE and CV-ANOVA.
    y: Option<Mat>,
    /// Subject names of a multilevel model.
    subjects: Option<Vec<String>>,
    #[serde(default, skip_serializing)]
    options: Option<Options>,
}

impl Saved {
    fn new(kind: &str, model: Model, y: Option<Mat>) -> Saved {
        Saved { format: FORMAT, kind: kind.into(), model, y, subjects: None, options: None }
    }
    fn json(&self) -> R<String> {
        serde_json::to_string(self).map_err(|e| other(format!("serialising the model: {e}")))
    }
    fn parse(json: &str) -> R<Saved> {
        let mut s: Saved = serde_json::from_str(json).map_err(|e| other(format!("reading the model: {e}")))?;
        if s.format > FORMAT {
            return Err(other(format!("model format {} is newer than this package ({FORMAT})", s.format)));
        }
        match (s.options.take(), &mut s.model) {
            (Some(Options::Pca(o)), Model::Pca(m)) => m.options = o,
            (Some(Options::Pls(o)), Model::Pls(m)) => m.options = o,
            (Some(Options::Pls(o)), Model::MbPls(m)) => m.model.options = o,
            (Some(Options::Opls(o)), Model::Opls(m)) => m.options = o,
            _ => {}
        }
        Ok(s)
    }
}

fn diagnostics<M: LatentModel>(o: &mut Out, m: &M, alpha: f64) {
    o.put("t2", vec_out(&m.hotelling_t2()))
        .put("t2_limit", m.t2_limit(alpha))
        .put("dmodx", vec_out(&m.dmodx()))
        .put("dmodx_limit", m.dmodx_limit(alpha))
        .put("r2_per_variable", vec_out(&m.r2_per_variable()));
}

fn scaler_out(o: &mut Out, prefix: &str, s: &chemo::ColumnScaler) {
    o.put(&format!("{prefix}scaling"), scaling_name(s.scaling))
        .put(&format!("{prefix}mean"), vec_out(&s.mean))
        .put(&format!("{prefix}scale"), vec_out(&s.scale));
}

fn cv_anova_out(v: &[CvAnova]) -> Robj {
    let col = |f: fn(&CvAnova) -> f64| vec_out(&v.iter().map(f).collect::<Vec<_>>());
    let mut o = Out::default();
    o.put("ss_total", col(|c| c.ss_total))
        .put("df_total", col(|c| c.df_total))
        .put("ss_regression", col(|c| c.ss_regression))
        .put("df_regression", col(|c| c.df_regression))
        .put("ss_residual", col(|c| c.ss_residual))
        .put("df_residual", col(|c| c.df_residual))
        .put("f", col(|c| c.f))
        .put("p", col(|c| c.p));
    o.done().unwrap_or_else(|_| ().into())
}

fn describe_pca(o: &mut Out, m: &Pca, alpha: f64) {
    scaler_out(o, "x_", &m.scaler);
    o.put("scores", mat_out(&m.scores))
        .put("loadings", mat_out(&m.loadings))
        .put("variance", vec_out(&m.variance))
        .put("r2x", vec_out(&m.r2x))
        .put("r2x_cum", vec_out(&m.r2x_cum))
        .put("q2", vec_out(&m.q2))
        .put("q2_cum", vec_out(&m.q2_cum))
        .put("iterations", usize_out(&m.iterations));
    diagnostics(o, m, alpha);
}

fn describe_pls(o: &mut Out, m: &Pls, y: Option<&Mat>, alpha: f64) -> R<()> {
    scaler_out(o, "x_", &m.x_scaler);
    scaler_out(o, "y_", &m.y_scaler);
    let (b0, b) = m.coefficients_original();
    o.put("scores", mat_out(&m.scores))
        .put("loadings", mat_out(&m.loadings))
        .put("weights", mat_out(&m.weights))
        .put("weights_star", mat_out(&m.weights_star))
        .put("y_weights", mat_out(&m.y_weights))
        .put("y_scores", mat_out(&m.y_scores))
        .put("coefficients", mat_out(&m.coefficients))
        .put("intercept", vec_out(&b0))
        .put("coefficients_original", mat_out(&b))
        .put("r2x", vec_out(&m.r2x))
        .put("r2x_cum", vec_out(&m.r2x_cum))
        .put("r2y", vec_out(&m.r2y))
        .put("r2y_cum", vec_out(&m.r2y_cum))
        .put("q2", vec_out(&m.q2))
        .put("q2_cum", vec_out(&m.q2_cum))
        .put("vip", vec_out(&m.vip))
        .put("iterations", usize_out(&m.iterations))
        .put("fitted", mat_out(&m.fitted()))
        .put("cv_predictions", opt_mat(m.cv_predictions.as_ref()))
        .put("classes", opt_strings(m.classes.clone()))
        .put("response_classes", opt_strings(m.response_classes().map(<[String]>::to_vec)))
        .put("cv_classes", opt_strings(m.cv_classes()))
        .put("jackknife_available", m.segment_models.is_some());
    if let Some(y) = y {
        o.put("rmsee", vec_out(&m.rmsee(y).map_err(err)?))
            .put("rmsecv", m.rmsecv(y).map_or_else(|| ().into(), |v| vec_out(&v)))
            .put("cv_anova", m.cv_anova(y).map_or_else(|_| ().into(), |v| cv_anova_out(&v)));
    }
    diagnostics(o, m, alpha);
    Ok(())
}

fn describe_opls(o: &mut Out, m: &Opls, y: Option<&Mat>, alpha: f64) -> R<()> {
    scaler_out(o, "x_", &m.x_scaler);
    scaler_out(o, "y_", &m.y_scaler);
    let (b0, b) = m.coefficients_original();
    let (pcov, pcorr) = m.s_plot();
    o.put("scores", mat_out(&m.scores))
        .put("loadings", mat_out(&m.loadings))
        .put("weights", mat_out(&m.weights))
        .put("y_weights", mat_out(&m.y_weights))
        .put("y_scores", mat_out(&m.y_scores))
        .put("ortho_scores", mat_out(&m.ortho_scores))
        .put("ortho_loadings", mat_out(&m.ortho_loadings))
        .put("ortho_weights", mat_out(&m.ortho_weights))
        .put("n_pred", m.n_pred() as f64)
        .put("n_ortho", m.n_ortho() as f64)
        .put("r2x_pred", vec_out(&m.r2x_pred))
        .put("r2x_ortho", vec_out(&m.r2x_ortho))
        .put("r2x_total", m.r2x_total())
        .put("r2y", m.r2y)
        .put("q2", opt_f64(m.q2))
        .put("q2_by_ortho", vec_out(&m.q2_by_ortho))
        .put("vip_pred", vec_out(&m.vip_pred))
        .put("vip_ortho", vec_out(&m.vip_ortho))
        .put("coefficients", mat_out(&m.coefficients()))
        .put("intercept", vec_out(&b0))
        .put("coefficients_original", mat_out(&b))
        .put("p_cov", mat_out(&pcov))
        .put("p_corr", mat_out(&pcorr))
        .put("fitted", mat_out(&m.fitted()))
        .put("cv_predictions", opt_mat(m.cv_predictions.as_ref()))
        .put("classes", opt_strings(m.classes.clone()))
        .put("response_classes", opt_strings(m.response_classes().map(<[String]>::to_vec)))
        .put("cv_classes", opt_strings(m.cv_classes()))
        .put("jackknife_available", m.segment_models.is_some());
    if let Some(y) = y {
        o.put("rmsee", vec_out(&m.rmsee(y).map_err(err)?))
            .put("rmsecv", m.rmsecv(y).map_or_else(|| ().into(), |v| vec_out(&v)))
            .put("cv_anova", m.cv_anova(y).map_or_else(|_| ().into(), |v| cv_anova_out(&v)));
    }
    diagnostics(o, m, alpha);
    Ok(())
}

fn describe_o2pls(o: &mut Out, m: &O2pls) {
    scaler_out(o, "x_", &m.x_scaler);
    scaler_out(o, "y_", &m.y_scaler);
    o.put("x_weights", mat_out(&m.x_weights))
        .put("y_weights", mat_out(&m.y_weights))
        .put("x_scores", mat_out(&m.x_scores))
        .put("y_scores", mat_out(&m.y_scores))
        .put("x_ortho_weights", mat_out(&m.x_ortho_weights))
        .put("x_ortho_scores", mat_out(&m.x_ortho_scores))
        .put("x_ortho_loadings", mat_out(&m.x_ortho_loadings))
        .put("y_ortho_weights", mat_out(&m.y_ortho_weights))
        .put("y_ortho_scores", mat_out(&m.y_ortho_scores))
        .put("y_ortho_loadings", mat_out(&m.y_ortho_loadings))
        .put("b_t", mat_out(&m.b_t))
        .put("b_u", mat_out(&m.b_u))
        .put("r2x", m.r2x)
        .put("r2y", m.r2y)
        .put("r2x_joint", m.r2x_joint)
        .put("r2y_joint", m.r2y_joint)
        .put("r2x_ortho", m.r2x_ortho)
        .put("r2y_ortho", m.r2y_ortho)
        .put("r2x_hat", m.r2x_hat)
        .put("r2y_hat", m.r2y_hat)
        .put("q2x", opt_f64(m.q2x))
        .put("q2y", opt_f64(m.q2y));
}

/// All results of a saved model as a named list.
#[extendr]
fn describe(json: &str, alpha: f64) -> R<Robj> {
    let s = Saved::parse(json)?;
    let mut o = Out::default();
    o.put("kind", s.kind.as_str());
    match &s.model {
        Model::Pca(m) => describe_pca(&mut o, m, alpha),
        Model::Pls(m) => describe_pls(&mut o, m, s.y.as_ref(), alpha)?,
        Model::Opls(m) => describe_opls(&mut o, m, s.y.as_ref(), alpha)?,
        Model::O2pls(m) => describe_o2pls(&mut o, m),
        Model::MbPls(m) => {
            describe_pls(&mut o, &m.model, s.y.as_ref(), alpha)?;
            let b = &m.blocks;
            o.put("super_weights", mat_out(&b.super_weights))
                .put("block_weights", mats_out(&b.block_weights))
                .put("block_scores", mats_out(&b.block_scores))
                .put("block_scores_deflated", mats_out(&b.block_scores_deflated))
                .put("r2_block", mat_out(&b.r2_block))
                .put("block_importance", vec_out(&m.block_importance))
                .put("block_widths", usize_out(&m.ranges.iter().map(|(a, b)| b - a).collect::<Vec<_>>()));
        }
        Model::Consensus(m) => {
            describe_opls(&mut o, &m.model, s.y.as_ref(), alpha)?;
            o.put("rv", vec_out(&m.rv))
                .put("block_weights", vec_out(&m.weights))
                .put("kernel_norms", vec_out(&m.kernel_norms))
                .put("lambda", mat_out(&m.lambda))
                .put("contribution", mat_out(&m.contribution))
                .put("block_loadings", mats_out(&m.block_loadings))
                .put("block_widths", usize_out(&m.ranges.iter().map(|(a, b)| b - a).collect::<Vec<_>>()));
        }
    }
    if let Some(sub) = s.subjects {
        o.put("subjects", sub);
    }
    o.done()
}

// ---------------------------------------------------------------------------
// Fitting

#[extendr]
fn pca_fit(x: Robj, opts: List) -> R<String> {
    let x = mat_in(x)?;
    let o = Opts::new(opts).pca()?;
    let m = Pca::fit(&x, &o).map_err(err)?;
    Saved::new("pca", Model::Pca(m), None).json()
}

/// PLS or PLS-DA: `labels` (with `classes` giving the class order) for DA,
/// otherwise the numeric matrix `y`.
#[extendr]
fn pls_fit(x: Robj, y: Robj, labels: Vec<String>, classes: Vec<String>, opts: List) -> R<String> {
    let x = mat_in(x)?;
    let o = Opts::new(opts).pls()?;
    if labels.is_empty() {
        let y = mat_in(y)?;
        let m = Pls::fit(&x, &y, &o).map_err(err)?;
        Saved::new("pls", Model::Pls(m), Some(y)).json()
    } else {
        let (y, _) = dummy_y_ordered(&labels, &classes).map_err(err)?;
        let m = Pls::fit_da_ordered(&x, &labels, &classes, &o).map_err(err)?;
        Saved::new("plsda", Model::Pls(m), Some(y)).json()
    }
}

#[extendr]
fn opls_fit(x: Robj, y: Robj, labels: Vec<String>, classes: Vec<String>, opts: List) -> R<String> {
    let x = mat_in(x)?;
    let o = Opts::new(opts).opls()?;
    if labels.is_empty() {
        let y = mat_in(y)?;
        let m = Opls::fit_multi(&x, &y, &o).map_err(err)?;
        Saved::new("opls", Model::Opls(m), Some(y)).json()
    } else {
        let (y, _) = dummy_y_ordered(&labels, &classes).map_err(err)?;
        let m = Opls::fit_da_ordered(&x, &labels, &classes, &o).map_err(err)?;
        Saved::new("oplsda", Model::Opls(m), Some(y)).json()
    }
}

/// OPLS-EP on paired differences.
#[extendr]
fn opls_ep_fit(diff: Robj, opts: List) -> R<String> {
    let d = mat_in(diff)?;
    let o = Opts::new(opts).opls()?;
    let m = Opls::fit_ep(&d, &o).map_err(err)?;
    let ones = Mat::from_column(&vec![1.0; d.nrows()]);
    Saved::new("ep", Model::Opls(m), Some(ones)).json()
}

/// Multilevel PLS-DA (`method = "pls"`) or OPLS-DA (`"opls"`).
#[extendr]
fn multilevel_fit(method: &str, x: Robj, labels: Vec<String>, subjects: Vec<String>, opts: List) -> R<String> {
    let x = mat_in(x)?;
    let s = Subjects::new(&subjects).map_err(err)?;
    let o = Opts::new(opts);
    let mut saved = match method {
        "pls" => {
            let o = o.pls()?;
            let m = multilevel::fit_pls_da(&x, &labels, &s, &o).map_err(err)?;
            let y = dummy_y_ordered(&labels, m.classes.as_ref().unwrap()).map_err(err)?.0;
            Saved::new("multilevel-plsda", Model::Pls(m), Some(y))
        }
        "opls" => {
            let o = o.opls()?;
            let m = multilevel::fit_opls_da(&x, &labels, &s, &o).map_err(err)?;
            let y = dummy_y_ordered(&labels, m.classes.as_ref().unwrap()).map_err(err)?.0;
            Saved::new("multilevel-oplsda", Model::Opls(m), Some(y))
        }
        _ => return Err(other(format!("unknown multilevel method {method:?}"))),
    };
    saved.subjects = Some(s.names);
    saved.json()
}

#[extendr]
fn o2pls_fit(x: Robj, y: Robj, opts: List) -> R<String> {
    let (x, y) = (mat_in(x)?, mat_in(y)?);
    let o = Opts::new(opts).o2pls()?;
    let m = O2pls::fit(&x, &y, &o).map_err(err)?;
    Saved::new("o2pls", Model::O2pls(m), Some(y)).json()
}

/// Multiblock PLS on concatenated blocks of the given widths.
#[extendr]
fn mbpls_fit(x: Robj, widths: &[i32], y: Robj, weight: &str, opts: List) -> R<String> {
    let blocks = split_blocks(&mat_in(x)?, widths)?;
    let y = mat_in(y)?;
    let o = Opts::new(opts).pls()?;
    let m = MbPls::fit(&blocks, &y, block_weight(weight)?, &o).map_err(err)?;
    Saved::new("mbpls", Model::MbPls(m), Some(y)).json()
}

/// Consensus OPLS(-DA) on concatenated blocks of the given widths:
/// `labels` (with `classes` in order) for DA, otherwise the matrix `y`.
/// Options: those of OPLS, plus `weight` ("rv", "equal", or numeric block
/// weights) and `kernel_offset`.
#[extendr]
fn consensus_fit(
    x: Robj,
    widths: &[i32],
    y: Robj,
    labels: Vec<String>,
    classes: Vec<String>,
    opts: List,
) -> R<String> {
    let blocks = split_blocks(&mat_in(x)?, widths)?;
    let o = Opts::new(opts);
    let weight = match o.get("weight") {
        None => ConsensusWeight::Rv,
        Some(w) => match (w.as_str(), w.as_real_slice()) {
            (Some("rv"), _) => ConsensusWeight::Rv,
            (Some("equal"), _) => ConsensusWeight::Equal,
            (Some(s), _) => return Err(other(format!("unknown block weighting {s:?}"))),
            (None, Some(v)) => ConsensusWeight::Custom(v.to_vec()),
            _ => return Err(other("weight must be \"rv\", \"equal\" or numeric")),
        },
    };
    let c = ConsensusOptions { opls: o.opls()?, weight, kernel_offset: o.real("kernel_offset", 0.0) };
    if labels.is_empty() {
        let y = mat_in(y)?;
        let m = ConsensusOpls::fit(&blocks, &y, &c).map_err(err)?;
        Saved::new("consensus", Model::Consensus(m), Some(y)).json()
    } else {
        let (y, _) = dummy_y_ordered(&labels, &classes).map_err(err)?;
        let m = ConsensusOpls::fit_da_ordered(&blocks, &labels, &classes, &c).map_err(err)?;
        Saved::new("consensusda", Model::Consensus(m), Some(y)).json()
    }
}

// ---------------------------------------------------------------------------
// Prediction

fn projection_out<M: LatentModel>(o: &mut Out, m: &M, x: &Mat) -> R<()> {
    let p = m.project(x).map_err(err)?;
    o.put("t2", vec_out(&m.hotelling_t2_of(&p))).put("dmodx", vec_out(&m.dmodx_of(&p)));
    Ok(())
}

/// Predictions for new data. Multiblock models take the concatenated
/// blocks; multilevel models take the within-subject matrix
/// ([`within_subjects`]).
#[extendr]
fn predict_model(json: &str, x: Robj) -> R<Robj> {
    let s = Saved::parse(json)?;
    let x = mat_in(x)?;
    let mut o = Out::default();
    match &s.model {
        Model::Pca(m) => {
            o.put("scores", mat_out(&m.transform(&x).map_err(err)?));
            projection_out(&mut o, m, &x)?;
        }
        Model::Pls(m) => {
            o.put("y", mat_out(&m.predict(&x).map_err(err)?)).put("scores", mat_out(&m.transform(&x).map_err(err)?));
            if m.classes.is_some() {
                o.put("class", m.predict_class(&x).map_err(err)?);
            }
            projection_out(&mut o, m, &x)?;
        }
        Model::Opls(m) => {
            let (t, to) = m.transform(&x).map_err(err)?;
            o.put("y", mat_out(&m.predict(&x).map_err(err)?))
                .put("scores", mat_out(&t))
                .put("ortho_scores", mat_out(&to));
            if m.classes.is_some() {
                o.put("class", m.predict_class(&x).map_err(err)?);
            }
            projection_out(&mut o, m, &x)?;
        }
        Model::O2pls(m) => {
            o.put("y", mat_out(&m.predict_y(&x).map_err(err)?));
        }
        Model::MbPls(m) => {
            let blocks = split_blocks(&x, &widths_of(&m.ranges))?;
            o.put("y", mat_out(&m.predict(&blocks).map_err(err)?));
        }
        Model::Consensus(m) => {
            let blocks = split_blocks(&x, &widths_of(&m.ranges))?;
            let (t, to) = m.transform(&blocks).map_err(err)?;
            o.put("y", mat_out(&m.predict(&blocks).map_err(err)?))
                .put("scores", mat_out(&t))
                .put("ortho_scores", mat_out(&to));
            if m.model.classes.is_some() {
                o.put("class", m.predict_class(&blocks).map_err(err)?);
            }
            projection_out(&mut o, &m.model, &x)?;
        }
    }
    o.done()
}

fn widths_of(ranges: &[(usize, usize)]) -> Vec<i32> {
    ranges.iter().map(|(a, b)| (b - a) as i32).collect()
}

/// X predicted from Y by an O2PLS model.
#[extendr]
fn o2pls_predict_x(json: &str, y: Robj) -> R<Robj> {
    match Saved::parse(json)?.model {
        Model::O2pls(m) => Ok(mat_out(&m.predict_x(&mat_in(y)?).map_err(err)?)),
        _ => Err(other("not an O2PLS model")),
    }
}

/// The within-subject matrix (each subject's mean removed).
#[extendr]
fn within_subjects(x: Robj, subjects: Vec<String>) -> R<Robj> {
    let s = Subjects::new(&subjects).map_err(err)?;
    Ok(mat_out(&s.within(&mat_in(x)?).map_err(err)?))
}

/// Paired differences `after - before` from long data; returns the
/// difference matrix and the subject of each row.
#[extendr]
fn paired_differences_by(
    x: Robj,
    subjects: Vec<String>,
    conditions: Vec<String>,
    before: &str,
    after: &str,
) -> R<Robj> {
    let (d, names) =
        multilevel::paired_differences_by(&mat_in(x)?, &subjects, &conditions, before, after).map_err(err)?;
    let mut o = Out::default();
    o.put("diff", mat_out(&d)).put("subjects", names);
    o.done()
}

// ---------------------------------------------------------------------------
// Validation

fn perm_out(p: &PermutationTest) -> R<Robj> {
    let mut o = Out::default();
    o.put("r2y", p.r2y)
        .put("q2", p.q2)
        .put("perm_r2y", vec_out(&p.perm_r2y))
        .put("perm_q2", vec_out(&p.perm_q2))
        .put("similarity", vec_out(&p.similarity))
        .put("p_r2y", p.p_r2y)
        .put("p_q2", p.p_q2)
        .put("intercept_r2y", p.intercept_r2y)
        .put("intercept_q2", p.intercept_q2);
    o.done()
}

fn seed(s: f64) -> u64 {
    if s.is_finite() && s >= 0.0 {
        s as u64
    } else {
        0
    }
}

fn n_perm_in(n: i32) -> R<usize> {
    usize::try_from(n).map_err(|_| other("n_perm must be non-negative"))
}

/// Permutation test of the model `json`, refitted with its own options and
/// numbers of components: `y` (or `labels` for DA models) are the training
/// responses and 1-based `groups` restrict the permutations (empty for
/// none). Multiblock and consensus models take the concatenated blocks.
#[allow(clippy::too_many_arguments)]
#[extendr]
fn permutation_test(json: &str, x: Robj, y: Robj, labels: Vec<String>, groups: &[i32], n_perm: i32, seed_: f64) -> R<Robj> {
    let saved = Saved::parse(json)?;
    let x = mat_in(x)?;
    let g = groups_in(groups)?;
    let (n, sd) = (n_perm_in(n_perm)?, seed(seed_));
    let y_for = |classes: Option<&Vec<String>>| -> R<Mat> {
        match classes {
            Some(c) if !labels.is_empty() => Ok(dummy_y_ordered(&labels, c).map_err(err)?.0),
            Some(_) => Err(other("give the class labels")),
            None => mat_in(y.clone()),
        }
    };
    let p = match &saved.model {
        Model::Pls(m) => m.permutation_test(&x, &y_for(m.classes.as_ref())?, g.as_deref(), n, sd),
        Model::Opls(m) => m.permutation_test(&x, &y_for(m.classes.as_ref())?, g.as_deref(), n, sd),
        Model::MbPls(m) => m.model.permutation_test(&x, &y_for(None)?, g.as_deref(), n, sd),
        Model::Consensus(m) => {
            let blocks = split_blocks(&x, &widths_of(&m.ranges))?;
            m.permutation_test(&blocks, &y_for(m.model.classes.as_ref())?, g.as_deref(), n, sd)
        }
        _ => return Err(other("permutation tests need a PLS, OPLS or consensus OPLS model")),
    }
    .map_err(err)?;
    perm_out(&p)
}

/// Permutation test of multilevel PLS-DA / OPLS-DA (labels exchanged within
/// subjects).
#[extendr]
fn multilevel_permutation_test(
    json: &str,
    x: Robj,
    labels: Vec<String>,
    subjects: Vec<String>,
    n_perm: i32,
    seed_: f64,
) -> R<Robj> {
    let saved = Saved::parse(json)?;
    let s = Subjects::new(&subjects).map_err(err)?;
    let w = s.within(&mat_in(x)?).map_err(err)?;
    let (n, sd) = (n_perm_in(n_perm)?, seed(seed_));
    let classes = |c: Option<&Vec<String>>| c.cloned().ok_or_else(|| other("not a multilevel model"));
    let p = match &saved.model {
        Model::Pls(m) => {
            let y = dummy_y_ordered(&labels, &classes(m.classes.as_ref())?).map_err(err)?.0;
            m.permutation_test(&w, &y, Some(&s.index), n, sd)
        }
        Model::Opls(m) => {
            let y = dummy_y_ordered(&labels, &classes(m.classes.as_ref())?).map_err(err)?.0;
            m.permutation_test(&w, &y, Some(&s.index), n, sd)
        }
        _ => return Err(other("not a multilevel model")),
    }
    .map_err(err)?;
    perm_out(&p)
}

/// Sign-flip permutation test of OPLS-EP.
#[extendr]
fn ep_permutation_test(json: &str, diff: Robj, n_perm: i32, seed_: f64) -> R<Robj> {
    match Saved::parse(json)?.model {
        Model::Opls(m) => perm_out(&m.permutation_test_ep(&mat_in(diff)?, n_perm_in(n_perm)?, seed(seed_)).map_err(err)?),
        _ => Err(other("not an OPLS-EP model")),
    }
}

/// Selectivity ratio (`kind = "sr"`) or sMC (`"smc"`) of each variable for
/// response `response` (1-based) of a PLS, OPLS, multiblock or consensus
/// model; `x` is the training data (concatenated blocks).
#[extendr]
fn importance(json: &str, x: Robj, response: i32, kind: &str) -> R<Robj> {
    let s = Saved::parse(json)?;
    let x = mat_in(x)?;
    let r = usize::try_from(response - 1).map_err(|_| other("responses are numbered from 1"))?;
    let sr = match kind {
        "sr" => true,
        "smc" => false,
        _ => return Err(other(format!("unknown importance {kind:?}"))),
    };
    let pls = |m: &Pls| if sr { m.selectivity_ratio(&x, r) } else { m.smc(&x, r) };
    let opls = |m: &Opls| if sr { m.selectivity_ratio(&x, r) } else { m.smc(&x, r) };
    let i: Importance = match &s.model {
        Model::Pls(m) => pls(m),
        Model::MbPls(m) => pls(&m.model),
        Model::Opls(m) => opls(m),
        Model::Consensus(m) => opls(&m.model),
        _ => return Err(other("selectivity ratio and sMC need a PLS or OPLS model")),
    }
    .map_err(err)?;
    let mut o = Out::default();
    o.put("explained", vec_out(&i.explained))
        .put("residual", vec_out(&i.residual))
        .put("statistic", vec_out(&i.statistic))
        .put("p_value", vec_out(&i.p_value))
        .put("scores", vec_out(&i.scores));
    o.done()
}

/// Jack-knife standard errors and intervals of `what` ("coefficients",
/// "coefficients_original", "loadings" or "vip") of a cross-validated PLS
/// or OPLS model.
#[extendr]
fn jackknife(json: &str, what: &str, centre: &str, alpha: f64) -> R<Robj> {
    let s = Saved::parse(json)?;
    let c = match centre {
        "full" => Centre::Full,
        "mean" => Centre::Mean,
        _ => return Err(other(format!("unknown jack-knife centre {centre:?}"))),
    };
    let pls = |m: &Pls| match what {
        "coefficients" => m.coefficient_jackknife(c),
        "coefficients_original" => m.coefficient_jackknife_original(c),
        "loadings" => m.loading_jackknife(c),
        "vip" => m.vip_jackknife(c),
        _ => Err(ChemoError::Param(format!("unknown jack-knife quantity {what:?}"))),
    };
    let j = match &s.model {
        Model::Pls(m) => pls(m),
        Model::MbPls(m) => pls(&m.model),
        Model::Opls(m) | Model::Consensus(ConsensusOpls { model: m, .. }) => match what {
            "coefficients" => m.coefficient_jackknife(c),
            "coefficients_original" => m.coefficient_jackknife_original(c),
            "loadings" => m.loading_jackknife(c),
            "vip" => m.vip_jackknife(c),
            _ => Err(ChemoError::Param(format!("unknown jack-knife quantity {what:?}"))),
        },
        _ => return Err(other("jack-knife needs a PLS or OPLS model")),
    }
    .map_err(err)?;
    let (lo, hi) = j.interval(alpha);
    let mut o = Out::default();
    o.put("estimate", mat_out(&j.estimate))
        .put("se", mat_out(&j.se))
        .put("lower", mat_out(&lo))
        .put("upper", mat_out(&hi))
        .put("excludes_zero", mat_out(&j.excludes_zero(alpha)))
        .put("segments", j.segments as f64);
    o.done()
}

/// Semi-axes of the Hotelling T2 ellipse (level `1 - alpha`) of a score
/// plot of components `a` and `b` (1-based; for OPLS predictive, then
/// orthogonal).
#[extendr]
fn t2_ellipse(json: &str, a: i32, b: i32, alpha: f64) -> R<Robj> {
    fn axes<M: LatentModel>(m: &M, a: i32, b: i32, alpha: f64) -> R<Robj> {
        let v = m.score_variance();
        let pick = |k: i32| {
            usize::try_from(k - 1).ok().and_then(|k| v.get(k).copied()).ok_or_else(|| other("no such component"))
        };
        let (ra, rb) = chemo::diagnostics::t2_ellipse(pick(a)?, pick(b)?, m.n_obs(), alpha);
        Ok(vec_out(&[ra, rb]))
    }
    match &Saved::parse(json)?.model {
        Model::Pca(m) => axes(m, a, b, alpha),
        Model::Pls(m) => axes(m, a, b, alpha),
        Model::Opls(m) => axes(m, a, b, alpha),
        Model::MbPls(m) => axes(&m.model, a, b, alpha),
        Model::Consensus(m) => axes(&m.model, a, b, alpha),
        Model::O2pls(_) => Err(other("no T2 ellipse for O2PLS")),
    }
}

/// Keep Rust panics quiet: extendr turns errors into panics that it
/// catches and rethrows as R errors with the same message, so the default
/// hook would print every R-level error twice. Called from `.onLoad`.
#[extendr]
fn quiet_panics() {
    std::panic::set_hook(Box::new(|_| {}));
}

/// The version of the Rust library.
#[extendr]
fn chemo_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

// ---------------------------------------------------------------------------
// QC correction and feature filters

/// Logical masks arrive from R as integers (0/1, no NA).
fn mask_in(m: &[i32], n: usize, what: &str) -> R<Vec<bool>> {
    if m.len() != n {
        return Err(other(format!("{what}: one value per row is needed")));
    }
    Ok(m.iter().map(|&v| v != 0).collect())
}

/// Integer labels from R (factor codes, at least 1).
fn labels_in(l: &[i32]) -> R<Vec<usize>> {
    l.iter().map(|&v| usize::try_from(v).map_err(|_| other("labels must not be NA"))).collect()
}

fn correction_in(mode: &str) -> R<chemo::qc::Correction> {
    match mode {
        "multiplicative" => Ok(chemo::qc::Correction::Multiplicative),
        "additive" => Ok(chemo::qc::Correction::Additive),
        _ => Err(other(format!("unknown correction {mode:?}"))),
    }
}

/// QC-based drift and batch correction. `batch` is empty for one batch.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn qc_correct(
    x: Robj,
    order: Vec<f64>,
    qc: Vec<i32>,
    batch: Vec<i32>,
    trend: &str,
    span: f64,
    iterations: i32,
    mode: &str,
    min_qc: i32,
) -> R<Robj> {
    use chemo::qc::{QcOptions, Trend, TrendFit};
    let x = mat_in(x)?;
    let qc = mask_in(&qc, x.nrows(), "QC mask")?;
    let batch = if batch.is_empty() { None } else { Some(labels_in(&batch)?) };
    let trend = match trend {
        "lowess" => Trend::Lowess {
            span,
            iterations: usize::try_from(iterations).map_err(|_| other("iterations must be non-negative"))?,
        },
        "median" => Trend::Median,
        _ => return Err(other(format!("unknown trend {trend:?}"))),
    };
    let opts = QcOptions {
        trend,
        correction: correction_in(mode)?,
        min_qc: usize::try_from(min_qc).map_err(|_| other("min_qc must be non-negative"))?,
    };
    let c = chemo::qc::qc_correct(&x, &order, &qc, batch.as_deref(), &opts).map_err(err)?;
    // fits as a batches x features character matrix, column-major
    let p = x.ncols();
    let nb = c.batches.len();
    let fits: Vec<String> = (0..p * nb)
        .map(|k| {
            match c.fits[k % nb][k / nb] {
                TrendFit::Lowess => "lowess",
                TrendFit::Median => "median",
                TrendFit::None => "none",
            }
            .to_string()
        })
        .collect();
    let mut o = Out::default();
    o.put("corrected", mat_out(&c.corrected))
        .put("trend", mat_out(&c.trend))
        .put("reference", vec_out(&c.reference))
        .put("batches", usize_out(&c.batches))
        .put("fits", fits);
    o.done()
}

/// Batch median correction without QC samples; `reference` empty = all rows.
#[extendr]
fn batch_median_correct(x: Robj, batch: Vec<i32>, reference: Vec<i32>, mode: &str) -> R<Robj> {
    let x = mat_in(x)?;
    let r = if reference.is_empty() { None } else { Some(mask_in(&reference, x.nrows(), "reference mask")?) };
    let m = chemo::qc::batch_median_correct(&x, &labels_in(&batch)?, r.as_deref(), correction_in(mode)?).map_err(err)?;
    Ok(mat_out(&m))
}

/// Per-feature QC metrics: "rsd" (over `a`), "d_ratio" (QC `a`, samples
/// `b`) and "blank_ratio" (blanks `a`, samples `b`).
#[extendr]
fn qc_metric(x: Robj, kind: &str, a: Vec<i32>, b: Vec<i32>) -> R<Robj> {
    let x = mat_in(x)?;
    let n = x.nrows();
    let v = match kind {
        "rsd" => chemo::qc::rsd(&x, &mask_in(&a, n, "row mask")?),
        "d_ratio" => chemo::qc::d_ratio(&x, &mask_in(&a, n, "QC mask")?, &mask_in(&b, n, "sample mask")?),
        "blank_ratio" => chemo::qc::blank_ratio(&x, &mask_in(&a, n, "blank mask")?, &mask_in(&b, n, "sample mask")?),
        _ => return Err(other(format!("unknown metric {kind:?}"))),
    }
    .map_err(err)?;
    Ok(vec_out(&v))
}

/// Fraction missing per feature and group (features x groups, groups in
/// order of first appearance, returned as their codes).
#[extendr]
fn missing_fraction(x: Robj, groups: Vec<i32>, zero_is_missing: bool) -> R<Robj> {
    let (f, levels) = chemo::qc::missing_fraction(&mat_in(x)?, &labels_in(&groups)?, zero_is_missing).map_err(err)?;
    let mut o = Out::default();
    o.put("fraction", mat_out(&f)).put("groups", usize_out(&levels));
    o.done()
}

extendr_module! {
    mod chemo;
    fn describe;
    fn pca_fit;
    fn pls_fit;
    fn opls_fit;
    fn opls_ep_fit;
    fn multilevel_fit;
    fn o2pls_fit;
    fn mbpls_fit;
    fn consensus_fit;
    fn importance;
    fn t2_ellipse;
    fn predict_model;
    fn o2pls_predict_x;
    fn within_subjects;
    fn paired_differences_by;
    fn permutation_test;
    fn multilevel_permutation_test;
    fn ep_permutation_test;
    fn jackknife;
    fn qc_correct;
    fn batch_median_correct;
    fn qc_metric;
    fn missing_fraction;
    fn chemo_version;
    fn quiet_panics;
}
