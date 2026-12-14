//! `chemo`: multivariate models from the command line.
//!
//! Input is a TSV/CSV table with samples in rows and variables in columns
//! (first column: sample names), or a Matrix Market file (`.mtx`, sparse).
//! Results are written as TSV files into the output directory.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use chemo::diagnostics::LatentModel;
use chemo::io::{read_matrix_market, read_metadata, read_table, write_table};
use chemo::validation::{confusion_matrix, permutation_test_opls, permutation_test_pls, PermutationTest};
use chemo::{
    CsrMat, Data, Folds, Mat, O2pls, O2plsOptions, Opls, OplsOptions, Pca, PcaOptions, Pls, PlsOptions, Scaling,
    SizeFactors, Vst,
};
use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(name = "chemo", version, about = "PCA, PLS, OPLS, O2PLS and variance stabilisation for numeric tables")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Principal component analysis.
    Pca(PcaArgs),
    /// Partial least squares regression or discriminant analysis.
    Pls(SupervisedArgs),
    /// Orthogonal PLS (one predictive component) for one response or two classes.
    Opls(SupervisedArgs),
    /// Two-way orthogonal PLS between two tables with the same samples.
    O2pls(O2plsArgs),
    /// DESeq2-style variance-stabilising transform of a count table.
    Vst(VstArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum ScalingArg {
    None,
    Center,
    Pareto,
    Uv,
}

impl From<ScalingArg> for Scaling {
    fn from(s: ScalingArg) -> Scaling {
        match s {
            ScalingArg::None => Scaling::None,
            ScalingArg::Center => Scaling::Center,
            ScalingArg::Pareto => Scaling::Pareto,
            ScalingArg::Uv => Scaling::UnitVariance,
        }
    }
}

#[derive(Args)]
struct Common {
    /// Data table (TSV/CSV, samples in rows) or Matrix Market file (.mtx).
    #[arg(short, long)]
    input: PathBuf,
    /// Output directory.
    #[arg(short, long)]
    out: PathBuf,
    /// Column scaling.
    #[arg(long, value_enum, default_value = "uv")]
    scaling: ScalingArg,
    /// Number of cross-validation segments (interleaved); 0 disables it.
    #[arg(long, default_value_t = 7)]
    folds: usize,
    /// Significance level for the T2 and DModX limits.
    #[arg(long, default_value_t = 0.05)]
    alpha: f64,
}

impl Common {
    fn folds(&self) -> Option<Folds> {
        (self.folds > 0).then_some(Folds::Interleaved(self.folds))
    }
}

#[derive(Args)]
struct PcaArgs {
    #[command(flatten)]
    common: Common,
    /// Number of components (default: chosen by cross-validation).
    #[arg(short = 'a', long)]
    components: Option<usize>,
}

#[derive(Args)]
struct SupervisedArgs {
    #[command(flatten)]
    common: Common,
    /// Table with the response (first column: sample names).
    #[arg(short, long)]
    response: PathBuf,
    /// Response column(s); default: all columns for PLS, the first for OPLS.
    #[arg(short = 'c', long = "column")]
    columns: Vec<String>,
    /// Treat the response column as class labels (discriminant analysis).
    #[arg(long)]
    da: bool,
    /// Number of components (PLS) or orthogonal components (OPLS); default:
    /// chosen by cross-validation.
    #[arg(short = 'a', long)]
    components: Option<usize>,
    /// Number of response permutations for a permutation test.
    #[arg(long, default_value_t = 0)]
    permutations: usize,
    /// Random seed for the permutation test.
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

#[derive(Args)]
struct O2plsArgs {
    #[command(flatten)]
    common: Common,
    /// Second table (Y), with the same samples in the same order.
    #[arg(short, long)]
    y: PathBuf,
    #[arg(long, default_value_t = 1)]
    joint: usize,
    #[arg(long, default_value_t = 0)]
    x_ortho: usize,
    #[arg(long, default_value_t = 0)]
    y_ortho: usize,
}

#[derive(Clone, Copy, ValueEnum)]
enum SizeFactorArg {
    Ratio,
    Poscounts,
    Total,
}

#[derive(Args)]
struct VstArgs {
    /// Count table (samples in rows) or Matrix Market file.
    #[arg(short, long)]
    input: PathBuf,
    /// Output table.
    #[arg(short, long)]
    out: PathBuf,
    /// Size factor estimator.
    #[arg(long, value_enum, default_value = "ratio")]
    size_factors: SizeFactorArg,
}

/// Input data with row and column names.
struct Input {
    rows: Vec<String>,
    cols: Vec<String>,
    data: Matrix,
}

enum Matrix {
    Dense(Mat),
    Sparse(CsrMat),
}

fn names(prefix: &str, n: usize) -> Vec<String> {
    (1..=n).map(|i| format!("{prefix}{i}")).collect()
}

fn read_input(path: &Path) -> Result<Input, String> {
    let is_mtx = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("mtx"));
    if is_mtx {
        let m = read_matrix_market(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (n, p) = (Data::nrows(&m), Data::ncols(&m));
        Ok(Input { rows: names("S", n), cols: names("V", p), data: Matrix::Sparse(m) })
    } else {
        let t = read_table(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Input { rows: t.row_names, cols: t.col_names, data: Matrix::Dense(t.data) })
    }
}

/// Run `$body` with `$x` bound to the dense or sparse matrix.
macro_rules! with_data {
    ($m:expr, $x:ident => $body:expr) => {
        match $m {
            Matrix::Dense($x) => $body,
            Matrix::Sparse($x) => $body,
        }
    };
}

fn write(dir: &Path, file: &str, corner: &str, rows: &[String], cols: &[String], m: &Mat) -> Result<(), String> {
    write_table(dir.join(file), corner, rows, cols, m).map_err(|e| format!("{file}: {e}"))
}

fn columns(vs: &[&[f64]]) -> Mat {
    let n = vs.first().map_or(0, |v| v.len());
    let mut m = Mat::zeros(n, vs.len());
    for (j, v) in vs.iter().enumerate() {
        m.col_mut(j).copy_from_slice(v);
    }
    m
}

fn labels(prefix: &str, a: usize) -> Vec<String> {
    names(prefix, a)
}

/// Per-sample T2, DModX and whether each exceeds its limit.
fn write_diagnostics<M: LatentModel>(m: &M, dir: &Path, rows: &[String], alpha: f64) -> Result<(), String> {
    let t2 = m.hotelling_t2();
    let dm = m.dmodx();
    let (tl, dl) = (m.t2_limit(alpha), m.dmodx_limit(alpha));
    let t2o: Vec<f64> = t2.iter().map(|&v| f64::from(u8::from(v > tl))).collect();
    let dmo: Vec<f64> = dm.iter().map(|&v| f64::from(u8::from(v > dl))).collect();
    let cols = ["T2", "T2_outlier", "DModX", "DModX_outlier"].map(String::from);
    write(dir, "diagnostics.tsv", "sample", rows, &cols, &columns(&[&t2, &t2o, &dm, &dmo]))?;
    eprintln!("T2 limit {tl:.4}, DModX limit {dl:.4} (alpha {alpha})");
    Ok(())
}

fn write_permutations(p: &PermutationTest, dir: &Path) -> Result<(), String> {
    let rows = names("perm", p.perm_q2.len());
    let cols = ["similarity", "R2Y", "Q2"].map(String::from);
    write(dir, "permutations.tsv", "permutation", &rows, &cols, &columns(&[&p.similarity, &p.perm_r2y, &p.perm_q2]))?;
    eprintln!(
        "permutations: p(R2Y) {:.4}, p(Q2) {:.4}; intercepts R2Y {:.3}, Q2 {:.3}",
        p.p_r2y, p.p_q2, p.intercept_r2y, p.intercept_q2
    );
    Ok(())
}

fn summary(dir: &Path, items: &[(&str, f64)]) -> Result<(), String> {
    let rows: Vec<String> = items.iter().map(|(k, _)| k.to_string()).collect();
    let vals: Vec<f64> = items.iter().map(|(_, v)| *v).collect();
    for (k, v) in items {
        eprintln!("{k}\t{v:.4}");
    }
    write(dir, "summary.tsv", "statistic", &rows, &["value".to_string()], &columns(&[&vals]))
}

fn run_pca(a: &PcaArgs) -> Result<(), String> {
    let c = &a.common;
    let inp = read_input(&c.input)?;
    let opts =
        PcaOptions { n_components: a.components, scaling: c.scaling.into(), folds: c.folds(), ..Default::default() };
    let m = with_data!(&inp.data, x => Pca::fit(x, &opts)).map_err(|e| e.to_string())?;
    let k = m.n_components();
    let pcs = labels("PC", k);
    write(&c.out, "scores.tsv", "sample", &inp.rows, &pcs, &m.scores)?;
    write(&c.out, "loadings.tsv", "variable", &inp.cols, &pcs, &m.loadings)?;
    let mut stats = Mat::zeros(k, 4);
    for i in 0..k {
        stats.set(i, 0, m.r2x[i]);
        stats.set(i, 1, m.r2x_cum[i]);
        stats.set(i, 2, m.q2.get(i).copied().unwrap_or(f64::NAN));
        stats.set(i, 3, m.q2_cum.get(i).copied().unwrap_or(f64::NAN));
    }
    write(&c.out, "components.tsv", "component", &pcs, &["R2X", "R2X_cum", "Q2", "Q2_cum"].map(String::from), &stats)?;
    let r2v = m.r2_per_variable();
    write(&c.out, "variables.tsv", "variable", &inp.cols, &["R2X".to_string()], &columns(&[&r2v]))?;
    write_diagnostics(&m, &c.out, &inp.rows, c.alpha)?;
    eprintln!("PCA: {k} components, R2X(cum) {:.4}", m.r2x_cum[k - 1]);
    Ok(())
}

/// The response: numeric columns, or class labels.
enum Response {
    Numeric(Vec<String>, Mat),
    Classes(Vec<String>),
}

fn read_response(a: &SupervisedArgs, samples: &[String]) -> Result<Response, String> {
    let (rows, cols) = read_metadata(&a.response).map_err(|e| format!("{}: {e}", a.response.display()))?;
    // Align by sample name.
    let idx: Vec<usize> = samples
        .iter()
        .map(|s| rows.iter().position(|r| r == s).ok_or_else(|| format!("sample {s} missing in the response table")))
        .collect::<Result<_, _>>()?;
    let pick: Vec<&(String, Vec<String>)> = if a.columns.is_empty() {
        cols.iter().collect()
    } else {
        a.columns
            .iter()
            .map(|c| cols.iter().find(|(n, _)| n == c).ok_or_else(|| format!("no response column {c}")))
            .collect::<Result<_, _>>()?
    };
    if pick.is_empty() {
        return Err("the response table has no columns".into());
    }
    let parsed: Option<Vec<Vec<f64>>> =
        pick.iter().map(|(_, v)| idx.iter().map(|&i| v[i].trim().parse::<f64>().ok()).collect()).collect();
    match (a.da, parsed) {
        (false, Some(cols_v)) => {
            let names = pick.iter().map(|(n, _)| n.clone()).collect();
            let refs: Vec<&[f64]> = cols_v.iter().map(|v| v.as_slice()).collect();
            Ok(Response::Numeric(names, columns(&refs)))
        }
        _ => {
            if pick.len() > 1 {
                return Err("discriminant analysis takes one class column (use --column)".into());
            }
            Ok(Response::Classes(idx.iter().map(|&i| pick[0].1[i].clone()).collect()))
        }
    }
}

fn write_confusion(dir: &Path, truth: &[String], pred: &[String], classes: &[String]) -> Result<(), String> {
    let cm = confusion_matrix(truth, pred, classes);
    let correct: f64 = (0..classes.len()).map(|k| cm.get(k, k)).sum();
    eprintln!("cross-validated classification: {correct} of {} correct", truth.len());
    write(dir, "confusion.tsv", "true\\predicted", classes, classes, &cm)
}

fn run_pls(a: &SupervisedArgs) -> Result<(), String> {
    let c = &a.common;
    let inp = read_input(&c.input)?;
    let resp = read_response(a, &inp.rows)?;
    let opts =
        PlsOptions { n_components: a.components, scaling: c.scaling.into(), folds: c.folds(), ..Default::default() };
    let m = match &resp {
        Response::Numeric(_, y) => with_data!(&inp.data, x => Pls::fit(x, y, &opts)),
        Response::Classes(l) => with_data!(&inp.data, x => Pls::fit_da(x, l, &opts)),
    }
    .map_err(|e| e.to_string())?;
    let k = m.n_components();
    let comps = labels("t", k);
    write(&c.out, "scores.tsv", "sample", &inp.rows, &comps, &m.scores)?;
    write(&c.out, "loadings.tsv", "variable", &inp.cols, &comps, &m.loadings)?;
    write(&c.out, "weights_star.tsv", "variable", &inp.cols, &comps, &m.weights_star)?;
    let ynames: Vec<String> = match &resp {
        Response::Numeric(n, _) => n.clone(),
        Response::Classes(_) => m.classes.clone().unwrap_or_default(),
    };
    let (b0, b) = m.coefficients_original();
    let mut bb = Mat::zeros(b.nrows() + 1, b.ncols());
    for (j, &v) in b0.iter().enumerate() {
        bb.set(0, j, v);
        bb.col_mut(j)[1..].copy_from_slice(b.col(j));
    }
    let brows: Vec<String> = std::iter::once("(intercept)".to_string()).chain(inp.cols.iter().cloned()).collect();
    write(&c.out, "coefficients.tsv", "variable", &brows, &ynames, &bb)?;
    write(&c.out, "vip.tsv", "variable", &inp.cols, &["VIP".to_string()], &columns(&[&m.vip]))?;
    write(&c.out, "fitted.tsv", "sample", &inp.rows, &ynames, &m.fitted().map_err(|e| e.to_string())?)?;
    if let Some(cv) = &m.cv_predictions {
        write(&c.out, "cv_predictions.tsv", "sample", &inp.rows, &ynames, cv)?;
    }
    write_diagnostics(&m, &c.out, &inp.rows, c.alpha)?;
    let mut items = vec![("components", k as f64), ("R2X", m.r2x_cum[k - 1]), ("R2Y", m.r2y_cum[k - 1])];
    if let Some(q) = m.q2_cum.get(k - 1) {
        items.push(("Q2", *q));
    }
    match &resp {
        Response::Numeric(_, y) => {
            if c.folds > 0 {
                for (j, an) in m.cv_anova(y).map_err(|e| e.to_string())?.iter().enumerate() {
                    eprintln!("CV-ANOVA {}: F {:.3}, p {:.3e}", ynames[j], an.f, an.p);
                }
            }
        }
        Response::Classes(l) => {
            if let (Some(pred), Some(cl)) = (m.cv_classes(), &m.classes) {
                write_confusion(&c.out, l, &pred, cl)?;
            }
        }
    }
    summary(&c.out, &items)?;
    if a.permutations > 0 {
        let fixed = PlsOptions { n_components: Some(k), ..opts };
        let y = match &resp {
            Response::Numeric(_, y) => y.clone(),
            Response::Classes(l) => chemo::pls::dummy_y(l).map_err(|e| e.to_string())?.0,
        };
        let p = with_data!(&inp.data, x => permutation_test_pls(x, &y, &fixed, a.permutations, a.seed))
            .map_err(|e| e.to_string())?;
        write_permutations(&p, &c.out)?;
    }
    Ok(())
}

fn run_opls(a: &SupervisedArgs) -> Result<(), String> {
    let c = &a.common;
    let inp = read_input(&c.input)?;
    let resp = read_response(a, &inp.rows)?;
    let opts = OplsOptions { n_ortho: a.components, scaling: c.scaling.into(), folds: c.folds(), ..Default::default() };
    let m = match &resp {
        Response::Numeric(names, y) => {
            if names.len() > 1 && a.columns.is_empty() {
                eprintln!("OPLS takes one response; using column {}", names[0]);
            }
            with_data!(&inp.data, x => Opls::fit(x, y.col(0), &opts))
        }
        Response::Classes(l) => with_data!(&inp.data, x => Opls::fit_da(x, l, &opts)),
    }
    .map_err(|e| e.to_string())?;
    let no = m.ortho_scores.ncols();
    let mut sc = vec![m.scores.as_slice()];
    let mut ld = vec![m.loadings.as_slice()];
    for k in 0..no {
        sc.push(m.ortho_scores.col(k));
        ld.push(m.ortho_loadings.col(k));
    }
    let cols: Vec<String> =
        std::iter::once("t_pred".to_string()).chain((1..=no).map(|k| format!("t_ortho{k}"))).collect();
    write(&c.out, "scores.tsv", "sample", &inp.rows, &cols, &columns(&sc))?;
    let lcols: Vec<String> = cols.iter().map(|s| s.replacen("t_", "p_", 1)).collect();
    write(&c.out, "loadings.tsv", "variable", &inp.cols, &lcols, &columns(&ld))?;
    let (cov, corr) = m.s_plot();
    let (_, b) = m.coefficients_original();
    write(
        &c.out,
        "variables.tsv",
        "variable",
        &inp.cols,
        &["p_cov", "p_corr", "VIP_pred", "VIP_ortho", "coefficient"].map(String::from),
        &columns(&[&cov, &corr, &m.vip_pred, &m.vip_ortho, &b]),
    )?;
    let fitted = m.fitted();
    let mut sv: Vec<&[f64]> = vec![&fitted];
    if let Some(cv) = &m.cv_predictions {
        sv.push(cv);
    }
    let pcols: Vec<String> = ["fitted", "cv_prediction"].iter().take(sv.len()).map(|s| s.to_string()).collect();
    write(&c.out, "predictions.tsv", "sample", &inp.rows, &pcols, &columns(&sv))?;
    write_diagnostics(&m, &c.out, &inp.rows, c.alpha)?;
    let r2x = m.r2x_pred + m.r2x_ortho.iter().sum::<f64>();
    let mut items = vec![("orthogonal", no as f64), ("R2X_pred", m.r2x_pred), ("R2X", r2x), ("R2Y", m.r2y)];
    if let Some(q) = m.q2 {
        items.push(("Q2", q));
    }
    let y: Vec<f64> = match &resp {
        Response::Numeric(_, y) => y.col(0).to_vec(),
        Response::Classes(l) => {
            if let (Some(pred), Some(cl)) = (m.cv_classes(), &m.classes) {
                write_confusion(&c.out, l, &pred, cl)?;
            }
            let cl = m.classes.as_ref().ok_or("no classes")?;
            l.iter().map(|s| if s == &cl[1] { 1.0 } else { 0.0 }).collect()
        }
    };
    if m.q2.is_some() {
        let an = m.cv_anova(&y).map_err(|e| e.to_string())?;
        items.push(("CV-ANOVA_F", an.f));
        items.push(("CV-ANOVA_p", an.p));
    }
    summary(&c.out, &items)?;
    if a.permutations > 0 {
        let fixed = OplsOptions { n_ortho: Some(no), ..opts };
        let p = with_data!(&inp.data, x => permutation_test_opls(x, &y, &fixed, a.permutations, a.seed))
            .map_err(|e| e.to_string())?;
        write_permutations(&p, &c.out)?;
    }
    Ok(())
}

fn run_o2pls(a: &O2plsArgs) -> Result<(), String> {
    let c = &a.common;
    let xi = read_input(&c.input)?;
    let yi = read_input(&a.y)?;
    if xi.rows.len() != yi.rows.len() {
        return Err("X and Y have different numbers of samples".into());
    }
    let opts = O2plsOptions {
        n_joint: a.joint,
        n_x_ortho: a.x_ortho,
        n_y_ortho: a.y_ortho,
        x_scaling: c.scaling.into(),
        y_scaling: c.scaling.into(),
        folds: c.folds(),
        ..Default::default()
    };
    let m = with_data!(&xi.data, x => with_data!(&yi.data, y => O2pls::fit(x, y, &opts))).map_err(|e| e.to_string())?;
    let j = labels("joint", a.joint);
    write(&c.out, "x_scores.tsv", "sample", &xi.rows, &j, &m.x_scores)?;
    write(&c.out, "y_scores.tsv", "sample", &yi.rows, &j, &m.y_scores)?;
    write(&c.out, "x_weights.tsv", "variable", &xi.cols, &j, &m.x_weights)?;
    write(&c.out, "y_weights.tsv", "variable", &yi.cols, &j, &m.y_weights)?;
    let mut items = vec![
        ("R2X", m.r2x),
        ("R2Y", m.r2y),
        ("R2X_joint", m.r2x_joint),
        ("R2Y_joint", m.r2y_joint),
        ("R2X_ortho", m.r2x_ortho),
        ("R2Y_ortho", m.r2y_ortho),
        ("R2X_hat", m.r2x_hat),
        ("R2Y_hat", m.r2y_hat),
    ];
    if let (Some(qx), Some(qy)) = (m.q2x, m.q2y) {
        items.push(("Q2X", qx));
        items.push(("Q2Y", qy));
    }
    summary(&c.out, &items)
}

fn run_vst(a: &VstArgs) -> Result<(), String> {
    let inp = read_input(&a.input)?;
    let method = match a.size_factors {
        SizeFactorArg::Ratio => SizeFactors::MedianRatio,
        SizeFactorArg::Poscounts => SizeFactors::PosCounts,
        SizeFactorArg::Total => SizeFactors::TotalCount,
    };
    let (v, out) = match &inp.data {
        Matrix::Dense(x) => {
            let v = Vst::fit(x, method).map_err(|e| e.to_string())?;
            let t = v.transform(x).map_err(|e| e.to_string())?;
            (v, t)
        }
        Matrix::Sparse(x) => {
            let v = Vst::fit_sparse(x, method).map_err(|e| e.to_string())?;
            let t = v.transform(&x.to_dense()).map_err(|e| e.to_string())?;
            (v, t)
        }
    };
    eprintln!("dispersion trend: {:.5} + {:.5} / mean", v.asymptotic, v.extra_poisson);
    write_table(&a.out, "sample", &inp.rows, &inp.cols, &out).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let out = match &cli.cmd {
        Cmd::Pca(a) => Some(&a.common.out),
        Cmd::Pls(a) | Cmd::Opls(a) => Some(&a.common.out),
        Cmd::O2pls(a) => Some(&a.common.out),
        Cmd::Vst(_) => None,
    };
    if let Some(dir) = out {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("error: {}: {e}", dir.display());
            return ExitCode::FAILURE;
        }
    }
    let r = match &cli.cmd {
        Cmd::Pca(a) => run_pca(a),
        Cmd::Pls(a) => run_pls(a),
        Cmd::Opls(a) => run_opls(a),
        Cmd::O2pls(a) => run_o2pls(a),
        Cmd::Vst(a) => run_vst(a),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
