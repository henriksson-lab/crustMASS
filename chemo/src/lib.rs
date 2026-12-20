//! Multivariate statistics for any numeric matrix (SIMCA-like).
//!
//! - Preprocessing ([`preprocess`]): scaling, transforms, row normalisation,
//!   imputation; DESeq2-style variance stabilisation for counts ([`vst`]);
//!   QC-based drift and batch correction, QC metrics and missing-value and
//!   blank filters ([`qc`]).
//! - Models: [`Pca`], [`Pls`] (PLS-DA), [`Opls`] (OPLS-DA), [`O2pls`],
//!   multiblock and hierarchical models ([`multiblock`]) and batch evolution
//!   models ([`batch`]), all with cross-validation; multilevel models and
//!   OPLS-EP for paired designs ([`multilevel`], [`Opls::fit_ep`]).
//! - Diagnostics ([`diagnostics`]): Hotelling T2 with its ellipse, DModX,
//!   contributions, S-plot, VIP; validation ([`validation`]): permutation
//!   tests and CV-ANOVA; jack-knife intervals ([`jackknife`]).
//! - Backends: dense [`Mat`] (missing values allowed), sparse [`CsrMat`], and
//!   with the `cuda` feature `gpu::GpuMat`; models are generic over [`Data`].
//!
//! With the `serde` feature, fitted models, options and matrices implement
//! `Serialize` and `Deserialize`, so models can be saved and loaded in any
//! serde format.
//!
//! Rows are observations, columns are variables, and missing values are
//! `NaN`. Models take unscaled data and own their column scaler.
//!
//! Results are checked numerically against R ropls, DESeq2, OmicsPLS and
//! multiblock; see `tests/ropls.rs` and `tests/reference.rs`.
//!
//! # Guide
//!
//! The examples below share a small synthetic data set: 40 samples, 10
//! variables driven by one latent factor `t`, and a response that follows
//! `t`.
//!
//! ```
//! use chemo::stats::Rng;
//! use chemo::Mat;
//!
//! fn example_data() -> (Mat, Vec<f64>) {
//!     let mut r = Rng::new(1);
//!     let t: Vec<f64> = (0..40).map(|_| r.normal()).collect();
//!     let mut x = Mat::zeros(40, 10);
//!     for i in 0..40 {
//!         for j in 0..10 {
//!             x.set(i, j, 5.0 + t[i] * (j as f64 - 4.5) + 0.5 * r.normal());
//!         }
//!     }
//!     let y = t.iter().map(|v| v + 0.1 * r.normal()).collect();
//!     (x, y)
//! }
//! # let (x, y) = example_data();
//! # assert_eq!(x.nrows(), y.len());
//! ```
//!
//! ## PCA
//!
//! Options default to SIMCA's: unit-variance scaling, seven interleaved
//! cross-validation segments, and automatic selection of the number of
//! components.
//!
//! ```
//! # use chemo::stats::Rng; use chemo::Mat;
//! # fn example_data() -> (Mat, Vec<f64>) { let mut r = Rng::new(1); let t: Vec<f64> = (0..40).map(|_| r.normal()).collect(); let mut x = Mat::zeros(40, 10); for i in 0..40 { for j in 0..10 { x.set(i, j, 5.0 + t[i] * (j as f64 - 4.5) + 0.5 * r.normal()); } } (x, t) }
//! use chemo::{Pca, PcaOptions, Scaling};
//!
//! let (x, _) = example_data();
//! let pca = Pca::fit(&x, &PcaOptions { scaling: Scaling::Pareto, ..Default::default() })?;
//! println!("{} components, R2X {:?}, Q2 {:?}", pca.n_components(), pca.r2x_cum, pca.q2_cum);
//! let scores = pca.transform(&x)?; // n x A, same as pca.scores
//! # assert!((scores.get(0, 0) - pca.scores.get(0, 0)).abs() < 1e-9);
//! # Ok::<(), chemo::ChemoError>(())
//! ```
//!
//! ## OPLS and OPLS-DA
//!
//! ```
//! # use chemo::stats::Rng; use chemo::Mat;
//! # fn example_data() -> (Mat, Vec<f64>) { let mut r = Rng::new(1); let t: Vec<f64> = (0..40).map(|_| r.normal()).collect(); let mut x = Mat::zeros(40, 10); for i in 0..40 { for j in 0..10 { x.set(i, j, 5.0 + t[i] * (j as f64 - 4.5) + 0.5 * r.normal()); } } let y = t.iter().map(|v| v + 0.1 * r.normal()).collect(); (x, y) }
//! use chemo::{Opls, OplsOptions};
//!
//! let (x, y) = example_data();
//! // One predictive and one orthogonal component.
//! let m = Opls::fit(&x, &y, &OplsOptions { n_ortho: Some(1), ..Default::default() })?;
//! println!("R2Y {:.3}, Q2 {:.3}", m.r2y, m.q2.unwrap());
//! let y_hat = m.predict(&x)?; // n x 1, original units
//! let (b0, b) = m.coefficients_original(); // y = b0 + x'b
//! # assert_eq!((y_hat.ncols(), b.nrows(), b0.len()), (1, 10, 1));
//!
//! // Discriminant analysis: labels in, classes out. With two classes the
//! // second one in `classes` is coded 1, as in ropls; use
//! // `Opls::fit_da_ordered` to choose the order.
//! let labels: Vec<&str> = y.iter().map(|&v| if v > 0.0 { "case" } else { "control" }).collect();
//! let da = Opls::fit_da(&x, &labels, &OplsOptions { n_ortho: Some(1), ..Default::default() })?;
//! let predicted = da.predict_class(&x)?;
//! let correct = predicted.iter().zip(&labels).filter(|(p, l)| p == l).count();
//! # assert!(correct >= 36);
//! // Variable importance and the S-plot (covariance, correlation per variable).
//! let (cov, corr) = da.s_plot();
//! # assert_eq!((cov.nrows(), corr.ncols(), da.vip_pred.len()), (10, 1, 10));
//! # Ok::<(), chemo::ChemoError>(())
//! ```
//!
//! With several responses use [`Opls::fit_multi`]; more than two classes
//! give `G - 1` predictive components. [`Pls`] works the same way with a
//! response matrix and `n_components`.
//!
//! ## Validation and uncertainty
//!
//! ```
//! # use chemo::stats::Rng; use chemo::Mat;
//! # fn example_data() -> (Mat, Vec<f64>) { let mut r = Rng::new(1); let t: Vec<f64> = (0..40).map(|_| r.normal()).collect(); let mut x = Mat::zeros(40, 10); for i in 0..40 { for j in 0..10 { x.set(i, j, 5.0 + t[i] * (j as f64 - 4.5) + 0.5 * r.normal()); } } let y = t.iter().map(|v| v + 0.1 * r.normal()).collect(); (x, y) }
//! use chemo::validation::permutation_test_opls;
//! use chemo::{Centre, Opls, OplsOptions};
//!
//! let (x, y) = example_data();
//! let opts = OplsOptions { n_ortho: Some(1), ..Default::default() };
//! let m = Opls::fit(&x, &y, &opts)?;
//! // CV-ANOVA p-value per response.
//! let anova = m.cv_anova(&Mat::from_column(&y))?;
//! // Permutation test: 50 permutations, fixed seed.
//! let perm = permutation_test_opls(&x, &y, &opts, 50, 7)?;
//! # assert!(anova[0].p < 0.01 && perm.p_q2 < 0.05);
//! // Jack-knife 95% intervals of the coefficients, from the models refitted
//! // in cross-validation.
//! let jk = m.coefficient_jackknife(Centre::Full)?;
//! let (lo, hi) = jk.interval(0.05);
//! let significant = jk.excludes_zero(0.05);
//! # assert_eq!(lo.nrows(), 10); let _ = (hi, significant);
//! # Ok::<(), chemo::ChemoError>(())
//! ```
//!
//! ## Outliers and diagnostics
//!
//! The diagnostics come from [`LatentModel`], implemented by PCA, PLS and
//! OPLS.
//!
//! ```
//! # use chemo::stats::Rng; use chemo::Mat;
//! # fn example_data() -> (Mat, Vec<f64>) { let mut r = Rng::new(1); let t: Vec<f64> = (0..40).map(|_| r.normal()).collect(); let mut x = Mat::zeros(40, 10); for i in 0..40 { for j in 0..10 { x.set(i, j, 5.0 + t[i] * (j as f64 - 4.5) + 0.5 * r.normal()); } } (x, t) }
//! use chemo::{LatentModel, Pca, PcaOptions};
//!
//! let (x, _) = example_data();
//! let pca = Pca::fit(&x, &PcaOptions { n_components: Some(2), ..Default::default() })?;
//! let (t2, t2_lim) = (pca.hotelling_t2(), pca.t2_limit(0.05));
//! let (dmodx, d_lim) = (pca.dmodx(), pca.dmodx_limit(0.05));
//! let outliers: Vec<usize> = (0..x.nrows()).filter(|&i| t2[i] > t2_lim || dmodx[i] > d_lim).collect();
//! // New observations: project once, then ask for T2 and DModX.
//! let proj = pca.project(&x.select_rows(&[0, 1]))?;
//! let new_dmodx = pca.dmodx_of(&proj);
//! # assert_eq!(new_dmodx.len(), 2); let _ = outliers;
//! # Ok::<(), chemo::ChemoError>(())
//! ```
//!
//! ## Missing values, sparse data and counts
//!
//! Missing values are `NaN` in a dense [`Mat`] and are handled by NIPALS.
//! Sparse data stay sparse: centring and scaling are applied implicitly.
//!
//! ```
//! use chemo::{CsrMat, Pca, PcaOptions, SizeFactors, Vst};
//!
//! // 3 x 4 counts as (row, column, value) triplets.
//! let counts = CsrMat::from_triplets(3, 4, &[(0, 0, 5.0), (0, 2, 1.0), (1, 1, 7.0), (2, 0, 2.0), (2, 3, 4.0)])?;
//! let pca = Pca::fit(&counts, &PcaOptions { n_components: Some(1), folds: None, ..Default::default() })?;
//! # assert_eq!(pca.scores.nrows(), 3);
//! // DESeq2-style variance stabilisation needs more genes than this; the
//! // call is `Vst::fit_sparse(&counts, SizeFactors::PosCounts)?.transform_sparse(&counts)?`.
//! # let _ = (SizeFactors::PosCounts, Vst::fit_sparse(&counts, SizeFactors::PosCounts).is_err());
//! # Ok::<(), chemo::ChemoError>(())
//! ```
//!
//! ## Saving models
//!
//! With the `serde` feature every fitted model can be stored in any serde
//! format and loaded later, for example `serde_json::to_string(&model)` and
//! `serde_json::from_str::<Opls>(&text)`.

// Index loops are the clearest form for the numerical kernels here, and the
// model enums hold whole models by value on purpose.
#![allow(clippy::needless_range_loop, clippy::large_enum_variant)]

pub mod batch;
pub mod consensus;
pub mod cv;
pub mod diagnostics;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod importance;
pub mod io;
pub mod jackknife;
pub mod kernel;
pub mod linalg;
pub mod mat;
pub mod multiblock;
pub mod multilevel;
pub mod o2pls;
pub mod opls;
pub mod pca;
pub mod pls;
pub mod preprocess;
pub mod qc;
pub mod sparse;
pub mod stats;
pub mod validation;
pub mod vst;

pub use batch::{BatchEvolution, BatchOptions};
pub use cv::Folds;
pub use diagnostics::{LatentModel, Projection, Residuals};
pub use importance::Importance;
pub use jackknife::{Centre, Jackknife};
pub use kernel::{Data, Kernel, LinOp};
pub use mat::{Mat, MissingScores};
pub use multiblock::{BlockWeight, Hierarchical, MbPca, MbPls};
pub use o2pls::{O2pls, O2plsOptions};
pub use opls::{Opls, OplsOptions};
pub use pca::{Pca, PcaOptions};
pub use pls::{Pls, PlsOptions};
pub use preprocess::{ColumnScaler, Scaling};
pub use sparse::CsrMat;
pub use validation::{CvAnova, PermutationTest};
pub use vst::{SizeFactors, Vst};

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChemoError {
    /// Dimensions do not agree.
    Shape(String),
    /// An invalid option or input.
    Param(String),
    /// A value outside a transform's domain.
    Domain(String),
    /// Automatic selection found no component worth keeping.
    NoSignificantComponent,
    /// Reading or writing a file failed.
    Io(String),
    /// A compute backend (GPU) failed.
    Backend(String),
}

impl std::fmt::Display for ChemoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChemoError::Shape(s) => write!(f, "shape error: {s}"),
            ChemoError::Param(s) => write!(f, "invalid parameter: {s}"),
            ChemoError::Domain(s) => write!(f, "domain error: {s}"),
            ChemoError::NoSignificantComponent => write!(f, "no significant component"),
            ChemoError::Io(s) => write!(f, "I/O error: {s}"),
            ChemoError::Backend(s) => write!(f, "backend error: {s}"),
        }
    }
}

impl std::error::Error for ChemoError {}

pub type Result<T> = std::result::Result<T, ChemoError>;
