//! Multivariate statistics for any numeric matrix (SIMCA-like).
//!
//! - Preprocessing ([`preprocess`]): scaling, transforms, row normalisation,
//!   imputation; DESeq2-style variance stabilisation for counts ([`vst`]).
//! - Models: [`Pca`], [`Pls`] (PLS-DA), [`Opls`] (OPLS-DA), [`O2pls`],
//!   multiblock and hierarchical models ([`multiblock`]) and batch evolution
//!   models ([`batch`]), all with cross-validation.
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

// Index loops are the clearest form for the numerical kernels here, and the
// model enums hold whole models by value on purpose.
#![allow(clippy::needless_range_loop, clippy::large_enum_variant)]

pub mod batch;
pub mod cv;
pub mod diagnostics;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod io;
pub mod jackknife;
pub mod kernel;
pub mod linalg;
pub mod mat;
pub mod multiblock;
pub mod o2pls;
pub mod opls;
pub mod pca;
pub mod pls;
pub mod preprocess;
pub mod sparse;
pub mod stats;
pub mod validation;
pub mod vst;

pub use batch::{BatchEvolution, BatchOptions};
pub use cv::Folds;
pub use diagnostics::{LatentModel, Projection};
pub use kernel::{Data, Kernel, LinOp};
pub use mat::{Mat, MissingScores};
pub use multiblock::{BlockWeight, Hierarchical, MbPca, MbPls};
pub use o2pls::{O2pls, O2plsOptions};
pub use opls::{Opls, OplsOptions};
pub use pca::{Pca, PcaOptions};
pub use pls::{Pls, PlsOptions};
pub use preprocess::{ColumnScaler, Scaling};
pub use sparse::CsrMat;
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
