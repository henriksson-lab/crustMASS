//! Multivariate statistics for any numeric matrix (SIMCA-like): preprocessing,
//! PCA, PLS/PLS-DA and OPLS/OPLS-DA with cross-validation.
//!
//! Rows are observations, columns are variables, and missing values are
//! `NaN`. Models take unscaled data and own their column scaler.
//!
//! Results are checked numerically against R ropls (Bioconductor); see
//! `tests/ropls.rs`.

pub mod cv;
pub mod mat;
pub mod opls;
pub mod pca;
pub mod pls;
pub mod preprocess;

pub use cv::Folds;
pub use mat::{Mat, MissingScores};
pub use opls::{Opls, OplsOptions};
pub use pca::{Pca, PcaOptions};
pub use pls::{Pls, PlsOptions};
pub use preprocess::{ColumnScaler, Scaling};

#[derive(Debug, Clone, PartialEq)]
pub enum ChemoError {
    /// Dimensions do not agree.
    Shape(String),
    /// An invalid option or input.
    Param(String),
    /// A value outside a transform's domain.
    Domain(String),
    /// Automatic selection found no component worth keeping.
    NoSignificantComponent,
}

impl std::fmt::Display for ChemoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChemoError::Shape(s) => write!(f, "shape error: {s}"),
            ChemoError::Param(s) => write!(f, "invalid parameter: {s}"),
            ChemoError::Domain(s) => write!(f, "domain error: {s}"),
            ChemoError::NoSignificantComponent => write!(f, "no significant component"),
        }
    }
}

impl std::error::Error for ChemoError {}

pub type Result<T> = std::result::Result<T, ChemoError>;
