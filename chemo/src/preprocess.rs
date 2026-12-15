//! Preprocessing: transforms, row normalisation, missing values and column
//! scaling.
//!
//! Per-sample steps (log, row normalisation) are plain functions. Column
//! scaling is fitted on training data ([`ColumnScaler::fit`]) and then
//! applied to new data with the stored parameters; the models own a scaler, so
//! callers pass unscaled data to `fit` and `predict`.
//!
//! Missing values are `NaN` throughout and are skipped in all statistics.

use crate::kernel::Data;
use crate::mat::Mat;
use crate::{ChemoError, Result};

/// Variance below which a column is treated as constant (same threshold as
/// R ropls).
pub const ZERO_VARIANCE: f64 = 2.22e-16;

/// Column scaling. All variants except `None` centre the columns first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Scaling {
    /// Neither centring nor scaling.
    None,
    /// Mean-centring only.
    Center,
    /// Centring and division by the square root of the standard deviation.
    Pareto,
    /// Centring and division by the standard deviation (unit variance, UV).
    #[default]
    UnitVariance,
    /// Division by the standard deviation without centring, for data whose
    /// origin is meaningful, such as paired differences in OPLS-EP.
    UnitVarianceUncentred,
    /// Division by the square root of the standard deviation without
    /// centring.
    ParetoUncentred,
}

impl Scaling {
    /// Whether columns are centred.
    pub fn centres(self) -> bool {
        !matches!(self, Scaling::None | Scaling::UnitVarianceUncentred | Scaling::ParetoUncentred)
    }

    /// The same scaling without centring.
    pub fn uncentred(self) -> Scaling {
        match self {
            Scaling::Center | Scaling::None => Scaling::None,
            Scaling::Pareto | Scaling::ParetoUncentred => Scaling::ParetoUncentred,
            Scaling::UnitVariance | Scaling::UnitVarianceUncentred => Scaling::UnitVarianceUncentred,
        }
    }
}

/// Fitted column centring and scaling: `(x - mean) / scale`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColumnScaler {
    pub scaling: Scaling,
    /// Column means (zeros for scalings without centring).
    pub mean: Vec<f64>,
    /// Column standard deviations (`n - 1` denominator), whatever the scaling.
    pub sd: Vec<f64>,
    /// The divisor applied to each column (ones for `None` and `Center`).
    /// Constant columns get a divisor of 1, so they become all zero.
    pub scale: Vec<f64>,
}

impl ColumnScaler {
    pub fn fit(x: &Mat, scaling: Scaling) -> Self {
        let (mean, var): (Vec<f64>, Vec<f64>) = (0..x.ncols()).map(|j| mean_var(x.col(j))).unzip();
        Self::from_mean_var(mean, &var, scaling)
    }

    /// Fit on any [`Data`] (dense, sparse, GPU).
    pub fn fit_data<D: Data + ?Sized>(x: &D, scaling: Scaling) -> Self {
        let (mean, var) = x.column_mean_var();
        Self::from_mean_var(mean, &var, scaling)
    }

    /// Build from column means and sample variances.
    pub fn from_mean_var(mut mean: Vec<f64>, var: &[f64], scaling: Scaling) -> Self {
        let sd: Vec<f64> = var.iter().map(|v| v.sqrt()).collect();
        let scale: Vec<f64> = sd
            .iter()
            .map(|&s| {
                let ok = s * s >= ZERO_VARIANCE && s.is_finite();
                match scaling {
                    Scaling::None | Scaling::Center => 1.0,
                    Scaling::Pareto | Scaling::ParetoUncentred if ok => s.sqrt(),
                    Scaling::UnitVariance | Scaling::UnitVarianceUncentred if ok => s,
                    _ => 1.0,
                }
            })
            .collect();
        if !scaling.centres() {
            mean.iter_mut().for_each(|m| *m = 0.0);
        }
        // A column with no observed value cannot be centred; leave it at 0.
        mean.iter_mut().filter(|m| m.is_nan()).for_each(|m| *m = 0.0);
        ColumnScaler { scaling, mean, sd, scale }
    }

    /// Whether the columns are centred.
    pub fn centred(&self) -> bool {
        self.scaling.centres()
    }

    pub fn transform(&self, x: &Mat) -> Result<Mat> {
        self.check(x)?;
        let mut out = x.clone();
        for j in 0..x.ncols() {
            let (m, s) = (self.mean[j], self.scale[j]);
            out.col_mut(j).iter_mut().for_each(|v| *v = (*v - m) / s);
        }
        Ok(out)
    }

    pub fn inverse_transform(&self, x: &Mat) -> Result<Mat> {
        self.check(x)?;
        let mut out = x.clone();
        for j in 0..x.ncols() {
            let (m, s) = (self.mean[j], self.scale[j]);
            out.col_mut(j).iter_mut().for_each(|v| *v = *v * s + m);
        }
        Ok(out)
    }

    fn check(&self, x: &Mat) -> Result<()> {
        if x.ncols() != self.mean.len() {
            return Err(ChemoError::Shape(format!(
                "matrix has {} columns, scaler was fitted on {}",
                x.ncols(),
                self.mean.len()
            )));
        }
        Ok(())
    }
}

/// Indices of columns whose variance is below [`ZERO_VARIANCE`] (or that have
/// fewer than two observed values).
pub fn zero_variance_columns(x: &Mat) -> Vec<usize> {
    (0..x.ncols())
        .filter(|&j| {
            let (_, v) = mean_var(x.col(j));
            v.is_nan() || v < ZERO_VARIANCE
        })
        .collect()
}

/// Mean and sample variance (`n - 1`) of the non-missing values.
pub fn mean_var(v: &[f64]) -> (f64, f64) {
    let mut n = 0usize;
    let mut s = 0.0;
    for &x in v {
        if !x.is_nan() {
            n += 1;
            s += x;
        }
    }
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let m = s / n as f64;
    if n < 2 {
        return (m, f64::NAN);
    }
    let ss: f64 = v.iter().filter(|x| !x.is_nan()).map(|x| (x - m) * (x - m)).sum();
    (m, ss / (n - 1) as f64)
}

/// Logarithm of every entry, `log_base(x + offset)`.
///
/// Entries that are zero after adding `offset` are handled by `zero`.
/// Negative values are an error.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogTransform {
    pub base: f64,
    pub offset: f64,
    pub zero: ZeroHandling,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ZeroHandling {
    /// Replace zeros by 1 (so they become 0 after the log), as R ropls does
    /// with `log10L = TRUE`.
    SetToOne,
    /// Make zeros missing.
    Missing,
    /// Fail on zeros.
    Error,
}

impl LogTransform {
    /// `log10` with zeros set to 1 (ropls `log10L = TRUE`).
    pub fn log10() -> Self {
        LogTransform { base: 10.0, offset: 0.0, zero: ZeroHandling::SetToOne }
    }

    /// Natural log of `x + 1`.
    pub fn log1p() -> Self {
        LogTransform { base: std::f64::consts::E, offset: 1.0, zero: ZeroHandling::Error }
    }

    pub fn apply(&self, x: &Mat) -> Result<Mat> {
        let mut out = x.clone();
        let lb = self.base.ln();
        for j in 0..x.ncols() {
            for v in out.col_mut(j) {
                if v.is_nan() {
                    continue;
                }
                let a = *v + self.offset;
                if a < 0.0 {
                    return Err(ChemoError::Domain("negative value in log transform".into()));
                }
                *v = if a == 0.0 {
                    match self.zero {
                        ZeroHandling::SetToOne => 0.0,
                        ZeroHandling::Missing => f64::NAN,
                        ZeroHandling::Error => return Err(ChemoError::Domain("zero value in log transform".into())),
                    }
                } else {
                    a.ln() / lb
                };
            }
        }
        Ok(out)
    }
}

/// Generalised log, a variance-stabilising transform for data with additive
/// and multiplicative noise: `ln((x + sqrt(x^2 + lambda)) / 2)`.
/// With `lambda = 0` it is `ln(x)` for positive `x`.
pub fn glog(x: &Mat, lambda: f64) -> Mat {
    let mut out = x.clone();
    for j in 0..x.ncols() {
        for v in out.col_mut(j) {
            *v = ((*v + (*v * *v + lambda).sqrt()) / 2.0).ln();
        }
    }
    out
}

/// Row (sample) normalisation.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RowNorm {
    /// Divide each row by its total and multiply by the median total, so the
    /// data keep their overall magnitude.
    TotalSum,
    /// Divide each row by its median and multiply by the median of medians.
    Median,
    /// Divide each row by its Euclidean norm.
    UnitNorm,
    /// Probabilistic quotient normalisation (Dieterle et al. 2006): each row
    /// is first normalised by total sum, then divided by the median of its
    /// quotients to the reference. With `reference = None` the reference is
    /// the column-wise median of the total-sum normalised rows.
    Pqn { reference: Option<Vec<f64>> },
}

/// Normalise the rows of `x`. Returns the normalised matrix and the factor
/// each row was divided by.
pub fn normalize_rows(x: &Mat, method: &RowNorm) -> Result<(Mat, Vec<f64>)> {
    let n = x.nrows();
    let rows: Vec<Vec<f64>> = (0..n).map(|i| x.row(i)).collect();
    let observed = |r: &Vec<f64>| r.iter().copied().filter(|v| !v.is_nan()).collect::<Vec<_>>();
    let factors: Vec<f64> = match method {
        RowNorm::TotalSum => {
            let tot: Vec<f64> = rows.iter().map(|r| observed(r).iter().sum()).collect();
            let m = median(&tot);
            tot.iter().map(|t| t / m).collect()
        }
        RowNorm::Median => {
            let med: Vec<f64> = rows.iter().map(|r| median(&observed(r))).collect();
            let m = median(&med);
            med.iter().map(|v| v / m).collect()
        }
        RowNorm::UnitNorm => rows.iter().map(|r| observed(r).iter().map(|v| v * v).sum::<f64>().sqrt()).collect(),
        RowNorm::Pqn { reference } => {
            let (ts, tsf) = normalize_rows(x, &RowNorm::TotalSum)?;
            let reference = match reference {
                Some(r) => {
                    if r.len() != x.ncols() {
                        return Err(ChemoError::Shape("PQN reference length != number of columns".into()));
                    }
                    r.clone()
                }
                None => (0..ts.ncols())
                    .map(|j| median(&ts.col(j).iter().copied().filter(|v| !v.is_nan()).collect::<Vec<_>>()))
                    .collect(),
            };
            (0..n)
                .map(|i| {
                    let q: Vec<f64> = (0..ts.ncols())
                        .filter_map(|j| {
                            let (v, r) = (ts.get(i, j), reference[j]);
                            (!v.is_nan() && r.is_finite() && r != 0.0 && v != 0.0).then(|| v / r)
                        })
                        .collect();
                    tsf[i] * median(&q)
                })
                .collect()
        }
    };
    if let Some(i) = factors.iter().position(|f| !(f.is_finite() && *f != 0.0)) {
        return Err(ChemoError::Domain(format!("row {i} has a zero or undefined normalisation factor")));
    }
    let mut out = x.clone();
    for j in 0..x.ncols() {
        for (v, f) in out.col_mut(j).iter_mut().zip(&factors) {
            *v /= f;
        }
    }
    Ok((out, factors))
}

/// Missing-value imputation, per column.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Impute {
    /// Half of the column's smallest observed value (a common choice for
    /// values below the detection limit).
    HalfMinimum,
    ColumnMean,
    ColumnMedian,
    Constant(f64),
}

/// Replace missing values. Columns with no observed value get 0 (or the
/// constant).
pub fn impute(x: &Mat, method: Impute) -> Mat {
    let mut out = x.clone();
    for j in 0..x.ncols() {
        let obs: Vec<f64> = x.col(j).iter().copied().filter(|v| !v.is_nan()).collect();
        if obs.len() == x.nrows() {
            continue;
        }
        let fill = match method {
            Impute::Constant(c) => c,
            _ if obs.is_empty() => 0.0,
            Impute::HalfMinimum => obs.iter().copied().fold(f64::INFINITY, f64::min) / 2.0,
            Impute::ColumnMean => obs.iter().sum::<f64>() / obs.len() as f64,
            Impute::ColumnMedian => median(&obs),
        };
        out.col_mut(j).iter_mut().filter(|v| v.is_nan()).for_each(|v| *v = fill);
    }
    out
}

/// Median of a slice (NaN-free), `NaN` if empty.
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_variants() {
        let x = Mat::from_rows(&[[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [6.0, 5.0]]).unwrap();
        let uv = ColumnScaler::fit(&x, Scaling::UnitVariance);
        assert!((uv.mean[0] - 3.0).abs() < 1e-12);
        assert!((uv.sd[0] - (14.0f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(uv.scale[1], 1.0, "constant column keeps divisor 1");
        let z = uv.transform(&x).unwrap();
        let (m, v) = mean_var(z.col(0));
        assert!(m.abs() < 1e-12 && (v - 1.0).abs() < 1e-12);
        assert!(z.col(1).iter().all(|&v| v == 0.0));
        let back = uv.inverse_transform(&z).unwrap();
        assert!((back.get(3, 0) - 6.0).abs() < 1e-12);
        let par = ColumnScaler::fit(&x, Scaling::Pareto);
        assert!((par.scale[0] - par.sd[0].sqrt()).abs() < 1e-12);
        assert_eq!(zero_variance_columns(&x), vec![1]);
    }

    #[test]
    fn missing_values() {
        let x = Mat::from_rows(&[[1.0, f64::NAN], [3.0, 4.0], [f64::NAN, 8.0]]).unwrap();
        let s = ColumnScaler::fit(&x, Scaling::Center);
        assert_eq!(s.mean, vec![2.0, 6.0]);
        let h = impute(&x, Impute::HalfMinimum);
        assert_eq!(h.get(2, 0), 0.5);
        assert_eq!(h.get(0, 1), 2.0);
    }

    #[test]
    fn row_normalisation() {
        let x = Mat::from_rows(&[[1.0, 1.0, 2.0], [2.0, 2.0, 4.0], [1.0, 2.0, 1.0]]).unwrap();
        let (n, f) = normalize_rows(&x, &RowNorm::Pqn { reference: None }).unwrap();
        // Rows 0 and 1 differ only by dilution.
        for j in 0..3 {
            assert!((n.get(0, j) - n.get(1, j)).abs() < 1e-12);
        }
        assert!((f[1] / f[0] - 2.0).abs() < 1e-12);
        let (t, _) = normalize_rows(&x, &RowNorm::TotalSum).unwrap();
        let s0: f64 = t.row(0).iter().sum();
        let s2: f64 = t.row(2).iter().sum();
        assert!((s0 - s2).abs() < 1e-12);
    }

    #[test]
    fn log10_zero_is_one() {
        let x = Mat::from_rows(&[[0.0, 100.0]]).unwrap();
        let l = LogTransform::log10().apply(&x).unwrap();
        assert_eq!(l.row(0), vec![0.0, 2.0]);
        assert!(LogTransform::log10().apply(&Mat::from_rows(&[[-1.0]]).unwrap()).is_err());
    }
}
