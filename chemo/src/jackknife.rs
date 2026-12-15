//! Jack-knife uncertainty of model parameters from the models refitted
//! without each cross-validation segment (Efron and Gong 1983; Martens and
//! Martens 2000), as SIMCA reports for coefficients, loadings and VIP.
//!
//! With `G` segments and segment estimates `theta_g`, the variance is
//! `(G - 1) / G * sum_g (theta_g - c)^2`, centred on the full-model estimate
//! (`c = theta`, the modified jack-knife of Martens and Martens, default) or
//! on the mean of the segment estimates (Tukey). Intervals use Student's t
//! with `G - 1` degrees of freedom.

use crate::mat::Mat;
use crate::stats::t_quantile;
use crate::{ChemoError, Result};

/// Parameters of the models refitted without each cross-validation segment
/// (scaled data; loadings sign-aligned with the full model).
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SegmentModels {
    /// Regression coefficients for scaled data (`p x m`), one per segment.
    pub coefficients: Vec<Mat>,
    /// Predictive loadings (`p x A`), one per segment.
    pub loadings: Vec<Mat>,
    /// VIP (predictive VIP for OPLS), one per segment.
    pub vip: Vec<Vec<f64>>,
}

/// Centre of the jack-knife variance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Centre {
    /// The full-model estimate (Martens and Martens 2000).
    #[default]
    Full,
    /// The mean of the segment estimates (Tukey).
    Mean,
}

/// Jack-knife standard errors of a parameter matrix.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Jackknife {
    /// The full-model estimate.
    pub estimate: Mat,
    /// Standard errors, same shape as `estimate`.
    pub se: Mat,
    /// Number of segments `G`.
    pub segments: usize,
}

impl Jackknife {
    /// Jack-knife of `estimate` from per-segment estimates of the same shape.
    pub fn new(estimate: &Mat, per_segment: &[Mat], centre: Centre) -> Result<Jackknife> {
        let g = per_segment.len();
        if g < 2 {
            return Err(ChemoError::Param("a jack-knife needs at least two segments".into()));
        }
        let (r, c) = (estimate.nrows(), estimate.ncols());
        if per_segment.iter().any(|m| m.nrows() != r || m.ncols() != c) {
            return Err(ChemoError::Shape("segment estimates differ in shape from the estimate".into()));
        }
        let mut se = Mat::zeros(r, c);
        for j in 0..c {
            for i in 0..r {
                let centre = match centre {
                    Centre::Full => estimate.get(i, j),
                    Centre::Mean => per_segment.iter().map(|m| m.get(i, j)).sum::<f64>() / g as f64,
                };
                let ss: f64 = per_segment.iter().map(|m| (m.get(i, j) - centre).powi(2)).sum();
                se.set(i, j, ((g - 1) as f64 / g as f64 * ss).sqrt());
            }
        }
        Ok(Jackknife { estimate: estimate.clone(), se, segments: g })
    }

    /// Half-width of the `1 - alpha` confidence interval:
    /// `t(1 - alpha/2, G - 1) * se`.
    pub fn half_width(&self, alpha: f64) -> Mat {
        let t = t_quantile(1.0 - alpha / 2.0, (self.segments - 1) as f64);
        let mut h = self.se.clone();
        h.as_mut_slice().iter_mut().for_each(|v| *v *= t);
        h
    }

    /// Lower and upper `1 - alpha` confidence limits.
    pub fn interval(&self, alpha: f64) -> (Mat, Mat) {
        let h = self.half_width(alpha);
        let mut lo = self.estimate.clone();
        let mut hi = self.estimate.clone();
        for ((l, u), hw) in lo.as_mut_slice().iter_mut().zip(hi.as_mut_slice()).zip(h.as_slice()) {
            *l -= hw;
            *u += hw;
        }
        (lo, hi)
    }

    /// Whether each interval excludes zero.
    pub fn excludes_zero(&self, alpha: f64) -> Mat {
        let (lo, hi) = self.interval(alpha);
        let mut m = Mat::zeros(lo.nrows(), lo.ncols());
        for ((v, l), u) in m.as_mut_slice().iter_mut().zip(lo.as_slice()).zip(hi.as_slice()) {
            *v = if *l > 0.0 || *u < 0.0 { 1.0 } else { 0.0 };
        }
        m
    }

    /// Rescale rows and columns: element `(i, j)` of estimate and standard
    /// error is multiplied by `rows[i] * cols[j]` (for coefficients of
    /// unscaled data, `rows = 1 / x scale`, `cols = y scale`).
    pub fn rescaled(&self, rows: &[f64], cols: &[f64]) -> Jackknife {
        let mut out = self.clone();
        for j in 0..self.estimate.ncols() {
            for i in 0..self.estimate.nrows() {
                let f = rows[i] * cols[j];
                out.estimate.set(i, j, self.estimate.get(i, j) * f);
                out.se.set(i, j, self.se.get(i, j) * f.abs());
            }
        }
        out
    }
}

/// Flip the columns of `m` whose dot product with the same column of
/// `reference` is negative.
pub(crate) fn align_signs(m: &mut Mat, reference: &Mat) {
    for a in 0..m.ncols().min(reference.ncols()) {
        let d: f64 = m.col(a).iter().zip(reference.col(a)).map(|(x, y)| x * y).sum();
        if d < 0.0 {
            m.col_mut(a).iter_mut().for_each(|v| *v = -*v);
        }
    }
}

fn segments(s: &Option<SegmentModels>) -> Result<&SegmentModels> {
    s.as_ref().ok_or_else(|| ChemoError::Param("model has no cross-validation".into()))
}

/// Jack-knife of coefficients for unscaled data from those for scaled data.
fn original(j: Jackknife, x: &crate::ColumnScaler, y: &crate::ColumnScaler) -> Jackknife {
    let rows: Vec<f64> = x.scale.iter().map(|s| 1.0 / s).collect();
    j.rescaled(&rows, &y.scale)
}

fn vip_jackknife(vip: &[f64], seg: &SegmentModels, centre: Centre) -> Result<Jackknife> {
    let col = |v: &[f64]| Mat::from_column(v);
    let per: Vec<Mat> = seg.vip.iter().map(|v| col(v)).collect();
    Jackknife::new(&col(vip), &per, centre)
}

impl crate::Pls {
    /// Jack-knife of the regression coefficients for scaled data (SIMCA's
    /// CoeffCS), `p x m`.
    pub fn coefficient_jackknife(&self, centre: Centre) -> Result<Jackknife> {
        Jackknife::new(&self.coefficients, &segments(&self.segment_models)?.coefficients, centre)
    }

    /// Jack-knife of the regression coefficients for unscaled data.
    pub fn coefficient_jackknife_original(&self, centre: Centre) -> Result<Jackknife> {
        Ok(original(self.coefficient_jackknife(centre)?, &self.x_scaler, &self.y_scaler))
    }

    /// Jack-knife of the X loadings, `p x A`.
    pub fn loading_jackknife(&self, centre: Centre) -> Result<Jackknife> {
        Jackknife::new(&self.loadings, &segments(&self.segment_models)?.loadings, centre)
    }

    /// Jack-knife of VIP (`p x 1`).
    pub fn vip_jackknife(&self, centre: Centre) -> Result<Jackknife> {
        vip_jackknife(&self.vip, segments(&self.segment_models)?, centre)
    }
}

impl crate::Opls {
    /// Jack-knife of the regression coefficients for scaled data, `p x m`.
    pub fn coefficient_jackknife(&self, centre: Centre) -> Result<Jackknife> {
        Jackknife::new(&self.scaled_coefficients(), &segments(&self.segment_models)?.coefficients, centre)
    }

    /// Jack-knife of the regression coefficients for unscaled data.
    pub fn coefficient_jackknife_original(&self, centre: Centre) -> Result<Jackknife> {
        Ok(original(self.coefficient_jackknife(centre)?, &self.x_scaler, &self.y_scaler))
    }

    /// Jack-knife of the predictive loadings, `p x A`.
    pub fn loading_jackknife(&self, centre: Centre) -> Result<Jackknife> {
        Jackknife::new(&self.loadings, &segments(&self.segment_models)?.loadings, centre)
    }

    /// Jack-knife of the predictive VIP (`p x 1`).
    pub fn vip_jackknife(&self, centre: Centre) -> Result<Jackknife> {
        vip_jackknife(&self.vip_pred, segments(&self.segment_models)?, centre)
    }
}
