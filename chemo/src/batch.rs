//! Batch evolution models (BEM) and batch level models (Wold, Kettaneh,
//! Friden and Holmberg 1998, "Modelling and diagnostics of batch processes
//! and analogous kinetic experiments").
//!
//! - Observation level: all time points of all batches are stacked and a PLS
//!   model of the process variables against maturity (time, conversion, ...)
//!   is fitted.
//! - Each batch's scores, predicted maturity, T2 and DModX trajectories are
//!   aligned by linear interpolation onto a common maturity grid (absolute
//!   maturity, or percent of each batch's own range).
//! - Control charts: mean and standard deviation over the training batches
//!   at each grid point, with limits `mean +- k sd`.
//! - Batch level: the aligned score trajectories are unfolded into one row
//!   per batch (grid points x components) for a PCA or PLS of whole batches.

use crate::diagnostics::LatentModel;
use crate::mat::Mat;
use crate::pca::{Pca, PcaOptions};
use crate::pls::{Pls, PlsOptions};
use crate::{ChemoError, Result};

/// How batches are put on a common maturity axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Alignment {
    /// Percent of each batch's own maturity range (0..1).
    #[default]
    Relative,
    /// Absolute maturity, over the range covered by all batches.
    Absolute,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BatchOptions {
    pub pls: PlsOptions,
    pub alignment: Alignment,
    /// Number of grid points of the aligned trajectories.
    pub grid_points: usize,
    /// Width of the control limits in standard deviations.
    pub limit_sd: f64,
}

impl Default for BatchOptions {
    fn default() -> Self {
        BatchOptions { pls: PlsOptions::default(), alignment: Alignment::Relative, grid_points: 100, limit_sd: 3.0 }
    }
}

/// Trajectories of one batch on the grid.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Trajectory {
    /// Scores, `grid x A`.
    pub scores: Mat,
    /// Predicted maturity.
    pub predicted: Vec<f64>,
    pub t2: Vec<f64>,
    pub dmodx: Vec<f64>,
}

/// Mean and standard deviation at each grid point.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Band {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
}

impl Band {
    fn from(series: &[&[f64]]) -> Band {
        let g = series[0].len();
        let nb = series.len() as f64;
        let mean: Vec<f64> = (0..g).map(|k| series.iter().map(|s| s[k]).sum::<f64>() / nb).collect();
        let sd = (0..g)
            .map(|k| (series.iter().map(|s| (s[k] - mean[k]).powi(2)).sum::<f64>() / (nb - 1.0).max(1.0)).sqrt())
            .collect();
        Band { mean, sd }
    }

    pub fn lower(&self, k: f64) -> Vec<f64> {
        self.mean.iter().zip(&self.sd).map(|(m, s)| m - k * s).collect()
    }

    pub fn upper(&self, k: f64) -> Vec<f64> {
        self.mean.iter().zip(&self.sd).map(|(m, s)| m + k * s).collect()
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BatchEvolution {
    /// Observation-level PLS of the variables on maturity.
    pub model: Pls,
    pub alignment: Alignment,
    /// Maturity grid (absolute values, or fractions for relative alignment).
    pub grid: Vec<f64>,
    /// Aligned trajectories of the training batches.
    pub trajectories: Vec<Trajectory>,
    /// Control bands per score component, and for predicted maturity, T2 and
    /// DModX.
    pub score_bands: Vec<Band>,
    pub predicted_band: Band,
    pub t2_band: Band,
    pub dmodx_band: Band,
    pub limit_sd: f64,
}

/// Monitoring result for one batch.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BatchMonitor {
    pub trajectory: Trajectory,
    /// Grid points where a score (any component) is outside its band.
    pub score_alarms: Vec<usize>,
    /// Grid points where DModX exceeds the upper band.
    pub dmodx_alarms: Vec<usize>,
    /// Grid points where T2 exceeds the upper band.
    pub t2_alarms: Vec<usize>,
}

/// Linear interpolation of `(x, y)` (x increasing after sorting) at `g`.
fn interp(x: &[f64], y: &[f64], g: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let xs: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
    let ys: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
    g.iter()
        .map(|&v| {
            if v <= xs[0] {
                return ys[0];
            }
            if v >= xs[xs.len() - 1] {
                return ys[ys.len() - 1];
            }
            let k = xs.partition_point(|&a| a <= v).max(1);
            let (x0, x1, y0, y1) = (xs[k - 1], xs[k], ys[k - 1], ys[k]);
            if x1 > x0 {
                y0 + (y1 - y0) * (v - x0) / (x1 - x0)
            } else {
                y0
            }
        })
        .collect()
}

impl BatchEvolution {
    /// Fit on training batches: `batches[b]` is a `time x variables` matrix
    /// and `maturity[b]` gives the maturity of each of its rows.
    pub fn fit(batches: &[Mat], maturity: &[Vec<f64>], opts: &BatchOptions) -> Result<BatchEvolution> {
        if batches.len() < 2 || batches.len() != maturity.len() {
            return Err(ChemoError::Param("need at least two batches, each with a maturity vector".into()));
        }
        let p = batches[0].ncols();
        for (b, m) in batches.iter().zip(maturity) {
            if b.ncols() != p || b.nrows() != m.len() || b.nrows() < 2 {
                return Err(ChemoError::Shape("each batch needs the same variables and one maturity per row".into()));
            }
        }
        let rows: Vec<Vec<f64>> = batches.iter().flat_map(|b| (0..b.nrows()).map(move |i| b.row(i))).collect();
        let x = Mat::from_rows(&rows)?;
        let y = Mat::from_column(&maturity.concat());
        let model = Pls::fit(&x, &y, &opts.pls)?;
        let grid = match opts.alignment {
            Alignment::Relative => (0..opts.grid_points).map(|k| k as f64 / (opts.grid_points - 1) as f64).collect(),
            Alignment::Absolute => {
                let lo = maturity
                    .iter()
                    .map(|m| m.iter().copied().fold(f64::INFINITY, f64::min))
                    .fold(f64::NEG_INFINITY, f64::max);
                let hi = maturity
                    .iter()
                    .map(|m| m.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                    .fold(f64::INFINITY, f64::min);
                if hi.is_nan() || lo.is_nan() || hi <= lo {
                    return Err(ChemoError::Param("batches share no maturity range".into()));
                }
                (0..opts.grid_points).map(|k| lo + (hi - lo) * k as f64 / (opts.grid_points - 1) as f64).collect()
            }
        };
        let mut be = BatchEvolution {
            model,
            alignment: opts.alignment,
            grid,
            trajectories: vec![],
            score_bands: vec![],
            predicted_band: Band { mean: vec![], sd: vec![] },
            t2_band: Band { mean: vec![], sd: vec![] },
            dmodx_band: Band { mean: vec![], sd: vec![] },
            limit_sd: opts.limit_sd,
        };
        let trajectories: Result<Vec<Trajectory>> =
            batches.iter().zip(maturity).map(|(b, m)| be.trajectory(b, m)).collect();
        be.trajectories = trajectories?;
        let tr = &be.trajectories;
        be.score_bands = (0..be.model.n_components())
            .map(|a| Band::from(&tr.iter().map(|t| t.scores.col(a)).collect::<Vec<_>>()))
            .collect();
        be.predicted_band = Band::from(&tr.iter().map(|t| t.predicted.as_slice()).collect::<Vec<_>>());
        be.t2_band = Band::from(&tr.iter().map(|t| t.t2.as_slice()).collect::<Vec<_>>());
        be.dmodx_band = Band::from(&tr.iter().map(|t| t.dmodx.as_slice()).collect::<Vec<_>>());
        Ok(be)
    }

    fn axis(&self, maturity: &[f64]) -> Vec<f64> {
        match self.alignment {
            Alignment::Absolute => maturity.to_vec(),
            Alignment::Relative => {
                let lo = maturity.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = maturity.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                maturity.iter().map(|m| if hi > lo { (m - lo) / (hi - lo) } else { 0.0 }).collect()
            }
        }
    }

    /// Aligned trajectory of one batch.
    pub fn trajectory(&self, batch: &Mat, maturity: &[f64]) -> Result<Trajectory> {
        if batch.nrows() != maturity.len() {
            return Err(ChemoError::Shape("one maturity value per row is needed".into()));
        }
        let proj = self.model.project(batch)?;
        let pred = self.model.predict(batch)?;
        let t2 = self.model.hotelling_t2_of(&proj);
        let dmodx = self.model.dmodx_of(&proj);
        let ax = self.axis(maturity);
        let mut scores = Mat::empty(self.grid.len());
        for a in 0..proj.scores.ncols() {
            scores.push_col(&interp(&ax, proj.scores.col(a), &self.grid));
        }
        Ok(Trajectory {
            scores,
            predicted: interp(&ax, pred.col(0), &self.grid),
            t2: interp(&ax, &t2, &self.grid),
            dmodx: interp(&ax, &dmodx, &self.grid),
        })
    }

    /// Project a new batch and flag grid points outside the control limits.
    pub fn monitor(&self, batch: &Mat, maturity: &[f64]) -> Result<BatchMonitor> {
        let tr = self.trajectory(batch, maturity)?;
        let k = self.limit_sd;
        let score_alarms = (0..self.grid.len())
            .filter(|&g| {
                self.score_bands.iter().enumerate().any(|(a, b)| {
                    let v = tr.scores.get(g, a);
                    v < b.mean[g] - k * b.sd[g] || v > b.mean[g] + k * b.sd[g]
                })
            })
            .collect();
        let over = |v: &[f64], b: &Band| (0..v.len()).filter(|&g| v[g] > b.mean[g] + k * b.sd[g]).collect::<Vec<_>>();
        Ok(BatchMonitor {
            dmodx_alarms: over(&tr.dmodx, &self.dmodx_band),
            t2_alarms: over(&tr.t2, &self.t2_band),
            score_alarms,
            trajectory: tr,
        })
    }

    /// Unfolded aligned score trajectories: one row per batch, columns
    /// ordered component-major (`t1` at every grid point, then `t2`, ...).
    pub fn unfold(trajectories: &[Trajectory]) -> Result<Mat> {
        let rows: Vec<Vec<f64>> = trajectories
            .iter()
            .map(|t| (0..t.scores.ncols()).flat_map(|a| t.scores.col(a).to_vec()).collect())
            .collect();
        Mat::from_rows(&rows)
    }

    /// Batch level PCA of the training batches' unfolded trajectories,
    /// optionally with extra batch-level variables (initial conditions,
    /// ...) appended as columns.
    pub fn batch_level_pca(&self, extra: Option<&Mat>, opts: &PcaOptions) -> Result<Pca> {
        Pca::fit(&self.batch_level_matrix(extra)?, opts)
    }

    /// Batch level PLS against batch quality `y`.
    pub fn batch_level_pls(&self, extra: Option<&Mat>, y: &Mat, opts: &PlsOptions) -> Result<Pls> {
        Pls::fit(&self.batch_level_matrix(extra)?, y, opts)
    }

    pub fn batch_level_matrix(&self, extra: Option<&Mat>) -> Result<Mat> {
        let mut z = Self::unfold(&self.trajectories)?;
        if let Some(e) = extra {
            if e.nrows() != z.nrows() {
                return Err(ChemoError::Shape("one row of extra variables per batch is needed".into()));
            }
            for j in 0..e.ncols() {
                z.push_col(e.col(j));
            }
        }
        Ok(z)
    }
}
