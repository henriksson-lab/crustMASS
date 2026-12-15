//! Batch evolution models: no open reference implementation exists (SIMCA's
//! is proprietary), so these tests check the parts specific to batch
//! modelling against their definitions. The observation-level PLS itself is
//! validated against ropls in `tests/ropls.rs`.

#![allow(clippy::needless_range_loop)]

use chemo::batch::{Alignment, BatchEvolution, BatchOptions};
use chemo::stats::Rng;
use chemo::{LatentModel, Mat, Pls, PlsOptions};

/// `nb` batches of `len` time points with 4 variables following maturity.
fn batches(nb: usize, len: usize, seed: u64) -> (Vec<Mat>, Vec<Vec<f64>>) {
    let mut r = Rng::new(seed);
    let (mut xs, mut ms) = (vec![], vec![]);
    for b in 0..nb {
        let speed = 1.0 + 0.1 * b as f64;
        let rows: Vec<Vec<f64>> = (0..len)
            .map(|k| {
                let tm = k as f64 / (len - 1) as f64;
                let v = [tm * 10.0 * speed, (tm * 3.0).sin() * 4.0, 2.0 - tm * 5.0, tm * tm * 6.0];
                v.iter().map(|a| a + 0.2 * r.normal()).collect()
            })
            .collect();
        xs.push(Mat::from_rows(&rows).unwrap());
        ms.push((0..len).map(|k| k as f64).collect());
    }
    (xs, ms)
}

fn opts(grid_points: usize, alignment: Alignment) -> BatchOptions {
    BatchOptions {
        pls: PlsOptions { n_components: Some(2), folds: None, ..Default::default() },
        alignment,
        grid_points,
        limit_sd: 3.0,
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn observation_level_model_is_the_pls_of_the_stacked_batches() {
    let (xs, ms) = batches(5, 20, 1);
    let be = BatchEvolution::fit(&xs, &ms, &opts(20, Alignment::Relative)).unwrap();
    let rows: Vec<Vec<f64>> = xs.iter().flat_map(|b| (0..b.nrows()).map(move |i| b.row(i))).collect();
    let pls = Pls::fit(
        &Mat::from_rows(&rows).unwrap(),
        &Mat::from_column(&ms.concat()),
        &PlsOptions { n_components: Some(2), folds: None, ..Default::default() },
    )
    .unwrap();
    assert!(max_abs_diff(be.model.scores.as_slice(), pls.scores.as_slice()) < 1e-12);
}

#[test]
fn trajectories_on_the_observation_grid_are_the_model_values() {
    // Equal lengths and a grid on the observation times: alignment is the
    // identity, so trajectories are the model's own scores, predictions and
    // T2 of each batch's rows.
    let len = 20;
    let (xs, ms) = batches(5, len, 2);
    for alignment in [Alignment::Relative, Alignment::Absolute] {
        let be = BatchEvolution::fit(&xs, &ms, &opts(len, alignment)).unwrap();
        let fitted = be.model.fitted();
        let t2 = be.model.hotelling_t2();
        for (b, tr) in be.trajectories.iter().enumerate() {
            let rows: Vec<usize> = (b * len..(b + 1) * len).collect();
            for a in 0..2 {
                let want: Vec<f64> = rows.iter().map(|&i| be.model.scores.get(i, a)).collect();
                assert!(max_abs_diff(tr.scores.col(a), &want) < 1e-9, "{alignment:?} batch {b} t{}", a + 1);
            }
            let want: Vec<f64> = rows.iter().map(|&i| fitted.get(i, 0)).collect();
            assert!(max_abs_diff(&tr.predicted, &want) < 1e-9);
            let want: Vec<f64> = rows.iter().map(|&i| t2[i]).collect();
            assert!(max_abs_diff(&tr.t2, &want) < 1e-9);
            let proj = be.model.project(&xs[b]).unwrap();
            assert!(max_abs_diff(&tr.dmodx, &be.model.dmodx_of(&proj)) < 1e-9);
        }
    }
}

#[test]
fn alignment_interpolates_linearly() {
    // A grid with points halfway between observations gives the averages of
    // neighbouring values; relative alignment maps batches of different
    // length and maturity range onto the same 0..1 axis.
    let len = 11;
    let (mut xs, mut ms) = batches(4, len, 3);
    ms[1] = ms[1].iter().map(|m| 100.0 + 3.0 * m).collect();
    let be = BatchEvolution::fit(&xs, &ms, &opts(2 * len - 1, Alignment::Relative)).unwrap();
    for b in 0..4 {
        let proj = be.model.project(&xs[b]).unwrap();
        let tr = &be.trajectories[b];
        for k in 0..len - 1 {
            let mid = 0.5 * (proj.scores.get(k, 0) + proj.scores.get(k + 1, 0));
            assert!((tr.scores.get(2 * k + 1, 0) - mid).abs() < 1e-9);
            assert!((tr.scores.get(2 * k, 0) - proj.scores.get(k, 0)).abs() < 1e-9);
        }
    }
    // A longer batch sampled twice as densely gives the same trajectory at
    // the shared time points.
    let dense_rows: Vec<Vec<f64>> = (0..2 * len - 1)
        .map(|k| {
            let (i, j) = (k / 2, k.div_ceil(2));
            (0..4).map(|v| 0.5 * (xs[0].get(i, v) + xs[0].get(j.min(len - 1), v))).collect()
        })
        .collect();
    xs.push(Mat::from_rows(&dense_rows).unwrap());
    ms.push((0..2 * len - 1).map(|k| k as f64 / 2.0).collect());
    let tr = be.trajectory(&xs[4], &ms[4]).unwrap();
    for k in (0..2 * len - 1).step_by(2) {
        assert!((tr.scores.get(k, 0) - be.trajectories[0].scores.get(k, 0)).abs() < 1e-9);
    }
}

#[test]
fn control_bands_and_unfolding_follow_their_definitions() {
    let (xs, ms) = batches(6, 15, 4);
    let be = BatchEvolution::fit(&xs, &ms, &opts(30, Alignment::Relative)).unwrap();
    let nb = be.trajectories.len() as f64;
    for g in 0..30 {
        let v: Vec<f64> = be.trajectories.iter().map(|t| t.scores.get(g, 1)).collect();
        let mean = v.iter().sum::<f64>() / nb;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (nb - 1.0)).sqrt();
        assert!((be.score_bands[1].mean[g] - mean).abs() < 1e-12);
        assert!((be.score_bands[1].sd[g] - sd).abs() < 1e-12);
        let dm: Vec<f64> = be.trajectories.iter().map(|t| t.dmodx[g]).collect();
        assert!((be.dmodx_band.mean[g] - dm.iter().sum::<f64>() / nb).abs() < 1e-12);
    }
    let z = be.batch_level_matrix(None).unwrap();
    assert_eq!((z.nrows(), z.ncols()), (6, 60));
    for b in 0..6 {
        for g in 0..30 {
            assert_eq!(z.get(b, g), be.trajectories[b].scores.get(g, 0));
            assert_eq!(z.get(b, 30 + g), be.trajectories[b].scores.get(g, 1));
        }
    }
    let extra = Mat::from_column(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(be.batch_level_matrix(Some(&extra)).unwrap().col(60), extra.col(0));
    // A training batch replayed through monitor() reproduces its trajectory.
    let m = be.monitor(&xs[2], &ms[2]).unwrap();
    assert!(max_abs_diff(m.trajectory.scores.as_slice(), be.trajectories[2].scores.as_slice()) < 1e-12);
}
