//! Timing of the sparse VST on single-cell-like counts.
//! `cargo run --release -p massrust-chemo --example vst_bench -- [cells] [genes]`

#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use chemo::stats::Rng;
use chemo::{CsrMat, SizeFactors, Vst};

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("number")).collect();
    let (n, p) = (a.first().copied().unwrap_or(20_000), a.get(1).copied().unwrap_or(5_000));
    let mut r = Rng::new(1);
    let depth: Vec<f64> = (0..n).map(|_| (0.5 * r.normal()).exp()).collect();
    let mean: Vec<f64> = (0..p).map(|_| (1.5 * r.normal() - 2.0).exp()).collect();
    let t0 = Instant::now();
    let mut trip = vec![];
    for i in 0..n {
        for j in 0..p {
            // Gamma-Poisson with dispersion 0.2 + 1/mu-ish noise via a log-normal rate.
            let lam = depth[i] * mean[j] * (0.45 * r.normal()).exp();
            if lam < 1e-3 && r.uniform() > lam {
                continue;
            }
            let (l, mut k, mut q) = ((-lam).exp(), 0.0, 1.0);
            loop {
                q *= r.uniform();
                if q <= l {
                    break;
                }
                k += 1.0;
            }
            if k > 0.0 {
                trip.push((i, j, k));
            }
        }
    }
    let x = CsrMat::from_triplets(n, p, &trip).unwrap();
    drop(trip);
    println!(
        "{n} x {p}, nnz {} ({:.1}%), generated in {:.1} s",
        x.nnz(),
        100.0 * x.nnz() as f64 / (n * p) as f64,
        t0.elapsed().as_secs_f64()
    );
    let t0 = Instant::now();
    let v = Vst::fit_sparse(&x, SizeFactors::PosCounts).unwrap();
    println!(
        "fit_sparse {:.2} s (trend a0 {:.4}, a1 {:.4})",
        t0.elapsed().as_secs_f64(),
        v.asymptotic,
        v.extra_poisson
    );
    let t0 = Instant::now();
    let y = v.transform_sparse(&x).unwrap();
    println!("transform_sparse {:.2} s, nnz {}", t0.elapsed().as_secs_f64(), y.nnz());
}
