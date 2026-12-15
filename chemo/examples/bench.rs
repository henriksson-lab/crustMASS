//! Timing of PCA and OPLS on large dense and sparse matrices, on the CPU
//! and (with `--features cuda`) the GPU.
//!
//! `cargo run --release -p massrust-chemo --example bench [--features cuda] -- [scale]`
//!
//! `scale` (default 1) multiplies the number of rows.

#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use chemo::stats::Rng;
use chemo::{CsrMat, Data, Mat, Opls, OplsOptions, Pca, PcaOptions};

fn dense(n: usize, p: usize, seed: u64) -> (Mat, Vec<f64>) {
    let mut r = Rng::new(seed);
    let k = 5;
    let t: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| r.normal()).collect()).collect();
    let l: Vec<Vec<f64>> = (0..k).map(|_| (0..p).map(|_| r.normal()).collect()).collect();
    let mut data = vec![0.0; n * p];
    for j in 0..p {
        for i in 0..n {
            data[j * n + i] = 10.0 + (0..k).map(|a| t[a][i] * l[a][j]).sum::<f64>() + r.normal();
        }
    }
    let y = t[1].iter().map(|v| v + 0.3 * r.normal()).collect();
    (Mat::from_col_major(n, p, data).unwrap(), y)
}

fn sparse(n: usize, p: usize, density: f64, seed: u64) -> (CsrMat, Vec<f64>) {
    let mut r = Rng::new(seed);
    let t: Vec<f64> = (0..n).map(|_| r.normal()).collect();
    let l: Vec<f64> = (0..p).map(|_| r.normal()).collect();
    let mut trip = Vec::with_capacity((n as f64 * p as f64 * density * 1.1) as usize);
    for i in 0..n {
        for j in 0..p {
            if r.uniform() < density {
                trip.push((i, j, (3.0 + t[i] * l[j] + r.normal()).abs()));
            }
        }
    }
    let y = t.iter().map(|v| v + 0.3 * r.normal()).collect();
    (CsrMat::from_triplets(n, p, &trip).unwrap(), y)
}

fn time<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let t0 = Instant::now();
    let r = f();
    println!("{label:<44} {:>9.3} s", t0.elapsed().as_secs_f64());
    r
}

fn run<D: Data>(name: &str, x: &D, y: &[f64]) {
    let pca = PcaOptions { n_components: Some(5), folds: None, ..Default::default() };
    let m = time(&format!("{name}: PCA 5 comp"), || Pca::fit(x, &pca).unwrap());
    println!("    iterations {:?}, variance {:.1?}", m.iterations, m.variance);
    let pca_cv = PcaOptions { n_components: Some(3), ..Default::default() };
    time(&format!("{name}: PCA 3 comp, 7-fold CV"), || Pca::fit(x, &pca_cv).unwrap());
    let oo = OplsOptions { n_ortho: Some(2), ..Default::default() };
    time(&format!("{name}: OPLS 1+2, 7-fold CV"), || Opls::fit(x, y, &oo).unwrap());
}

fn main() {
    let scale: usize = std::env::args().nth(1).map_or(1, |s| s.parse().expect("scale"));
    println!("threads: {}", rayon::current_num_threads());
    let (n, p) = (1000 * scale, 5000);
    let (x, y) = time(&format!("generate dense {n} x {p}"), || dense(n, p, 1));
    run("dense CPU", &x, &y);
    #[cfg(feature = "cuda")]
    {
        let g = time("upload dense", || chemo::gpu::GpuMat::from_dense(&x, 0).unwrap());
        run("dense GPU", &g, &y);
    }
    drop(x);
    let (n, p, d) = (20_000 * scale, 20_000, 0.01);
    let (xs, ys) = time(&format!("generate sparse {n} x {p}, density {d}"), || sparse(n, p, d, 2));
    println!("nnz {}", xs.nnz());
    run("sparse CPU", &xs, &ys);
    #[cfg(feature = "cuda")]
    {
        let g = time("upload sparse", || chemo::gpu::GpuMat::from_sparse(&xs, 0).unwrap());
        run("sparse GPU", &g, &ys);
    }
}
