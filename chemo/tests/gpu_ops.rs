//! GPU matrix-vector products against the CPU (`--features cuda`).
#![cfg(feature = "cuda")]

use chemo::gpu::GpuMat;
use chemo::{CsrMat, LinOp, Mat};

#[test]
fn gpu_products() {
    let x = Mat::from_rows(&[[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 5.0, 6.0], [0.0, 0.0, 7.0]]).unwrap();
    let (v, u) = ([1.0, -1.0, 0.5], [1.0, 2.0, -1.0, 0.5]);
    let cs = CsrMat::from_dense(&x).unwrap();
    let Ok(gd) = GpuMat::from_dense(&x, 0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let gs = GpuMat::from_sparse(&cs, 0).unwrap();
    for g in [gd, gs] {
        assert_eq!(g.mul(&v), cs.mul(&v));
        assert_eq!(g.tmul(&u), cs.tmul(&u));
    }
}
