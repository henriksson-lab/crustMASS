//! CUDA backend (feature `cuda`): a matrix kept on the GPU, dense (cuBLAS
//! `gemv`) or sparse CSR (cuSPARSE `SpMV`).
//!
//! [`GpuMat`] implements [`LinOp`], so it plugs into [`ImplicitKernel`] like
//! a sparse matrix: every model (PCA, PLS, OPLS, O2PLS), cross-validation and
//! diagnostic runs unchanged, with the products `X v` and `X'u` on the
//! device and the small vector work on the host. One-off statistics (column
//! sums, row sums of squares, dense rows for cross-validation) use a host
//! copy of the matrix. Products are serialised through one CUDA stream.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use cudarc::cublas::sys as blas;
use cudarc::cusparse::sys as sp;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

use crate::kernel::{mean_var_from_sums, Data, ImplicitKernel, LinOp};
use crate::mat::{Mat, MissingScores};
use crate::preprocess::ColumnScaler;
use crate::sparse::CsrMat;
use crate::{ChemoError, Result};

fn err<E: std::fmt::Debug>(what: &str) -> impl FnOnce(E) -> ChemoError + '_ {
    move |e| ChemoError::Backend(format!("{what}: {e:?}"))
}

enum Storage {
    Dense {
        a: CudaSlice<f64>,
    },
    /// `X` and `X'` both as CSR, so that both products are forward SpMV
    /// (the transposed SpMV of cuSPARSE is several times slower).
    Csr {
        handle: sp::cusparseHandle_t,
        fwd: DevCsr,
        tr: DevCsr,
    },
}

/// A CSR matrix on the device with its SpMV workspace.
struct DevCsr {
    descr: sp::cusparseSpMatDescr_t,
    _values: CudaSlice<f64>,
    _cols: CudaSlice<i32>,
    _rows: CudaSlice<i32>,
    ws: CudaSlice<u8>,
}

struct Device {
    stream: Arc<CudaStream>,
    blas: blas::cublasHandle_t,
    storage: Storage,
    dx: CudaSlice<f64>,
    dy: CudaSlice<f64>,
}

// The raw handles are only used under the mutex in `Inner`.
unsafe impl Send for Device {}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            if let Storage::Csr { handle, fwd, tr } = &self.storage {
                sp::cusparseDestroySpMat(fwd.descr);
                sp::cusparseDestroySpMat(tr.descr);
                sp::cusparseDestroy(*handle);
            }
            blas::cublasDestroy_v2(self.blas);
        }
    }
}

enum Host {
    Dense(Mat),
    Sparse(CsrMat),
}

struct Inner {
    n: usize,
    p: usize,
    host: Host,
    dev: Mutex<Device>,
}

/// Stream, cuBLAS handle and the two vector buffers of a new device.
type DeviceParts = (Arc<CudaStream>, blas::cublasHandle_t, CudaSlice<f64>, CudaSlice<f64>);

/// A matrix on the GPU (cheap to clone; shared storage).
#[derive(Clone)]
pub struct GpuMat {
    inner: Arc<Inner>,
}

fn ptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    let (p, _g) = s.device_ptr(stream);
    p
}

fn ptr_mut<T>(s: &mut CudaSlice<T>, stream: &CudaStream) -> u64 {
    let (p, _g) = s.device_ptr_mut(stream);
    p
}

unsafe fn dn_vec(len: usize, p: u64) -> std::result::Result<sp::cusparseDnVecDescr_t, sp::cusparseStatus_t> {
    let mut v = std::mem::MaybeUninit::uninit();
    let s = sp::cusparseCreateDnVec(v.as_mut_ptr(), len as i64, p as *mut _, sp::cudaDataType::CUDA_R_64F);
    if s != sp::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS {
        return Err(s);
    }
    Ok(v.assume_init())
}

unsafe fn spmv(
    handle: sp::cusparseHandle_t,
    descr: sp::cusparseSpMatDescr_t,
    op: sp::cusparseOperation_t,
    x: (u64, usize),
    y: (u64, usize),
    ws: Option<u64>,
) -> std::result::Result<usize, sp::cusparseStatus_t> {
    let (alpha, beta) = (1.0f64, 0.0f64);
    let vx = dn_vec(x.1, x.0)?;
    let vy = dn_vec(y.1, y.0)?;
    let alg = sp::cusparseSpMVAlg_t::CUSPARSE_SPMV_ALG_DEFAULT;
    let ty = sp::cudaDataType::CUDA_R_64F;
    let a = &alpha as *const f64 as *const _;
    let b = &beta as *const f64 as *const _;
    let r = match ws {
        None => {
            let mut size = 0usize;
            let s = sp::cusparseSpMV_bufferSize(handle, op, a, descr, vx, b, vy, ty, alg, &mut size);
            if s == sp::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS {
                Ok(size)
            } else {
                Err(s)
            }
        }
        Some(w) => {
            let s = sp::cusparseSpMV(handle, op, a, descr, vx, b, vy, ty, alg, w as *mut _);
            if s == sp::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS {
                Ok(0)
            } else {
                Err(s)
            }
        }
    };
    sp::cusparseDestroyDnVec(vx);
    sp::cusparseDestroyDnVec(vy);
    r
}

impl GpuMat {
    fn device(n: usize, p: usize, device: usize) -> Result<DeviceParts> {
        let ctx = CudaContext::new(device).map_err(err("CUDA context"))?;
        let stream = ctx.default_stream();
        let handle = cudarc::cublas::result::create_handle().map_err(err("cublasCreate"))?;
        unsafe {
            let s = blas::cublasSetStream_v2(handle, stream.cu_stream() as _);
            if s != blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(ChemoError::Backend(format!("cublasSetStream: {s:?}")));
            }
        }
        let m = n.max(p).max(1);
        let dx = stream.alloc_zeros::<f64>(m).map_err(err("alloc"))?;
        let dy = stream.alloc_zeros::<f64>(m).map_err(err("alloc"))?;
        Ok((stream, handle, dx, dy))
    }

    /// Upload a dense matrix (no missing values) to GPU `device`.
    pub fn from_dense(x: &Mat, device: usize) -> Result<GpuMat> {
        if x.has_missing() {
            return Err(ChemoError::Param("GPU matrices cannot hold missing values".into()));
        }
        if x.as_slice().iter().any(|v| v.is_infinite()) {
            return Err(ChemoError::Domain("X has infinite values".into()));
        }
        let (n, p) = (x.nrows(), x.ncols());
        let (stream, handle, dx, dy) = Self::device(n, p, device)?;
        let a = stream.clone_htod(x.as_slice()).map_err(err("upload"))?;
        let dev = Device { stream, blas: handle, storage: Storage::Dense { a }, dx, dy };
        Ok(GpuMat { inner: Arc::new(Inner { n, p, host: Host::Dense(x.clone()), dev: Mutex::new(dev) }) })
    }

    /// Upload a sparse matrix to GPU `device` (with its transpose: twice the
    /// device memory of the matrix).
    pub fn from_sparse(x: &CsrMat, device: usize) -> Result<GpuMat> {
        let (n, p) = (LinOp::nrows(x), LinOp::ncols(x));
        if x.nnz() > i32::MAX as usize || p > i32::MAX as usize || n > i32::MAX as usize {
            return Err(ChemoError::Param("matrix too large for 32-bit cuSPARSE indices".into()));
        }
        let (stream, handle, mut dx, mut dy) = Self::device(n, p, device)?;
        let sh = cudarc::cusparse::result::create().map_err(err("cusparseCreate"))?;
        let s = unsafe { sp::cusparseSetStream(sh, stream.cu_stream() as _) };
        if s != sp::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS {
            unsafe { sp::cusparseDestroy(sh) };
            return Err(ChemoError::Backend(format!("cusparseSetStream: {s:?}")));
        }
        let (px, py) = (ptr_mut(&mut dx, &stream), ptr_mut(&mut dy, &stream));
        let fwd = Self::upload_csr(&stream, sh, x, (px, py));
        let tr = fwd.and_then(|f| Ok((f, Self::upload_csr(&stream, sh, &x.transpose(), (px, py))?)));
        let (fwd, tr) = match tr {
            Ok(v) => v,
            Err(e) => {
                unsafe { sp::cusparseDestroy(sh) };
                return Err(e);
            }
        };
        let storage = Storage::Csr { handle: sh, fwd, tr };
        let dev = Device { stream, blas: handle, storage, dx, dy };
        Ok(GpuMat { inner: Arc::new(Inner { n, p, host: Host::Sparse(x.clone()), dev: Mutex::new(dev) }) })
    }

    /// Upload one CSR matrix and size its forward SpMV workspace, using the
    /// vector buffers `(px, py)` for the size query.
    fn upload_csr(stream: &Arc<CudaStream>, sh: sp::cusparseHandle_t, x: &CsrMat, bufs: (u64, u64)) -> Result<DevCsr> {
        let (n, p) = (LinOp::nrows(x), LinOp::ncols(x));
        let rows: Vec<i32> = x.indptr().iter().map(|&v| v as i32).collect();
        let cols: Vec<i32> = x.indices().iter().map(|&v| v as i32).collect();
        let d_rows = stream.clone_htod(&rows).map_err(err("upload"))?;
        let d_cols = stream.clone_htod(&cols).map_err(err("upload"))?;
        let d_vals = stream.clone_htod(x.values()).map_err(err("upload"))?;
        let descr = unsafe {
            let mut d = std::mem::MaybeUninit::uninit();
            let s = sp::cusparseCreateCsr(
                d.as_mut_ptr(),
                n as i64,
                p as i64,
                x.nnz() as i64,
                ptr(&d_rows, stream) as *mut _,
                ptr(&d_cols, stream) as *mut _,
                ptr(&d_vals, stream) as *mut _,
                sp::cusparseIndexType_t::CUSPARSE_INDEX_32I,
                sp::cusparseIndexType_t::CUSPARSE_INDEX_32I,
                sp::cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO,
                sp::cudaDataType::CUDA_R_64F,
            );
            if s != sp::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS {
                return Err(ChemoError::Backend(format!("cusparseCreateCsr: {s:?}")));
            }
            d.assume_init()
        };
        let op_n = sp::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
        let size = unsafe { spmv(sh, descr, op_n, (bufs.0, p), (bufs.1, n), None) };
        let size = match size {
            Ok(s) => s,
            Err(e) => {
                unsafe { sp::cusparseDestroySpMat(descr) };
                return Err(ChemoError::Backend(format!("SpMV buffer: {e:?}")));
            }
        };
        let ws = match stream.alloc_zeros::<u8>(size.max(1)) {
            Ok(w) => w,
            Err(e) => {
                unsafe { sp::cusparseDestroySpMat(descr) };
                return Err(ChemoError::Backend(format!("alloc: {e:?}")));
            }
        };
        Ok(DevCsr { descr, _values: d_vals, _cols: d_cols, _rows: d_rows, ws })
    }

    /// `y = op(X) v` on the device.
    fn apply(&self, v: &[f64], transpose: bool) -> Vec<f64> {
        let (n, p) = (self.inner.n, self.inner.p);
        let (len_in, len_out) = if transpose { (n, p) } else { (p, n) };
        assert_eq!(v.len(), len_in, "vector length");
        let mut dev = self.inner.dev.lock().expect("GPU mutex poisoned");
        let d = &mut *dev;
        let stream = d.stream.clone();
        stream.memcpy_htod(v, &mut d.dx.slice_mut(0..len_in)).expect("upload vector");
        let px = ptr(&d.dx, &stream);
        let py = ptr_mut(&mut d.dy, &stream);
        match &mut d.storage {
            Storage::Dense { a } => {
                let pa = ptr(a, &stream);
                let (alpha, beta) = (1.0f64, 0.0f64);
                let op =
                    if transpose { blas::cublasOperation_t::CUBLAS_OP_T } else { blas::cublasOperation_t::CUBLAS_OP_N };
                let s = unsafe {
                    blas::cublasDgemv_v2(
                        d.blas,
                        op,
                        n as i32,
                        p as i32,
                        &alpha,
                        pa as *const f64,
                        n.max(1) as i32,
                        px as *const f64,
                        1,
                        &beta,
                        py as *mut f64,
                        1,
                    )
                };
                assert_eq!(s, blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "cublasDgemv");
            }
            Storage::Csr { handle, fwd, tr } => {
                let m = if transpose { tr } else { fwd };
                let op = sp::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
                let ws = ptr_mut(&mut m.ws, &stream);
                unsafe { spmv(*handle, m.descr, op, (px, len_in), (py, len_out), Some(ws)) }.expect("cusparseSpMV");
            }
        }
        let mut out = vec![0.0; len_out];
        stream.memcpy_dtoh(&d.dy.slice(0..len_out), &mut out).expect("download vector");
        stream.synchronize().expect("CUDA synchronize");
        out
    }
}

impl LinOp for GpuMat {
    fn nrows(&self) -> usize {
        self.inner.n
    }
    fn ncols(&self) -> usize {
        self.inner.p
    }
    fn mul(&self, v: &[f64]) -> Vec<f64> {
        self.apply(v, false)
    }
    fn tmul(&self, u: &[f64]) -> Vec<f64> {
        self.apply(u, true)
    }
    fn row_sum_sq_weighted(&self, wts: &[f64]) -> Vec<f64> {
        match &self.inner.host {
            Host::Dense(x) => {
                let n = x.nrows();
                (0..x.ncols())
                    .into_par_iter()
                    .with_min_len(64)
                    .fold(
                        || vec![0.0; n],
                        |mut acc, j| {
                            acc.iter_mut().zip(x.col(j)).for_each(|(a, v)| *a += wts[j] * v * v);
                            acc
                        },
                    )
                    .reduce(
                        || vec![0.0; n],
                        |mut a, b| {
                            a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                            a
                        },
                    )
            }
            Host::Sparse(x) => x.row_sum_sq_weighted(wts),
        }
    }
    fn col_stats(&self, rows: Option<&[usize]>) -> (Vec<f64>, Vec<f64>) {
        match &self.inner.host {
            Host::Dense(x) => {
                let all: Vec<usize>;
                let r = match rows {
                    Some(r) => r,
                    None => {
                        all = (0..x.nrows()).collect();
                        &all
                    }
                };
                (0..x.ncols())
                    .into_par_iter()
                    .map(|j| {
                        let c = x.col(j);
                        r.iter().fold((0.0, 0.0), |(a, b), &i| (a + c[i], b + c[i] * c[i]))
                    })
                    .unzip()
            }
            Host::Sparse(x) => x.col_stats(rows),
        }
    }
    fn rows_dense(&self, rows: &[usize]) -> Mat {
        match &self.inner.host {
            Host::Dense(x) => x.select_rows(rows),
            Host::Sparse(x) => LinOp::rows_dense(x, rows),
        }
    }
}

impl Data for GpuMat {
    type Kernel = ImplicitKernel<GpuMat>;
    fn nrows(&self) -> usize {
        self.inner.n
    }
    fn ncols(&self) -> usize {
        self.inner.p
    }
    fn column_mean_var(&self) -> (Vec<f64>, Vec<f64>) {
        match &self.inner.host {
            // Two-pass statistics for dense data.
            Host::Dense(x) => Data::column_mean_var(x),
            Host::Sparse(x) => {
                let (s1, s2) = x.col_stats(None);
                mean_var_from_sums(&s1, &s2, self.inner.n)
            }
        }
    }
    fn kernel(&self, scaler: &ColumnScaler, _missing: MissingScores) -> Result<Self::Kernel> {
        if scaler.mean.len() != self.inner.p {
            return Err(ChemoError::Shape("scaler and matrix differ in columns".into()));
        }
        Ok(ImplicitKernel::new(self.clone(), scaler))
    }
    fn rows_dense(&self, idx: &[usize]) -> Mat {
        LinOp::rows_dense(self, idx)
    }
}
