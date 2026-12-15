//! CUDA backend (feature `cuda`): a matrix kept on the GPU, dense (cuBLAS
//! `gemv`) or sparse CSR (cuSPARSE `SpMV`).
//!
//! [`GpuMat`] implements [`LinOp`], so it plugs into [`ImplicitKernel`] like
//! a sparse matrix: every model (PCA, PLS, OPLS, O2PLS), cross-validation and
//! diagnostic runs unchanged, with the products `X v` and `X'u` on the
//! device and the small vector work on the host. The Lanczos iterations
//! that start each PCA component run entirely on the device. One-off
//! statistics (column sums, row sums of squares, dense rows for
//! cross-validation) use a host copy of the matrix. Products are serialised
//! through one CUDA stream.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use cudarc::cublas::sys as blas;
use cudarc::cusparse::sys as sp;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

use crate::kernel::{mean_var_from_sums, Data, ImplicitKernel, ImplicitParts, LinOp};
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
        product(d, (n, p), transpose, px, py);
        let mut out = vec![0.0; len_out];
        stream.memcpy_dtoh(&d.dy.slice(0..len_out), &mut out).expect("download vector");
        stream.synchronize().expect("CUDA synchronize");
        out
    }
}

/// `y = op(X) x` with device pointers (`X` is `n x p`).
fn product(d: &mut Device, (n, p): (usize, usize), transpose: bool, px: u64, py: u64) {
    let (len_in, len_out) = if transpose { (n, p) } else { (p, n) };
    let stream = d.stream.clone();
    match &mut d.storage {
        Storage::Dense { a } => {
            let pa = ptr(a, &stream);
            let op = if transpose { blas::cublasOperation_t::CUBLAS_OP_T } else { blas::cublasOperation_t::CUBLAS_OP_N };
            let s = unsafe {
                blas::cublasDgemv_v2(
                    d.blas,
                    op,
                    n as i32,
                    p as i32,
                    &1.0,
                    pa as *const f64,
                    n.max(1) as i32,
                    px as *const f64,
                    1,
                    &0.0,
                    py as *mut f64,
                    1,
                )
            };
            check(s, "cublasDgemv");
        }
        Storage::Csr { handle, fwd, tr } => {
            let m = if transpose { tr } else { fwd };
            let op = sp::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
            let ws = ptr_mut(&mut m.ws, &stream);
            unsafe { spmv(*handle, m.descr, op, (px, len_in), (py, len_out), Some(ws)) }.expect("cusparseSpMV");
        }
    }
}

fn check(s: blas::cublasStatus_t, what: &str) {
    assert_eq!(s, blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "{what}");
}

/// Lanczos on the device for `E'E` or `EE'` of an implicit kernel
/// `E = (X - 1 m') S^-1 - T P'` restricted to some rows: the matrix
/// products, the rank-one corrections, the Krylov basis and its
/// reorthogonalisation all stay on the GPU; only scalars (and the small
/// tridiagonal eigenproblem) go to the host. Row-space vectors have the full
/// `n` entries, zero outside the selected rows.
struct DevKrylov<'a> {
    d: &'a mut Device,
    n: usize,
    p: usize,
    row_space: bool,
    rows: Option<Vec<usize>>,
    inv: CudaSlice<f64>,
    /// `inv_scale * mean`.
    sm: CudaSlice<f64>,
    /// Ones (length `n`).
    ones: CudaSlice<f64>,
    /// Indicator of the selected rows, if not all.
    mask: Option<CudaSlice<f64>>,
    /// Deflation scores (`n x k`, zero outside the rows) and loadings
    /// (`p x k`).
    t: CudaSlice<f64>,
    pl: CudaSlice<f64>,
    k: usize,
    tmp_p: CudaSlice<f64>,
    tmp_n: CudaSlice<f64>,
    /// Coefficients (deflation or basis), length `max(k, 64)`.
    coef: CudaSlice<f64>,
}

impl DevKrylov<'_> {
    fn new<'a>(d: &'a mut Device, (n, p): (usize, usize), parts: &ImplicitParts, row_space: bool) -> Result<DevKrylov<'a>> {
        let s = d.stream.clone();
        let up = |v: &[f64]| s.clone_htod(v).map_err(err("upload"));
        let sm: Vec<f64> = parts.mean.iter().zip(parts.inv_scale).map(|(m, i)| m * i).collect();
        let k = parts.t.len();
        let mut t = vec![0.0; n * k.max(1)];
        for (a, ta) in parts.t.iter().enumerate() {
            match parts.rows {
                Some(r) => r.iter().zip(ta).for_each(|(&i, &v)| t[a * n + i] = v),
                None => t[a * n..(a + 1) * n].copy_from_slice(ta),
            }
        }
        let mut pl = vec![0.0; p * k.max(1)];
        for (a, pa) in parts.p.iter().enumerate() {
            pl[a * p..(a + 1) * p].copy_from_slice(pa);
        }
        let mask = match parts.rows {
            Some(r) => {
                let mut m = vec![0.0; n];
                r.iter().for_each(|&i| m[i] = 1.0);
                Some(up(&m)?)
            }
            None => None,
        };
        Ok(DevKrylov {
            n,
            p,
            row_space,
            rows: parts.rows.map(|r| r.to_vec()),
            inv: up(parts.inv_scale)?,
            sm: up(&sm)?,
            ones: up(&vec![1.0; n])?,
            mask,
            t: up(&t)?,
            pl: up(&pl)?,
            k,
            tmp_p: s.alloc_zeros(p.max(1)).map_err(err("alloc"))?,
            tmp_n: s.alloc_zeros(n.max(1)).map_err(err("alloc"))?,
            coef: s.alloc_zeros(k.max(64)).map_err(err("alloc"))?,
            d,
        })
    }

    fn ptr(&self, v: &CudaSlice<f64>) -> u64 {
        ptr(v, &self.d.stream)
    }

    fn alloc(&self, len: usize) -> CudaSlice<f64> {
        self.d.stream.alloc_zeros(len.max(1)).expect("alloc")
    }

    fn ddot(&self, len: usize, x: u64, y: u64) -> f64 {
        let mut r = 0.0;
        check(unsafe { blas::cublasDdot_v2(self.d.blas, len as i32, x as _, 1, y as _, 1, &mut r) }, "cublasDdot");
        r
    }

    fn axpy(&self, len: usize, alpha: f64, x: u64, y: u64) {
        check(unsafe { blas::cublasDaxpy_v2(self.d.blas, len as i32, &alpha, x as _, 1, y as _, 1) }, "cublasDaxpy");
    }

    /// `y = diag(x) y`.
    fn diag_mul(&self, len: usize, x: u64, y: u64) {
        let side = blas::cublasSideMode_t::CUBLAS_SIDE_LEFT;
        let s = unsafe { blas::cublasDdgmm(self.d.blas, side, len as i32, 1, y as _, len as i32, x as _, 1, y as _, len as i32) };
        check(s, "cublasDdgmm");
    }

    /// `y = beta y + alpha op(A) x`, `A` `m x n` column-major.
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, trans: bool, (m, n): (usize, usize), alpha: f64, a: u64, x: u64, beta: f64, y: u64) {
        let op = if trans { blas::cublasOperation_t::CUBLAS_OP_T } else { blas::cublasOperation_t::CUBLAS_OP_N };
        let s = unsafe {
            blas::cublasDgemv_v2(self.d.blas, op, m as i32, n as i32, &alpha, a as _, m.max(1) as i32, x as _, 1, &beta, y as _, 1)
        };
        check(s, "cublasDgemv");
    }

    /// `out (n) = E v`, `v` of length `p`.
    fn mul(&mut self, v: u64, out: u64) {
        let (n, p) = (self.n, self.p);
        let tp = self.ptr(&self.tmp_p);
        check(unsafe { blas::cublasDcopy_v2(self.d.blas, p as i32, v as _, 1, tp as _, 1) }, "cublasDcopy");
        self.diag_mul(p, self.ptr(&self.inv), tp);
        let c = self.ddot(p, self.ptr(&self.sm), v);
        product(self.d, (n, p), false, tp, out);
        self.axpy(n, -c, self.ptr(&self.ones), out);
        if let Some(m) = &self.mask {
            self.diag_mul(n, self.ptr(m), out);
        }
        if self.k > 0 {
            let cf = self.ptr(&self.coef);
            self.gemv(true, (p, self.k), 1.0, self.ptr(&self.pl), v, 0.0, cf);
            self.gemv(false, (n, self.k), -1.0, self.ptr(&self.t), cf, 1.0, out);
        }
    }

    /// `out (p) = E'u`, `u` of length `n`, zero outside the rows.
    fn tmul(&mut self, u: u64, out: u64) {
        let (n, p) = (self.n, self.p);
        product(self.d, (n, p), true, u, out);
        let su = self.ddot(n, self.ptr(&self.ones), u);
        self.diag_mul(p, self.ptr(&self.inv), out);
        self.axpy(p, -su, self.ptr(&self.sm), out);
        if self.k > 0 {
            let cf = self.ptr(&self.coef);
            self.gemv(true, (n, self.k), 1.0, self.ptr(&self.t), u, 0.0, cf);
            self.gemv(false, (p, self.k), -1.0, self.ptr(&self.pl), cf, 1.0, out);
        }
    }
}

impl crate::linalg::Krylov for DevKrylov<'_> {
    type V = CudaSlice<f64>;
    type B = CudaSlice<f64>;
    fn dim(&self) -> usize {
        if self.row_space {
            self.rows.as_ref().map_or(self.n, |r| r.len())
        } else {
            self.p
        }
    }
    fn load(&mut self, v: &[f64]) -> CudaSlice<f64> {
        let full = match (&self.rows, self.row_space) {
            (Some(r), true) => {
                let mut f = vec![0.0; self.n];
                r.iter().zip(v).for_each(|(&i, &x)| f[i] = x);
                f
            }
            _ => v.to_vec(),
        };
        self.d.stream.clone_htod(&full).expect("upload")
    }
    fn store(&mut self, v: &CudaSlice<f64>) -> Vec<f64> {
        let mut full = vec![0.0; v.len()];
        self.d.stream.memcpy_dtoh(v, &mut full).expect("download");
        self.d.stream.synchronize().expect("CUDA synchronize");
        match (&self.rows, self.row_space) {
            (Some(r), true) => r.iter().map(|&i| full[i]).collect(),
            _ => full,
        }
    }
    fn apply(&mut self, v: &CudaSlice<f64>) -> CudaSlice<f64> {
        let out = if self.row_space { self.alloc(self.n) } else { self.alloc(self.p) };
        let (pv, po) = (self.ptr(v), self.ptr(&out));
        if self.row_space {
            let tp = self.alloc(self.p);
            let ptp = self.ptr(&tp);
            self.tmul(pv, ptp);
            self.mul(ptp, po);
        } else {
            let tn = self.ptr(&self.tmp_n);
            self.mul(pv, tn);
            self.tmul(tn, po);
        }
        out
    }
    fn dot(&mut self, a: &CudaSlice<f64>, b: &CudaSlice<f64>) -> f64 {
        self.ddot(a.len(), self.ptr(a), self.ptr(b))
    }
    fn scale(&mut self, v: &mut CudaSlice<f64>, s: f64) {
        let pv = self.ptr(v);
        check(unsafe { blas::cublasDscal_v2(self.d.blas, v.len() as i32, &s, pv as _, 1) }, "cublasDscal");
    }
    fn basis(&mut self, m: usize) -> CudaSlice<f64> {
        let len = if self.row_space { self.n } else { self.p };
        self.alloc(len * m)
    }
    fn set(&mut self, b: &mut CudaSlice<f64>, k: usize, v: &CudaSlice<f64>) {
        let len = v.len() as u64;
        let dst = self.ptr(b) + k as u64 * len * 8;
        check(unsafe { blas::cublasDcopy_v2(self.d.blas, len as i32, self.ptr(v) as _, 1, dst as _, 1) }, "cublasDcopy");
    }
    fn orthogonalize(&mut self, b: &CudaSlice<f64>, k: usize, w: &mut CudaSlice<f64>) {
        let len = w.len();
        let (pb, pw, cf) = (self.ptr(b), self.ptr(w), self.ptr(&self.coef));
        self.gemv(true, (len, k), 1.0, pb, pw, 0.0, cf);
        self.gemv(false, (len, k), -1.0, pb, cf, 1.0, pw);
    }
    fn combine(&mut self, b: &CudaSlice<f64>, s: &[f64]) -> CudaSlice<f64> {
        let len = if self.row_space { self.n } else { self.p };
        let y = self.alloc(len);
        self.d.stream.memcpy_htod(s, &mut self.coef.slice_mut(0..s.len())).expect("upload");
        self.gemv(false, (len, s.len()), 1.0, self.ptr(b), self.ptr(&self.coef), 0.0, self.ptr(&y));
        y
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
    fn gram_top_eigvec(
        &self,
        parts: &ImplicitParts,
        row_space: bool,
        v0: &[f64],
        tol: f64,
        max_ops: usize,
    ) -> Option<(Vec<f64>, usize)> {
        let (n, p) = (self.inner.n, self.inner.p);
        if n > i32::MAX as usize || p > i32::MAX as usize {
            return None;
        }
        let mut dev = self.inner.dev.lock().expect("GPU mutex poisoned");
        let mut kr = DevKrylov::new(&mut dev, (n, p), parts, row_space).ok()?;
        Some(crate::linalg::lanczos_top_in(&mut kr, v0, tol, max_ops))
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
