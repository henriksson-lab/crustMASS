//! Small dense linear algebra: symmetric eigendecomposition, thin SVD and
//! orthonormalisation. Meant for matrices whose smaller side is the number of
//! components, not for the data matrix itself.

use rayon::prelude::*;

use crate::mat::{dot, norm, Mat};

/// Eigendecomposition of a symmetric matrix by cyclic Jacobi rotations.
/// Returns eigenvalues in decreasing order and the eigenvectors as columns.
pub fn sym_eigen(a: &Mat) -> (Vec<f64>, Mat) {
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "sym_eigen needs a square matrix");
    let mut m = a.clone();
    let mut v = Mat::zeros(n, n);
    for i in 0..n {
        v.set(i, i, 1.0);
    }
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m.get(i, j).powi(2))
            .sum();
        let diag: f64 = (0..n).map(|i| m.get(i, i).powi(2)).sum();
        if off <= 1e-30 * diag.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m.get(p, q);
                if apq.abs() < 1e-300 {
                    continue;
                }
                let (app, aqq) = (m.get(p, p), m.get(q, q));
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m.get(k, p), m.get(k, q));
                    m.set(k, p, c * mkp - s * mkq);
                    m.set(k, q, s * mkp + c * mkq);
                }
                for k in 0..n {
                    let (mpk, mqk) = (m.get(p, k), m.get(q, k));
                    m.set(p, k, c * mpk - s * mqk);
                    m.set(q, k, s * mpk + c * mqk);
                }
                for k in 0..n {
                    let (vkp, vkq) = (v.get(k, p), v.get(k, q));
                    v.set(k, p, c * vkp - s * vkq);
                    v.set(k, q, s * vkp + c * vkq);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| m.get(j, j).total_cmp(&m.get(i, i)));
    let vals = order.iter().map(|&i| m.get(i, i)).collect();
    let mut vecs = Mat::empty(n);
    for &i in &order {
        vecs.push_col(v.col(i));
    }
    (vals, vecs)
}

/// Thin SVD `A = U diag(s) V'` of a small matrix, via the eigendecomposition
/// of `A'A` (or `AA'`, whichever is smaller). Singular values are decreasing;
/// `U` is `r x k`, `V` is `c x k` with `k = min(r, c)`.
pub fn svd(a: &Mat) -> (Mat, Vec<f64>, Mat) {
    let (r, c) = (a.nrows(), a.ncols());
    if c > r {
        let (u, s, v) = svd(&a.transpose());
        return (v, s, u);
    }
    let ata = a.transpose().matmul(a);
    let (vals, v) = sym_eigen(&ata);
    let s: Vec<f64> = vals.iter().map(|&l| l.max(0.0).sqrt()).collect();
    let av = a.matmul(&v);
    let mut u = Mat::empty(r);
    for k in 0..c {
        let mut col = av.col(k).to_vec();
        if s[k] > 1e-300 {
            col.iter_mut().for_each(|x| *x /= s[k]);
        }
        u.push_col(&col);
    }
    // Columns for (near) zero singular values may not be orthonormal; fix them.
    orthonormalize(&mut u);
    let mut v = v;
    for k in 0..c {
        if sign_flip(v.col(k)) {
            v.col_mut(k).iter_mut().for_each(|x| *x = -*x);
            u.col_mut(k).iter_mut().for_each(|x| *x = -*x);
        }
    }
    (u, s, v)
}

/// Whether `v` should be negated so that its largest-magnitude element is
/// positive (the sign convention for components and singular vectors).
pub fn sign_flip(v: &[f64]) -> bool {
    let mut best = 0.0f64;
    for &x in v {
        if x.abs() > best.abs() + 1e-12 * best.abs() {
            best = x;
        }
    }
    best < 0.0
}

/// Modified Gram-Schmidt on the columns, in place. Columns that become
/// (numerically) zero are replaced by a unit vector orthogonal to the others
/// when possible.
pub fn orthonormalize(m: &mut Mat) {
    let n = m.nrows();
    for j in 0..m.ncols() {
        for _pass in 0..2 {
            for k in 0..j {
                let proj = dot(m.col(k), m.col(j));
                let ck = m.col(k).to_vec();
                m.col_mut(j).iter_mut().zip(&ck).for_each(|(x, c)| *x -= proj * c);
            }
        }
        let nrm = dot(m.col(j), m.col(j)).sqrt();
        if nrm > 1e-12 {
            m.col_mut(j).iter_mut().for_each(|x| *x /= nrm);
        } else {
            // Try canonical vectors.
            for e in 0..n {
                let mut cand = vec![0.0; n];
                cand[e] = 1.0;
                for k in 0..j {
                    let proj = m.col(k)[e];
                    cand.iter_mut().zip(m.col(k)).for_each(|(x, c)| *x -= proj * c);
                }
                let cn = dot(&cand, &cand).sqrt();
                if cn > 1e-6 {
                    m.col_mut(j).iter_mut().zip(&cand).for_each(|(x, c)| *x = c / cn);
                    break;
                }
            }
        }
    }
}

/// Inverse of a small symmetric positive definite matrix (via eigen).
pub fn sym_inverse(a: &Mat) -> Mat {
    let (vals, v) = sym_eigen(a);
    let n = a.nrows();
    let mut out = Mat::zeros(n, n);
    for (k, &l) in vals.iter().enumerate() {
        if l.abs() < 1e-300 {
            continue;
        }
        let vk = v.col(k);
        for j in 0..n {
            for i in 0..n {
                out.set(i, j, out.get(i, j) + vk[i] * vk[j] / l);
            }
        }
    }
    out
}

/// Vector space and operator for [`lanczos_top_in`]: the host or a device.
pub(crate) trait Krylov {
    /// A vector of the space.
    type V;
    /// A basis of up to `m` vectors.
    type B;
    fn dim(&self) -> usize;
    fn load(&mut self, v: &[f64]) -> Self::V;
    fn store(&mut self, v: &Self::V) -> Vec<f64>;
    /// The operator.
    fn apply(&mut self, v: &Self::V) -> Self::V;
    fn dot(&mut self, a: &Self::V, b: &Self::V) -> f64;
    fn scale(&mut self, v: &mut Self::V, s: f64);
    fn basis(&mut self, m: usize) -> Self::B;
    /// Set basis vector `k`.
    fn set(&mut self, b: &mut Self::B, k: usize, v: &Self::V);
    /// One classical Gram-Schmidt pass against the first `k` basis vectors:
    /// `w -= B_k B_k'w`.
    fn orthogonalize(&mut self, b: &Self::B, k: usize, w: &mut Self::V);
    /// `B s` over the first `s.len()` basis vectors.
    fn combine(&mut self, b: &Self::B, s: &[f64]) -> Self::V;
}

/// The host space with operator `op`.
pub(crate) struct HostKrylov<F: Fn(&[f64]) -> Vec<f64>> {
    pub op: F,
    pub dim: usize,
}

/// Vectors at least this long are processed in parallel.
const PAR_DIM: usize = 1 << 17;

impl<F: Fn(&[f64]) -> Vec<f64>> Krylov for HostKrylov<F> {
    type V = Vec<f64>;
    type B = Vec<Vec<f64>>;
    fn dim(&self) -> usize {
        self.dim
    }
    fn load(&mut self, v: &[f64]) -> Vec<f64> {
        v.to_vec()
    }
    fn store(&mut self, v: &Vec<f64>) -> Vec<f64> {
        v.clone()
    }
    fn apply(&mut self, v: &Vec<f64>) -> Vec<f64> {
        (self.op)(v)
    }
    fn dot(&mut self, a: &Vec<f64>, b: &Vec<f64>) -> f64 {
        dot(a, b)
    }
    fn scale(&mut self, v: &mut Vec<f64>, s: f64) {
        v.iter_mut().for_each(|x| *x *= s);
    }
    fn basis(&mut self, m: usize) -> Vec<Vec<f64>> {
        Vec::with_capacity(m)
    }
    fn set(&mut self, b: &mut Vec<Vec<f64>>, k: usize, v: &Vec<f64>) {
        if k < b.len() {
            b[k].copy_from_slice(v);
        } else {
            b.push(v.clone());
        }
    }
    fn orthogonalize(&mut self, b: &Vec<Vec<f64>>, k: usize, w: &mut Vec<f64>) {
        let b = &b[..k];
        if self.dim < PAR_DIM {
            let c: Vec<f64> = b.iter().map(|q| dot(w, q)).collect();
            for (q, &cq) in b.iter().zip(&c) {
                w.iter_mut().zip(q).for_each(|(x, y)| *x -= cq * y);
            }
            return;
        }
        let c: Vec<f64> = b.par_iter().map(|q| dot(w, q)).collect();
        w.par_chunks_mut(4096).enumerate().for_each(|(ci, wc)| {
            let o = ci * 4096;
            let len = wc.len();
            for (q, &cq) in b.iter().zip(&c) {
                wc.iter_mut().zip(&q[o..o + len]).for_each(|(x, y)| *x -= cq * y);
            }
        });
    }
    fn combine(&mut self, b: &Vec<Vec<f64>>, s: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.dim];
        let fill = |o: usize, yc: &mut [f64]| {
            let len = yc.len();
            for (q, &si) in b.iter().zip(s) {
                yc.iter_mut().zip(&q[o..o + len]).for_each(|(x, z)| *x += si * z);
            }
        };
        if self.dim < PAR_DIM {
            fill(0, &mut y);
        } else {
            y.par_chunks_mut(4096).enumerate().for_each(|(ci, yc)| fill(ci * 4096, yc));
        }
        y
    }
}

/// Leading eigenvector of a symmetric positive semi-definite operator by
/// restarted Lanczos with full reorthogonalisation, starting from `v0`.
/// Stops when the Ritz residual is below `tol` times the Ritz value, or
/// after `max_ops` applications of `op`. Returns the unit eigenvector and
/// the number of applications.
///
/// It converges with the square root of the relative eigengap, where the
/// power method (NIPALS) converges with the gap itself, so it pays off when
/// leading eigenvalues are close.
pub(crate) fn lanczos_top(op: impl Fn(&[f64]) -> Vec<f64>, v0: &[f64], tol: f64, max_ops: usize) -> (Vec<f64>, usize) {
    lanczos_top_in(&mut HostKrylov { op, dim: v0.len() }, v0, tol, max_ops)
}

/// [`lanczos_top`] in a given space (host or device).
pub(crate) fn lanczos_top_in<K: Krylov>(sp: &mut K, v0: &[f64], tol: f64, max_ops: usize) -> (Vec<f64>, usize) {
    let dim = sp.dim();
    // Krylov basis of up to 64 vectors, fewer when they would exceed about
    // 256 MB; a larger basis needs far fewer restarts for close eigenvalues.
    let m_max = (32_000_000 / dim.max(1)).clamp(16, 64).min(dim).max(1);
    let nv = norm(v0);
    if nv == 0.0 {
        return (v0.to_vec(), 0);
    }
    let mut v = sp.load(v0);
    sp.scale(&mut v, 1.0 / nv);
    let mut basis = sp.basis(m_max);
    let mut ops = 0;
    loop {
        sp.set(&mut basis, 0, &v);
        let mut len = 1;
        let (mut alpha, mut beta) = (vec![], vec![]);
        let (s, done) = loop {
            let mut w = sp.apply(&v);
            ops += 1;
            alpha.push(sp.dot(&w, &v));
            // Classical Gram-Schmidt, twice.
            sp.orthogonalize(&basis, len, &mut w);
            sp.orthogonalize(&basis, len, &mut w);
            let bn = sp.dot(&w, &w).sqrt();
            beta.push(bn);
            let (theta, s) = tridiag_top(&alpha, &beta[..alpha.len() - 1]);
            let m = alpha.len();
            let scale = alpha.iter().fold(0.0f64, |acc, x| acc.max(x.abs()));
            let invariant = bn <= 1e-14 * scale;
            let converged = bn * s[m - 1].abs() <= tol * theta.abs();
            if converged || invariant || ops >= max_ops {
                break (s, true);
            }
            if len == m_max {
                break (s, false);
            }
            sp.scale(&mut w, 1.0 / bn);
            sp.set(&mut basis, len, &w);
            len += 1;
            v = w;
        };
        let mut y = sp.combine(&basis, &s);
        let ny = sp.dot(&y, &y).sqrt();
        sp.scale(&mut y, 1.0 / ny);
        if done {
            return (sp.store(&y), ops);
        }
        v = y;
    }
}

/// Largest eigenvalue and its unit eigenvector of the symmetric tridiagonal
/// matrix with diagonal `a` and off-diagonal `b`: bisection on the Sturm
/// count, then inverse iteration.
pub(crate) fn tridiag_top(a: &[f64], b: &[f64]) -> (f64, Vec<f64>) {
    let m = a.len();
    if m == 1 {
        return (a[0], vec![1.0]);
    }
    // Gershgorin bounds.
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..m {
        let r = if i > 0 { b[i - 1].abs() } else { 0.0 } + if i + 1 < m { b[i].abs() } else { 0.0 };
        lo = lo.min(a[i] - r);
        hi = hi.max(a[i] + r);
    }
    let span = hi - lo;
    let tiny = f64::MIN_POSITIVE.sqrt() * span.max(1e-300);
    // Number of eigenvalues below x.
    let below = |x: f64| {
        let mut c = 0;
        let mut q = a[0] - x;
        for i in 0..m {
            if i > 0 {
                q = a[i] - x - b[i - 1] * b[i - 1] / q;
            }
            if q == 0.0 {
                q = -tiny;
            }
            if q < 0.0 {
                c += 1;
            }
        }
        c
    };
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi || hi - lo <= 4.0 * f64::EPSILON * hi.abs().max(lo.abs()) {
            break;
        }
        if below(mid) == m {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let theta = 0.5 * (lo + hi);
    // Inverse iteration with T - theta I, factored with partial pivoting.
    let shift = theta + 2.0 * f64::EPSILON * span.max(theta.abs());
    let mut x = vec![1.0; m];
    for _ in 0..3 {
        x = tridiag_solve(a, b, shift, &x, tiny);
        let n = norm(&x);
        if !(n.is_finite() && n > 0.0) {
            x = vec![1.0; m];
            break;
        }
        x.iter_mut().for_each(|v| *v /= n);
    }
    (theta, x)
}

/// Solve `(T - shift I) x = rhs` for symmetric tridiagonal `T` by Gaussian
/// elimination with partial pivoting.
fn tridiag_solve(a: &[f64], b: &[f64], shift: f64, rhs: &[f64], tiny: f64) -> Vec<f64> {
    let m = a.len();
    let mut d: Vec<f64> = a.iter().map(|v| v - shift).collect();
    let mut du = b.to_vec();
    let mut dl = b.to_vec();
    let mut du2 = vec![0.0; m];
    let mut r = rhs.to_vec();
    for i in 0..m - 1 {
        if d[i].abs() >= dl[i].abs() {
            if d[i] == 0.0 {
                d[i] = tiny;
            }
            let f = dl[i] / d[i];
            dl[i] = f;
            d[i + 1] -= f * du[i];
            r[i + 1] -= f * r[i];
        } else {
            let f = d[i] / dl[i];
            d[i] = dl[i];
            let tmp = d[i + 1];
            d[i + 1] = du[i] - f * tmp;
            if i + 2 < m {
                du2[i] = du[i + 1];
                du[i + 1] = -f * du2[i];
            }
            du[i] = tmp;
            r.swap(i, i + 1);
            r[i + 1] -= f * r[i];
        }
    }
    if d[m - 1] == 0.0 {
        d[m - 1] = tiny;
    }
    let mut x = vec![0.0; m];
    x[m - 1] = r[m - 1] / d[m - 1];
    if m >= 2 {
        x[m - 2] = (r[m - 2] - du[m - 2] * x[m - 1]) / d[m - 2];
    }
    for i in (0..m.saturating_sub(2)).rev() {
        x[i] = (r[i] - du[i] * x[i + 1] - du2[i] * x[i + 2]) / d[i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanczos_finds_the_leading_eigenvector_with_close_eigenvalues() {
        // A = Q diag(d) Q' with d_1 / d_2 = 1.01: the power method would need
        // thousands of iterations.
        let n = 60;
        let mut r = crate::stats::Rng::new(3);
        let g = Mat::from_col_major(n, n, (0..n * n).map(|_| r.normal()).collect()).unwrap();
        let (_, q) = sym_eigen(&g.transpose().matmul(&g));
        let d: Vec<f64> = (0..n).map(|i| if i == 0 { 10.1 } else { 10.0 / i as f64 }).collect();
        let mut a = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a.set(i, j, (0..n).map(|k| q.get(i, k) * d[k] * q.get(j, k)).sum());
            }
        }
        let op = |v: &[f64]| a.matmul(&Mat::from_column(v)).col(0).to_vec();
        let v0 = vec![1.0; n];
        let (v, ops) = lanczos_top(op, &v0, 1e-12, 10_000);
        let c = dot(&v, q.col(0)).abs();
        assert!((c - 1.0).abs() < 1e-12, "cos = {c}");
        assert!(ops < 200, "{ops} operator applications");
    }

    #[test]
    fn tridiagonal_top_eigenpair() {
        let mut r = crate::stats::Rng::new(9);
        for m in [1usize, 2, 3, 7, 40] {
            for case in 0..3 {
                let a: Vec<f64> = (0..m).map(|_| if case == 2 { 1.0 } else { r.normal() }).collect();
                let b: Vec<f64> = (0..m.saturating_sub(1))
                    .map(|i| if case == 1 && i % 3 == 0 { 0.0 } else { 1e-3f64.max(r.uniform()) })
                    .collect();
                let mut t = Mat::zeros(m, m);
                for i in 0..m {
                    t.set(i, i, a[i]);
                    if i + 1 < m {
                        t.set(i, i + 1, b[i]);
                        t.set(i + 1, i, b[i]);
                    }
                }
                let (vals, _) = sym_eigen(&t);
                let (theta, x) = tridiag_top(&a, &b);
                assert!((theta - vals[0]).abs() < 1e-12 * (1.0 + vals[0].abs()), "m={m} case={case}");
                // Residual of the eigenpair.
                let tx = t.matmul(&Mat::from_column(&x));
                let res: f64 = (0..m).map(|i| (tx.get(i, 0) - theta * x[i]).powi(2)).sum::<f64>().sqrt();
                assert!(res < 1e-9 * (1.0 + theta.abs()), "m={m} case={case} residual {res}");
            }
        }
    }

    #[test]
    fn eigen_and_svd() {
        let a = Mat::from_rows(&[[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 1.0]]).unwrap();
        let (vals, v) = sym_eigen(&a);
        for k in 0..3 {
            let av = a.matmul(&Mat::from_column(v.col(k)));
            for i in 0..3 {
                assert!((av.get(i, 0) - vals[k] * v.get(i, k)).abs() < 1e-12);
            }
        }
        assert!(vals[0] >= vals[1] && vals[1] >= vals[2]);
        let b = Mat::from_rows(&[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).unwrap();
        let (u, s, vv) = svd(&b);
        for i in 0..3 {
            for j in 0..2 {
                let r: f64 = (0..2).map(|k| u.get(i, k) * s[k] * vv.get(j, k)).sum();
                assert!((r - b.get(i, j)).abs() < 1e-12);
            }
        }
        let inv = sym_inverse(&a);
        let id = a.matmul(&inv);
        for i in 0..3 {
            for j in 0..3 {
                assert!((id.get(i, j) - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }
}
