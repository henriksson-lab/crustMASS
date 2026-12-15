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
    let dim = v0.len();
    // Krylov basis of up to 64 vectors, fewer when they would exceed about
    // 256 MB; a larger basis needs far fewer restarts for close eigenvalues.
    let m_max = (32_000_000 / dim.max(1)).clamp(16, 64).min(dim).max(1);
    let mut v = v0.to_vec();
    let nv = norm(&v);
    if nv == 0.0 {
        return (v, 0);
    }
    v.iter_mut().for_each(|x| *x /= nv);
    let mut ops = 0;
    loop {
        let mut basis = vec![v.clone()];
        let (mut alpha, mut beta) = (vec![], vec![]);
        let (s, done) = loop {
            let k = basis.len() - 1;
            let mut w = op(&basis[k]);
            ops += 1;
            alpha.push(dot(&w, &basis[k]));
            // Classical Gram-Schmidt, twice, in parallel.
            for _ in 0..2 {
                let c: Vec<f64> = basis.par_iter().map(|b| dot(&w, b)).collect();
                w.par_chunks_mut(4096).enumerate().for_each(|(ci, wc)| {
                    let o = ci * 4096;
                    for (b, &cb) in basis.iter().zip(&c) {
                        let len = wc.len();
                        wc.iter_mut().zip(&b[o..o + len]).for_each(|(x, y)| *x -= cb * y);
                    }
                });
            }
            let bn = norm(&w);
            beta.push(bn);
            // Ritz pair of the tridiagonal matrix so far.
            let m = alpha.len();
            let mut t = Mat::zeros(m, m);
            for i in 0..m {
                t.set(i, i, alpha[i]);
                if i + 1 < m {
                    t.set(i, i + 1, beta[i]);
                    t.set(i + 1, i, beta[i]);
                }
            }
            let (vals, vecs) = sym_eigen(&t);
            let s = vecs.col(0).to_vec();
            let scale = alpha.iter().fold(0.0f64, |acc, x| acc.max(x.abs()));
            let invariant = bn <= 1e-14 * scale;
            let converged = bn * s[m - 1].abs() <= tol * vals[0].abs();
            if converged || invariant || ops >= max_ops {
                break (s, true);
            }
            if basis.len() == m_max {
                break (s, false);
            }
            w.iter_mut().for_each(|x| *x /= bn);
            basis.push(w);
        };
        let mut y = vec![0.0; dim];
        y.par_chunks_mut(4096).enumerate().for_each(|(ci, yc)| {
            let o = ci * 4096;
            for (b, &si) in basis.iter().zip(&s) {
                let len = yc.len();
                yc.iter_mut().zip(&b[o..o + len]).for_each(|(x, z)| *x += si * z);
            }
        });
        let ny = norm(&y);
        y.iter_mut().for_each(|x| *x /= ny);
        if done {
            return (y, ops);
        }
        v = y;
    }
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
