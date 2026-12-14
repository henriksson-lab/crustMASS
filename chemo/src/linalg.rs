//! Small dense linear algebra: symmetric eigendecomposition, thin SVD and
//! orthonormalisation. Meant for matrices whose smaller side is the number of
//! components, not for the data matrix itself.

use crate::mat::{dot, Mat};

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

#[cfg(test)]
mod tests {
    use super::*;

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
