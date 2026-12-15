//! Paired and repeated-measures designs: multilevel PLS-DA and OPLS-DA
//! (Westerhuis et al. 2010) and the paired differences for OPLS-EP
//! ([`crate::Opls::fit_ep`]).
//!
//! In a multilevel model each subject's mean is removed from its samples, so
//! that the model sees only the variation within subjects, which is where a
//! treatment or crossover effect lies. Two things then keep the validation
//! honest, and the fits here do both: cross-validation leaves out whole
//! subjects, and permutation tests exchange class labels only within a
//! subject.
//!
//! ```
//! use chemo::multilevel::{self, Subjects};
//! use chemo::stats::Rng;
//! use chemo::{Mat, OplsOptions};
//!
//! // 12 subjects measured before and after a treatment that raises the first
//! // three variables; subjects differ much more than the effect.
//! let mut r = Rng::new(5);
//! let (mut rows, mut subject, mut label) = (vec![], vec![], vec![]);
//! for s in 0..12 {
//!     let base: Vec<f64> = (0..6).map(|_| 5.0 * r.normal()).collect();
//!     for (t, name) in ["before", "after"].iter().enumerate() {
//!         rows.push((0..6).map(|j| base[j] + if j < 3 { t as f64 } else { 0.0 } + 0.2 * r.normal()).collect::<Vec<_>>());
//!         subject.push(format!("s{s}"));
//!         label.push(*name);
//!     }
//! }
//! let x = Mat::from_rows(&rows)?;
//! let subjects = Subjects::new(&subject)?;
//! let opts = OplsOptions { n_ortho: Some(0), ..Default::default() };
//! let m = multilevel::fit_opls_da(&x, &label, &subjects, &opts)?;
//! let perm = multilevel::permutation_test_opls_da(&x, &label, &subjects, &opts, 50, 1)?;
//! # assert!(m.q2.unwrap() > 0.5 && perm.p_q2 < 0.05);
//! # Ok::<(), chemo::ChemoError>(())
//! ```

use crate::cv::Folds;
use crate::mat::Mat;
use crate::opls::{Opls, OplsOptions};
use crate::pls::{dummy_y, Pls, PlsOptions};
use crate::validation::{permutation_test_opls_grouped, permutation_test_pls_grouped, PermutationTest};
use crate::{ChemoError, Result};

/// The subject of each observation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Subjects {
    /// Subject names, in order of first appearance.
    pub names: Vec<String>,
    /// Subject index of each observation.
    pub index: Vec<usize>,
}

impl Subjects {
    /// From one subject label per observation; every subject needs at least
    /// two observations.
    pub fn new<S: AsRef<str>>(labels: &[S]) -> Result<Subjects> {
        let mut names: Vec<String> = vec![];
        let mut index = Vec::with_capacity(labels.len());
        let mut lookup = std::collections::HashMap::new();
        for l in labels {
            let l = l.as_ref();
            let k = *lookup.entry(l.to_string()).or_insert_with(|| {
                names.push(l.to_string());
                names.len() - 1
            });
            index.push(k);
        }
        let mut count = vec![0usize; names.len()];
        index.iter().for_each(|&k| count[k] += 1);
        if let Some(k) = count.iter().position(|&c| c < 2) {
            return Err(ChemoError::Param(format!("subject {} has a single observation", names[k])));
        }
        Ok(Subjects { names, index })
    }

    pub fn n_subjects(&self) -> usize {
        self.names.len()
    }

    /// `x` with each subject's mean removed from its rows (the within-subject
    /// matrix). Missing values are skipped in the means and stay missing; a
    /// variable never observed for a subject stays missing.
    pub fn within(&self, x: &Mat) -> Result<Mat> {
        if x.nrows() != self.index.len() {
            return Err(ChemoError::Shape(format!("X has {} rows, the design {}", x.nrows(), self.index.len())));
        }
        let g = self.n_subjects();
        let mut out = x.clone();
        for j in 0..x.ncols() {
            let (mut sum, mut cnt) = (vec![0.0; g], vec![0usize; g]);
            for (&v, &k) in x.col(j).iter().zip(&self.index) {
                if !v.is_nan() {
                    sum[k] += v;
                    cnt[k] += 1;
                }
            }
            for (v, &k) in out.col_mut(j).iter_mut().zip(&self.index) {
                *v -= sum[k] / cnt[k] as f64;
            }
        }
        Ok(out)
    }

    /// Cross-validation segments that keep each subject's observations
    /// together: subject `s` (in order of first appearance) goes to segment
    /// `s mod k`, with `k` at most the number of subjects.
    pub fn folds(&self, k: usize) -> Result<Folds> {
        let k = k.min(self.n_subjects());
        if k < 2 {
            return Err(ChemoError::Param(
                "cross-validation by subject needs at least two subjects and segments".into(),
            ));
        }
        Ok(Folds::Custom(self.index.iter().map(|&s| s % k).collect()))
    }

    /// Segments by subject in place of `folds`: interleaved or contiguous
    /// segment counts become subject segments; custom segments are kept.
    fn subject_folds(&self, folds: &Option<Folds>) -> Result<Option<Folds>> {
        match folds {
            Some(Folds::Interleaved(k)) | Some(Folds::Contiguous(k)) => Ok(Some(self.folds(*k)?)),
            other => Ok(other.clone()),
        }
    }
}

/// Multilevel PLS-DA: PLS-DA of the within-subject matrix, cross-validated
/// by subject.
pub fn fit_pls_da<S: AsRef<str>>(x: &Mat, labels: &[S], subjects: &Subjects, opts: &PlsOptions) -> Result<Pls> {
    let o = PlsOptions { folds: subjects.subject_folds(&opts.folds)?, ..opts.clone() };
    Pls::fit_da(&subjects.within(x)?, labels, &o)
}

/// Multilevel OPLS-DA: OPLS-DA of the within-subject matrix,
/// cross-validated by subject.
pub fn fit_opls_da<S: AsRef<str>>(x: &Mat, labels: &[S], subjects: &Subjects, opts: &OplsOptions) -> Result<Opls> {
    let o = OplsOptions { folds: subjects.subject_folds(&opts.folds)?, ..opts.clone() };
    Opls::fit_da(&subjects.within(x)?, labels, &o)
}

/// Permutation test of [`fit_pls_da`], exchanging labels within subjects.
pub fn permutation_test_pls_da<S: AsRef<str>>(
    x: &Mat,
    labels: &[S],
    subjects: &Subjects,
    opts: &PlsOptions,
    n_perm: usize,
    seed: u64,
) -> Result<PermutationTest> {
    let o = PlsOptions { folds: subjects.subject_folds(&opts.folds)?, ..opts.clone() };
    let (y, _) = dummy_y(labels)?;
    permutation_test_pls_grouped(&subjects.within(x)?, &y, Some(&subjects.index), &o, n_perm, seed)
}

/// Permutation test of [`fit_opls_da`], exchanging labels within subjects.
pub fn permutation_test_opls_da<S: AsRef<str>>(
    x: &Mat,
    labels: &[S],
    subjects: &Subjects,
    opts: &OplsOptions,
    n_perm: usize,
    seed: u64,
) -> Result<PermutationTest> {
    let o = OplsOptions { folds: subjects.subject_folds(&opts.folds)?, ..opts.clone() };
    let (y, _) = dummy_y(labels)?;
    permutation_test_opls_grouped(&subjects.within(x)?, &y, Some(&subjects.index), &o, n_perm, seed)
}

/// Paired differences `after - before` (rows are pairs, in the same order in
/// both matrices), the input of [`crate::Opls::fit_ep`].
pub fn paired_differences(before: &Mat, after: &Mat) -> Result<Mat> {
    if before.nrows() != after.nrows() || before.ncols() != after.ncols() {
        return Err(ChemoError::Shape("before and after must have the same shape".into()));
    }
    let data = after.as_slice().iter().zip(before.as_slice()).map(|(a, b)| a - b).collect();
    Mat::from_col_major(before.nrows(), before.ncols(), data)
}

/// Paired differences from one matrix with a subject and a condition per
/// row: for each subject, the row with condition `after` minus the row with
/// `before`. Returns the differences and the subject of each row. Every
/// subject must have exactly one row of each condition.
pub fn paired_differences_by<S: AsRef<str>, C: AsRef<str>>(
    x: &Mat,
    subjects: &[S],
    conditions: &[C],
    before: &str,
    after: &str,
) -> Result<(Mat, Vec<String>)> {
    if subjects.len() != x.nrows() || conditions.len() != x.nrows() {
        return Err(ChemoError::Shape("one subject and one condition per row are needed".into()));
    }
    let s = Subjects::new(subjects)?;
    let mut pos = vec![(None, None); s.n_subjects()];
    for (i, (&k, c)) in s.index.iter().zip(conditions).enumerate() {
        let slot = match c.as_ref() {
            c if c == before => &mut pos[k].0,
            c if c == after => &mut pos[k].1,
            _ => continue,
        };
        if slot.replace(i).is_some() {
            return Err(ChemoError::Param(format!("subject {} has two rows of one condition", s.names[k])));
        }
    }
    let mut b_rows = vec![];
    let mut a_rows = vec![];
    for (k, p) in pos.iter().enumerate() {
        match p {
            (Some(b), Some(a)) => {
                b_rows.push(*b);
                a_rows.push(*a);
            }
            _ => return Err(ChemoError::Param(format!("subject {} lacks a {before} or {after} row", s.names[k]))),
        }
    }
    Ok((paired_differences(&x.select_rows(&b_rows), &x.select_rows(&a_rows))?, s.names))
}
