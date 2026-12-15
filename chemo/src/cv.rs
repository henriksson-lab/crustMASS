//! Cross-validation segments.

use crate::{ChemoError, Result};

/// How observations are assigned to cross-validation segments.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Folds {
    /// Observation `i` goes to segment `i mod k` (SIMCA's default).
    Interleaved(usize),
    /// `k` contiguous blocks of (nearly) equal size.
    Contiguous(usize),
    /// Explicit segment index per observation (`0..k`).
    Custom(Vec<usize>),
}

impl Default for Folds {
    /// Seven interleaved segments, as in SIMCA and R ropls.
    fn default() -> Self {
        Folds::Interleaved(7)
    }
}

impl Folds {
    /// Segment index for each of `n` observations.
    pub fn assign(&self, n: usize) -> Result<Vec<usize>> {
        let seg = match self {
            Folds::Interleaved(k) | Folds::Contiguous(k) if *k < 2 || *k > n => {
                return Err(ChemoError::Param(format!("need 2 <= folds <= n ({n}), got {k}")))
            }
            Folds::Interleaved(k) => (0..n).map(|i| i % k).collect(),
            Folds::Contiguous(k) => (0..n).map(|i| i * k / n).collect(),
            Folds::Custom(v) => {
                if v.len() != n {
                    return Err(ChemoError::Param("custom fold vector length != n".into()));
                }
                v.clone()
            }
        };
        Ok(seg)
    }

    /// `(train, test)` row indices for each segment.
    pub fn splits(&self, n: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
        let seg = self.assign(n)?;
        let k = seg.iter().max().map_or(0, |m| m + 1);
        let out: Vec<_> = (0..k)
            .map(|f| {
                let (test, train): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| seg[i] == f);
                (train, test)
            })
            .filter(|(_, test)| !test.is_empty())
            .collect();
        if out.len() < 2 {
            return Err(ChemoError::Param("cross-validation needs at least two non-empty segments".into()));
        }
        Ok(out)
    }
}
