# chemo: design notes

Multivariate statistics in the style of SIMCA, for any numeric matrix (MS,
transcriptomics, imaging features, clinical tables). The crate has no MS
dependencies and no runtime dependencies at all, so it can be split out later.
See ROADMAP.md, workstream D.

## Status

| Module | Contents |
| --- | --- |
| `mat` | Dense column-major `Mat`, `NaN` = missing. NIPALS kernels (`X'u`, `Xw`, deflation) that skip missing entries. |
| `preprocess` | `ColumnScaler` (none, centre, Pareto, UV), log transform, generalised log, row normalisation (total sum, median, unit norm, PQN), imputation, zero-variance detection. |
| `pca` | NIPALS PCA with missing data, projection of new rows. |
| `pls` | NIPALS PLS (one or more responses) and PLS-DA, W*, coefficients, VIP, CV Q2, autofit. |
| `opls` | OPLS and OPLS-DA (one predictive component, K orthogonal), CV Q2, VIP4 predictive and orthogonal, autofit, prediction. |
| `cv` | Segment assignment: interleaved (default, 7), contiguous, custom. |

Models take unscaled data and store their scaler, so `predict`/`transform` take
raw data too. Per-sample steps (log, normalisation, imputation) are applied by
the caller.

## Validation against ropls

`tests/ropls.rs` compares every model with R ropls 1.44 on synthetic data
(PCA with four scalings, log10 and missing values; PLS single, multi-response,
autofit, missing, PLS-DA; OPLS, OPLS-DA, autofit, Pareto, missing). Scores,
loadings, weights, W*, C, U, VIP and fitted values agree to 1e-6 relative;
R2X, R2Y, Q2 and RMSEE agree within ropls' rounding to three decimals.

To regenerate the fixtures (needs R with ropls and jsonlite):

    cd chemo && Rscript tests/ropls/gen_fixtures.R tests/data

Conventions established against ropls:

- Scaling uses the `n - 1` standard deviation; Pareto divides by its square
  root. Y is scaled like X.
- PLS Q2 follows SIMCA: seven interleaved segments (observation `i` in segment
  `i mod 7`); each component is cross-validated on the full-model deflated X
  and Y; `Q2_a = 1 - PRESS_a / RSS_{a-1}` and
  `Q2cum = 1 - prod(1 - Q2_a)`.
- OPLS Q2 refits the whole OPLS model in each segment (on the globally scaled
  data) and is `1 - PRESS / SS(y)`.
- PLS autofit: at most 10 components, stop when a component has R2Y < 0.01 or
  Q2 < 0.05 (Q2 < 0 above 100 observations). OPLS autofit takes `A - 1`
  orthogonal components, where `A` is the PLS autofit (at most 9).
- Two-class DA: classes are sorted and y = 1 for the second class.
- RMSEE = `sqrt(SS / (n - 1 - A))`; ropls pools it over responses.
- OPLS VIP4: with one predictive component it is `sqrt(K) |p| / |p|`; the
  orthogonal VIP weights each component by its SSX, since orthogonal
  components explain no Y.

Where we deliberately differ from ropls:

- PCA with missing values: ropls computes scores as if missing entries were
  zero, but its PLS and OPLS project on the observed part of the weight vector
  and rescale (Nelson et al. 1996). We use the rescaled projection everywhere
  by default; `MissingScores::Zero` reproduces ropls PCA. ropls PCA R2X with
  missing values also counts the model at the missing entries; ours sums over
  observed entries only.
- PLS with a single response: ropls reports the deflated y as U; we report
  `u = F c / (c'c)` as for several responses (and as ropls does for several).
- PCA autofit: ropls documents a "variance below the mean variance" rule but
  its behaviour does not follow it, so it is not reproduced. We keep components
  (at most 10) while their score variance exceeds the average variance per
  variable.
- Constant columns are kept (with divisor 1, so they are all zero after
  centring) instead of being dropped; their loadings are 0.
- PCA is always NIPALS; ropls uses SVD when nothing is missing. The results
  agree to 1e-6 or better in the tests.

## Next steps

Roughly in roadmap order:

1. Diagnostics: Hotelling T2 and its ellipse, DModX, S-plot, contributions,
   score/loading export for plotting.
2. Permutation tests for R2Y and Q2, and CV-ANOVA.
3. PCA cross-validation (Q2X), for autofit like SIMCA.
4. Variance stabilisation for counts (DESeq2-style VST) and sparse X, using
   henriksson-lab/sparse-opls as inspiration.
5. O2PLS, multiblock and hierarchical models, batch evolution models.
6. A backend trait over the NIPALS kernels in `mat` (CPU with rayon; GPU behind
   a feature flag).
