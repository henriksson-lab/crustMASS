# chemo: design notes

Multivariate statistics in the style of SIMCA, for any numeric matrix (MS,
transcriptomics, imaging features, clinical tables). The crate has no MS
dependencies; it needs only rayon (plus cudarc for the optional GPU backend),
so it can be split out later. See ROADMAP.md, workstream D.

## Modules

| Module | Contents |
| --- | --- |
| `mat` | Dense column-major `Mat`, `NaN` = missing. NIPALS kernels (`X'u`, `Xw`, deflation) that skip missing entries, parallel over rows (rayon). |
| `kernel` | The backend interface. `Kernel`: products with the scaled, deflated matrix, deflation, sums of squares, row subsets. `Data`: anything a model can be fitted on. `DenseKernel` (explicit copy, missing values) and `ImplicitKernel<L: LinOp>` (centring, scaling and deflation applied as rank-one corrections on top of a fixed operator, so sparse and GPU matrices are never densified). |
| `sparse` | `CsrMat` (shared CSR storage) implementing `LinOp` and `Data`. |
| `gpu` | Feature `cuda`: `GpuMat`, a dense (cuBLAS `gemv`) or CSR (cuSPARSE `SpMV`) matrix on the device implementing `LinOp`/`Data`. |
| `preprocess` | `ColumnScaler` (none, centre, Pareto, UV), log transform, generalised log, row normalisation (total sum, median, unit norm, PQN), imputation, zero-variance detection. |
| `qc` | QC-based drift and batch correction (robust LOWESS of the QC injections against injection order per feature and batch, or the QC median; multiplicative or additive), batch median correction without QC, QC RSD, D-ratio, missing fraction per group and the 80% rule, blank ratio filter. |
| `vst` | DESeq2-style variance-stabilising transform for counts: size factors (median ratio, poscounts, total count), per-feature negative binomial dispersion (Cox-Reid adjusted MLE), parametric trend `a0 + a1/mu` (gamma GLM, identity link, iterative outlier exclusion), closed-form VST. Dense and sparse input. |
| `pca` | NIPALS PCA with missing data, SIMCA-style element-wise cross-validation (Q2 per component; autofit by Q2), projection of new rows. |
| `pls` | NIPALS PLS (one or more responses) and PLS-DA, W*, coefficients (also for unscaled data), VIP, CV Q2 and CV predictions, autofit. |
| `opls` | OPLS and OPLS-DA for one or several responses and two or more classes: `A` predictive components (default: rank of Y, i.e. `G - 1` for `G` classes) and `K` orthogonal ones, CV Q2 and predictions, VIP4 predictive and orthogonal, S-plot per predictive component, autofit, prediction. With one response it is the usual single-y OPLS (checked against ropls); with several (Trygg and Wold 2002), each orthogonal weight is a PLS loading with the span of `E'Y` removed, so the orthogonal scores are uncorrelated with every response. ropls has no multi-response OPLS, so that case is checked by identities in `tests/features.rs` (orthogonality to Y, `K = 0` equals PLS, coefficients, projection, sparse = dense). |
| `o2pls` | O2PLS: the simultaneous algorithm (as OmicsPLS) and the sequential Trygg-Wold one; joint, X-orthogonal and Y-orthogonal parts, inner relations, both-way prediction, R2/Q2 per part. Wide blocks use a subspace-iteration SVD of `X'Y` without forming it. |
| `multiblock` | MB-PCA and MB-PLS (concatenated block-scaled blocks; super weights, block weights, block scores, block importance), hierarchical models (base PCA/PLS per block, top PCA/PLS on their scores). |
| `consensus` | Consensus OPLS(-DA) (Boccard and Rutledge 2013): block kernels normalised to unit Frobenius norm and weighted (RV with Y by default) into a consensus kernel; fitted as OPLS of the concatenated, block-weighted blocks, which equals kernel OPLS with the linear kernel. Block contributions (lambda), block loadings, prediction. Checked against R ConsensusOPLS as a black box (`tests/consensus.rs`, see below). |
| `batch` | Batch evolution models (Wold 1998): observation-level PLS against maturity, per-batch score/DModX trajectories on a common maturity grid, control bands, monitoring of new batches, batch-level models on unfolded trajectories. |
| `multilevel` | Paired and repeated-measures designs: within-subject matrix, cross-validation segments by subject, multilevel PLS-DA/OPLS-DA (Westerhuis 2010) with permutations restricted to subjects, paired differences for OPLS-EP (`Opls::fit_ep`, Jonsson 2015) with a sign-flip permutation test. |
| `importance` | Selectivity ratio by target projection (Rajalahti 2009) and significance multivariate correlation, sMC (Tran 2014), per response of a PLS or OPLS model, with F-based p-values. Checked by identities in `tests/importance.rs`: for a one-component PLS the selectivity ratio is `R2_j / (1 - R2_j)`, the OPLS target-projected score is the predictive score, sMC against a dense evaluation of its definition. |
| `diagnostics` | `LatentModel` (implemented by PCA, PLS and OPLS): Hotelling T2 and its F-based limit and ellipse, DModX (normalised, with SIMCA's correction factor) and its limit, R2 per variable, score/T2/residual contributions, projection of new rows. |
| `jackknife` | Jack-knife standard errors and t-intervals (`G - 1` degrees of freedom) for coefficients (scaled or original units), loadings and VIP of PLS and OPLS, from the models refitted without each CV segment (kept during the fit); centred on the full model (Martens and Martens 2000, default) or the segment mean (Tukey). |
| `validation` | Permutation tests for R2Y and Q2 (p-values, SIMCA intercepts), CV-ANOVA, confusion matrices. |
| `stats` | F, t, chi-squared and normal distributions and quantiles, incomplete beta/gamma, a seeded xoshiro256** generator. |
| `linalg` | Small dense helpers: Jacobi eigen-decomposition, SVD, Gram-Schmidt, symmetric inverse. |
| `io` | TSV/CSV tables with row and column names, text metadata, Matrix Market. |
| `cv` | Segment assignment: interleaved (default, 7), contiguous, custom. |

Models take unscaled data and store their scaler, so `predict`/`transform` take
raw data too. Per-sample steps (log, normalisation, imputation, VST) are
applied by the caller. Components follow a sign convention (largest loading
positive for PCA), so CPU, sparse and GPU fits agree exactly.

## Backends

Every model is generic over `D: Data`. A model asks its data for a kernel for
a given column scaler and only ever talks to the kernel, so dense, sparse and
GPU data go through the same code, including cross-validation (which takes
row subsets of the kernel) and diagnostics. `ImplicitKernel` keeps
`E = (X - 1 m') S^-1 - sum_k t_k p_k'` implicit and updates residual sums of
squares exactly as `ss += -2 p'E't + t't p'p`, so a GPU or sparse fit costs
two matrix-vector products per NIPALS iteration. Missing values need the dense
kernel.

`tests/features.rs` checks that dense and sparse fits agree to 1e-8 for every
model, CV result and diagnostic; `tests/gpu.rs` does the same for the GPU
(`cargo test -p massrust-chemo --features cuda`; it skips without a device).

## Performance

NIPALS is the power method on `E'E`, so it needs many iterations when the
leading eigenvalues are close (1500 for one component of a 1000 x 5000
matrix with eigenvalues 860 and 789). Without missing values each PCA
component is therefore started from a Lanczos estimate (restarted, full
reorthogonalisation, Krylov basis up to 64 vectors, in the smaller of row
and column space). Lanczos converges with the square root of the gap, and
the NIPALS loop then stops after an iteration or two at the same fixed point,
so results are unchanged (`Pca::iterations` counts operator applications).
With missing values NIPALS is not an eigenproblem and runs as before. The
Ritz pair comes from the tridiagonal matrix by bisection and inverse
iteration (O(m) per step rather than a dense eigensolver), and the
reorthogonalisation runs single-threaded below 131072 entries, where thread
wake-ups cost more than the arithmetic. On the GPU the whole iteration
stays on the device (`DevKrylov` in `gpu.rs`): centring, scaling and the
rank-one deflations are applied with cuBLAS around the products, the Krylov
basis is a device matrix reorthogonalised with two `gemv` per pass, and
only scalars cross to the host. Row subsets (cross-validation) are handled
with a row mask.

Dense products without missing values use a vectorised path (column blocks
in parallel for `Xw`, four-accumulator dot products for `X'u`). The GPU
keeps a sparse matrix and its transpose, so both products are forward
SpMV. PCA cross-validation densifies held-out rows in chunks of about
32 MB.

`examples/bench.rs` times PCA and OPLS (`cargo run --release -p
massrust-chemo --example bench --features cuda`). On a 40-thread machine
with a Quadro RTX 5000, under other load (load average 40), so CPU times
vary by a factor of two between runs:

| data | model | CPU | GPU |
|---|---|---|---|
| dense 1000 x 5000 | PCA, 5 components | 0.35 s (105 s before Lanczos and the dense fast path) | 0.27 s |
| dense 1000 x 5000 | PCA, 3 components, 7-fold CV | 2.4 s | 0.92 s |
| dense 1000 x 5000 | OPLS 1+2, 7-fold CV | 1.6 s | 0.21 s |
| sparse 20000 x 20000, 4M nonzeros | PCA, 5 components | 8-18 s | 0.80 s (7.9 s with Lanczos on the host) |
| sparse 20000 x 20000, 4M nonzeros | PCA, 3 components, 7-fold CV | 11 s | 8.2 s |
| sparse 20000 x 20000, 4M nonzeros | OPLS 1+2, 7-fold CV | 0.57 s | 0.22 s |

The sparse PCA components 2-5 are noise with nearly equal eigenvalues
(4.15, 4.12, 4.08, 4.06) and take 130-290 operator applications each. With
cross-validation the time goes to PRESS, which densifies the held-out rows
on the host.

VST on sparse counts reads features from the transposed CSR matrix (12
bytes per nonzero, no other copy). Each gene's dispersion maximises the
Cox-Reid likelihood over a 41-point grid in `log alpha`, then by Brent's
method; the likelihood is evaluated with one `log1p` per sample, with
`ln mu` precomputed and the log-gamma ratios accumulated over the distinct
counts. On 20000 x 5000 counts with 23M nonzeros the fit went from 500 to
250 CPU seconds (`examples/vst_bench.rs`), with the same trend; the
remaining time is that one logarithm per sample and evaluation.

## Saving models

With the `serde` feature every fitted model, its options and the result types
(jack-knife, permutation test, CV-ANOVA, batch trajectories) derive
`Serialize` and `Deserialize`; the crate chooses no format. `Mat` serializes
as `{nrows, ncols, data}` in column-major order with `NaN` as `null`, so
missing values survive JSON. Data backends (`CsrMat`, `GpuMat`) and kernels
are not serializable: a model never holds its training data, only results.
`tests/serde.rs` checks that every model type round-trips through JSON
unchanged and predicts identically afterwards.

Models keep the options they were fitted with (`Pca::options`,
`Pls::options`, `Opls::options`, `ConsensusOpls::options`; component counts
as given, `None` when selected automatically), so a loaded model can be
refitted: `Pls::permutation_test`, `Opls::permutation_test` and
`Opls::permutation_test_ep` take the training data and refit with the
model's options and component counts, and `ConsensusOpls::permutation_test`
also refits the block weights, which depend on Y. The free functions in
`validation` fit the model first and call these. Models saved before the
field existed load with default options.

For discriminant models `response_classes()` names the class each dummy
column stands for: with two classes Y is a single indicator of the second
class.

## R package

`rpkg/` is an R package over the library (extendr; see its `tools/bundle.sh`
for a self-contained source package). R parses formulas (`y ~ . | subject`
for multilevel models), data frames and factors; everything else runs here.
A fitted model is held in R as the serde JSON of the Rust model, so it
survives `saveRDS` and loads in Rust. It wraps PCA, PLS(-DA), OPLS(-DA),
OPLS-EP, multilevel models, O2PLS, multiblock PLS and consensus OPLS(-DA),
with prediction, permutation tests, CV-ANOVA, jack-knife, VIP, S-plot,
selectivity ratio, sMC and diagnostics, and base-graphics plots of the numbers
the models hold (the T2 ellipse comes from Rust). It also wraps the QC
correction and feature filters of `qc`. `rpkg/tests/` compares it with ropls,
checks the QC correction against the same steps written with `stats::lowess`
and `approx`, and checks the interface.

## QC correction and the MS pipeline

`qc` holds the generic steps between a feature table and a model: drift and
batch correction from pooled QC injections, QC RSD and D-ratio, the
missing-value and blank filters. They take a matrix, an injection order, masks
and labels, so chemo stays free of the MS crates; metab and dia hand over a
sample x feature table with a sample sheet (injection order, sample type,
batch, group). Our LOWESS agrees with R's `stats::lowess` (`delta = 0`) to
1e-12, ties and outliers included (`tests/data/lowess.json`, from
`tests/reference/gen_qc.R`). The trend is interpolated linearly between QC
injections and held constant outside them rather than extrapolated.

## Validation against ropls

`tests/ropls.rs` compares every model with R ropls 1.44 on synthetic data
(PCA with four scalings, log10 and missing values; PLS single, multi-response,
autofit, missing, PLS-DA; OPLS, OPLS-DA, autofit, Pareto, missing). Scores,
loadings, weights, W*, C, U, VIP and fitted values agree to 1e-6 relative;
R2X, R2Y, Q2 and RMSEE agree within ropls' rounding to three decimals.

The same comparison runs on real data: the sacurine urine LC-MS dataset
shipped with ropls (183 samples x 109 metabolites; Thevenot et al. 2015,
MetaboLights MTBLS404, CC0), with PCA (UV, Pareto), PLS-DA and OPLS-DA on
gender, PLS and OPLS on age, and PLS on age and BMI, all with ropls'
automatic component selection. These fixtures also carry Hotelling T2, DModX
and their 95% limits, computed in R from ropls' scores and residuals with
SIMCA's formulas (ropls does not report them); ours agree to 1e-6.

To regenerate the fixtures (needs R with ropls and jsonlite):

    cd chemo && Rscript tests/ropls/gen_fixtures.R tests/data
    cd chemo && Rscript tests/ropls/gen_sacurine.R tests/data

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
  Q2 < 0.05 (Q2 < 0 above 100 observations).
- OPLS autofit: the predictive component must pass the PLS rule; orthogonal
  components are added (at most 9) while each raises the cross-validated Q2
  (of the refitted OPLS model) and R2Y by at least 0.01. If the first does
  not, ropls builds no model and we return `NoSignificantComponent`. This
  often equals `A - 1` for the PLS autofit `A`, but not always (found on
  sacurine, where `A = 1` and one orthogonal component is kept).
- Two-class DA: y = 1 for the second class. ropls takes the order of the
  factor levels (sorted for character labels); `fit_da` sorts, and
  `fit_da_ordered` takes an explicit order.
- RMSEE is reported by ropls to three significant digits.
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

## Validation against R DESeq2, OmicsPLS and multiblock

`tests/reference.rs` uses fixtures from `tests/reference/gen_reference.R`
(R 4, DESeq2, OmicsPLS, multiblock, on synthetic data):

- Distributions (`pf`, `qf`, `pt`, `qt`, `pchisq`, `qchisq`, `pnorm`,
  `qnorm`): 1e-9 relative (1e-7 for `qf`, where R itself is inexact in the
  tails).
- VST (median ratio and poscounts): size factors and base means exactly.
  Per gene, our dispersion's Cox-Reid likelihood is at least DESeq2's (DESeq2
  stops its line search early, so its estimates differ by 1-4% for some
  genes). Given DESeq2's gene estimates, our trend fit matches its
  coefficients to 1e-4, and our closed-form VST matches DESeq2's
  `varianceStabilizingTransformation` given its coefficients. With our own
  estimates the transform agrees within 0.05 (median ratio) and 0.4
  (poscounts) log2 units. The poscounts difference is DESeq2's: for many
  low-count genes its line search starts on the flat boundary and returns
  the minimum dispersion although the likelihood has an interior maximum,
  and those genes then drop out of its trend fit.
- O2PLS against OmicsPLS `o2m` for four (joint, X-ortho, Y-ortho)
  configurations: weights, scores, loadings, inner relations, R2 parts and
  predictions to 1e-6 relative. OmicsPLS takes `n + max(nx, ny)` singular
  vectors and removes orthogonal components as blocks; we do the same in the
  default simultaneous algorithm.
- Jack-knife against R pls (`plsr` with `jackknife = TRUE` on globally
  scaled sacurine data, `center = FALSE`, seven interleaved segments): every
  segment model's coefficients to 1e-8 and `var.jack` (both centres) to 1e-7,
  for one and two responses. For OPLS with one response the jack-knife
  equals that of PLS with one more component (tested), since the
  predictions agree in every segment.
- MB-PLS against multiblock `mbpls`: super scores, block weights, block
  scores (multiblock reports scores of undeflated blocks; we keep both
  conventions) to 1e-6.

## Consensus OPLS against R ConsensusOPLS

ConsensusOPLS (GPL) is used as a black box: `tests/reference/gen_consensus.R`
runs it on synthetic blocks and stores its outputs. Its block kernels are the
order-one polynomial kernel `X X' + 1` divided by its Frobenius norm (offset
1 in chemo's options), and its block weights, which it calls RV, are neither
the RV nor the modified RV coefficient of the block with Y and are not
documented; chemo defaults to the RV coefficient and takes the package's
weights as `ConsensusWeight::Custom` for the comparison. Given those, the
normalised kernels agree to 1e-10, block contributions to 1e-8, predictive
and orthogonal scores up to scale (correlation 1 - 1e-10), and R2Y exactly.
Its R2X, computed from kernels, is below ours by a constant 1.7e-4 for every
component. Its leave-one-out Q2 re-centres each training fold, while chemo
keeps the global scaling as SIMCA and ropls do, so Q2 differs by up to 0.04.

## Paired designs

Multilevel models remove each subject's mean and fit the within-subject
matrix; cross-validation then leaves out whole subjects (interleaved or
contiguous segment counts become segments of subjects) and permutation tests
exchange labels only within subjects, since otherwise a held-out sample's
partner, centred on the same mean, leaks into training. OPLS-EP fits the
paired differences against `y = 1` without centring X or y, with X scaled
by `Scaling::UnitVarianceUncentred` (or `ParetoUncentred`); its permutation
test flips the signs of random pairs. No open reference implements either
with SIMCA's conventions, so `tests/multilevel.rs` checks exact identities:
with unit-variance scaling the OPLS-EP predictive weights are proportional to
the paired t-statistics, and with centring only the multilevel PLS-DA weight
is the mean paired difference. The R wrapper is expected to map formula
terms such as `| subject` onto `multilevel::Subjects`.

## Batch models

No open implementation of batch evolution models exists to compare with
(SIMCA's is proprietary). The observation-level model is a plain PLS,
validated against ropls; `tests/batch.rs` checks the batch-specific parts
against their definitions: with a grid on the observation times the
trajectories equal the model's own scores, predictions, T2 and DModX;
off-grid points are linear interpolations, also across batches of
different length and maturity range; the control bands are the mean and
sample standard deviation over batches at each grid point; the batch-level
matrix unfolds component-major.

## References

- NIPALS PCA/PLS with missing data: Wold et al. 2001; Nelson, Taylor and
  MacGregor 1996. SIMCA cross-validation: Wold 1978; Eriksson et al.,
  Multi- and Megavariate Data Analysis.
- OPLS: Trygg and Wold 2002; VIP4: Galindo-Prieto et al. 2014; S-plot:
  Wiklund et al. 2008.
- O2PLS: Trygg and Wold 2003; el Bouhaddani et al. 2018 (OmicsPLS).
- Multiblock: Westerhuis, Kourti and MacGregor 1998.
- Consensus OPLS-DA: Boccard and Rutledge 2013, Anal. Chim. Acta 769:30;
  RV coefficient: Robert and Escoufier 1976.
- Batch evolution: Wold et al. 1998.
- Multilevel PLS-DA: Westerhuis et al. 2010, Metabolomics 6:119. OPLS-EP:
  Jonsson et al. 2015, Metabolomics 11:1667.
- Selectivity ratio: Kvalheim and Karstang 1989; Rajalahti et al. 2009,
  Chemometr. Intell. Lab. 95:35. sMC: Tran et al. 2014, Metabolomics 10:1251.
- OPLS as a post-transformation of PLS: Ergon 2005; Kemsley and Tapp 2009
  (checked in `tests/consistency.rs`).
- Jack-knife: Efron and Gong 1983; Martens and Martens 2000.
- CV-ANOVA: Eriksson, Trygg and Wold 2008. Permutation p-values: Phipson and
  Smyth 2010.
- VST: Anders and Huber 2010; Love, Huber and Anders 2014 (DESeq2).
- PQN: Dieterle et al. 2006.
