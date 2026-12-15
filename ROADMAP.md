# crustMASS roadmap and parallel workstreams

Status as of 2026-12-14. Gap numbers refer to `OPEN_SOURCE_GAPS.md`.

## Workstreams

| Workstream | Location | Gap | State |
|---|---|---|---|
| A. DIA engine | `dia/` | 1, 9 | Active. Astral and QE competitive with DIA-NN; timsTOF behind at low prevalence. |
| B. Metabolomics LC-MS annotation | `metab/` | 2, 3 | Feature finding, recalibration, alignment (on par with OpenMS, ahead of asari on MTBLS733), entropy library search with curated MassBank, decoy q-values, formula ranking. Next: isomer-aware FDR, adduct-group formulas, open fingerprint model (B5). |
| C. Readers: SCIEX and mzPeak | `mzdata/` (fork) | 4 | Implemented. Native SCIEX, point and chunked mzPeak export, and reference comparisons across the native vendor readers. |
| D. Multivariate statistics (SIMCA-like) | `chemo/` | - | Done. All items below; checked against ropls, DESeq2, OmicsPLS, multiblock. |

Out of scope for now: the GUI (gap 6), GC-MS (7), biopharma (8), MS imaging (10)
and flux (11).

## Rules for parallel sessions

- Work on main and create no branches. Commit and push when appropriate, with no
  LLM attribution in commit messages.
- Stage only your own paths (`git add <paths>`, never `git add -A`). Run
  `git pull --rebase` before pushing.
- Conflicts are expected only in the root `Cargo.toml` (workspace members) and
  `Cargo.lock`. Resolve them by keeping both sides and re-running `cargo check`.
- mzdata is a submodule (mahogny/mzdata-fork). Commit and push there first, then
  commit the submodule pointer in crustMASS.
- Scratch data goes under /husky/temp, never into the repo. Third-party clones go
  in `ext/` (gitignored). Decompiled vendor code never enters the repo.
- Licences: Apache-2.0 or MIT for our code. Port only from OSI-licensed code that
  allows commercial use. Read restricted tools' papers, not their code.
- No non-ASCII characters in mzdata sources (its CLAUDE.md).

## B. Metabolomics LC-MS annotation (`metab/`)

Goal: an open, local annotator for untargeted LC-MS/MS that replaces the closed
parts of SIRIUS-style workflows and assigns annotation FDR.

1. Feature finding on centroided LC-MS (mass traces, peak detection, isotope and
   adduct grouping, alignment across runs). Port ideas from asari (BSD), OpenMS
   (BSD) and mzmine (MIT).
2. Formula annotation: isotope pattern scoring, fragmentation-tree-free formula
   ranking from MS1 and MS2.
3. Spectral library search: spectral entropy similarity (MIT reference
   implementation), with libraries from MassBank and the CC0/CC-BY subsets of
   GNPS/MoNA only. The library curation is itself a deliverable.
4. Annotation FDR with decoy spectra or target-decoy formulas.
5. Later: an openly trained fingerprint or structure model (gap 2).

Benchmarks: the public MassBank/GNPS validation sets and a MetaboLights dataset
with known standards.

## C. Readers (`mzdata/`)

1. Native SCIEX `.wiff` and `.wiff2`. Supported modes include TOF,
   scheduled MRM-HR, quadrupole product-ion profiles, SIM, and nominal-mass MRM.
   Verified against vendor exports on real multi-sample files, including the
   ten-sample Analyst Enolase run and 67 SCIEX OS training injections. A
   synthetic archive exercised scan offsets above 4 GiB.
2. mzPeak reads point and chunk layouts, including delta, Numpress, and grid
   encodings. It writes point tables and lossless chunk tables for sorted
   signals. Deconvoluted peaks are stored as m/z, intensity, and charge.
   Auxiliary arrays, ion mobility, wavelength spectra, and imaging positions
   survive round trips.
3. The [validation manifest](validation/readers.tsv) includes Thermo, SCIEX,
   Agilent MassHunter, Agilent ChemStation, Waters, Shimadzu, and Bruker
   BAF, TSF, and TDF. The ChemStation reference uses an independent Rainbow
   decode of the MetaboLights acquisition.

## D. Multivariate statistics (`chemo/`)

A Rust library covering what SIMCA does, written for any numeric matrix: MS,
transcriptomics, imaging features or clinical tables. It must not depend on MS
crates, so it can be split out later.

- Preprocessing: centring, UV, Pareto, log, row normalisation, variance
  stabilisation, missing values.
- Models: PCA (NIPALS with missing data), PLS and PLS-DA, OPLS and OPLS-DA,
  O2PLS, multiblock and hierarchical models, batch evolution models.
- Validation: cross-validation (R2X, R2Y, Q2), permutation tests, CV-ANOVA.
- Diagnostics: Hotelling T2 with ellipse, DModX, VIP, S-plot and loadings,
  contributions.
- Data from many modalities: dense and sparse X.
- Pure Rust, with CPU and GPU backends behind one interface (GPU optional,
  behind a feature flag).
- henriksson-lab/sparse-opls (MIT, same author) is inspiration only: code may be
  copied (sparse X, DESeq2-style VST, CUDA via cuSPARSE/cuBLAS), but chemo does
  not depend on it or follow its design.
- Validate numerically against an open reference (R ropls, Bioconductor).
