# crustMASS roadmap and parallel workstreams

Status as of 2026-12-15. Gap numbers refer to `OPEN_SOURCE_GAPS.md`.

## Workstreams

| Workstream | Location | Gap | State |
|---|---|---|---|
| A. DIA engine | `dia/` | 1, 9 | Active. Astral and QE competitive with DIA-NN; timsTOF behind at low prevalence. |
| B. Metabolomics LC-MS annotation | `metab/` | 2, 3 | Feature finding, recalibration, alignment (on par with OpenMS, ahead of asari on MTBLS733), entropy library search with curated MassBank, decoy q-values, formula ranking. Next: isomer-aware FDR, adduct-group formulas, open fingerprint model (B5). |
| C. Readers: SCIEX and mzPeak | `mzdata/` (fork) | 4 | Implemented. Native SCIEX, point and chunked mzPeak export, and reference comparisons across the native vendor readers. |
| D. Multivariate statistics (SIMCA-like) | `chemo/` | - | Done. All items below; checked against ropls, DESeq2, OmicsPLS, multiblock. |
| E. DDA search, 4D LFQ and match-between-runs | `dda/` (new), shared core | 5 | Handover below. |
| F. Predictor fine-tuning and open model zoo | `predict/` (new) | 9 | Handover below. |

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

## E. DDA search, 4D LFQ and match-between-runs (handover)

Gap 5: no open tool does large-scale 4D (m/z, RT, mobility, intensity)
label-free quantification with match-between-runs (MBR) under FDR control at
MaxQuant/IonQuant quality. Sage (MIT) covers fast basic DDA search and basic
LFQ; FlashLFQ (LGPL: read, do not port) and IonQuant (academic-only: papers
only) set the quality bar.

Goal: a Rust DDA engine in `dda/` (binary `massdda`): database search, rescoring
with target-decoy FDR, protein inference, and 4D feature-based LFQ with MBR and
an FDR on transferred identifications. Thermo and timsTOF ddaPASEF first.

Reuse rather than rewrite:
- `dia/src/`: `fasta.rs`, `digest.rs`, `peptide.rs` (ProForma-like notation,
  modifications), `library.rs` (target-decoy library, `decoy::diann`),
  `protein.rs` (protein groups), `quant.rs` (MaxLFQ), `fdr.rs` (q-values, LDA),
  `mlp.rs` (MLP ensemble), `predict.rs` (AlphaPeptDeep RT/CCS/MS2 via ONNX and
  tract, for rescoring features as in MS2Rescore).
- `metab/src/`: `features.rs` (mass traces, peak detection), `align.rs`
  (alignment with gap filling), `recal.rs` (m/z recalibration).
- `mzdata` readers (Thermo native, Bruker TDF, SCIEX, ...); `run.rs` in dia shows
  parallel TDF/Thermo decoding.
- `ext/sage` (MIT): fragment index design, ion matching, LFQ; may be ported with
  attribution.

Shared core: copy what you need into a new crate (suggested `mscore/`) rather
than editing `dia/` or `metab/` in place; those are live tracks (A, B). Moving
them onto the shared crate comes later, agreed with those sessions. Keep
`mscore` free of track-specific logic.

Steps:
1. Search: fragment-index database search (Sage-like) with open precursor
   tolerance support, chimeric spectra (wide windows), target-decoy.
2. Rescoring: semi-supervised (Percolator-like, reuse `fdr.rs`/`mlp.rs`) with
   predicted RT, MS2 similarity and CCS from `predict.rs` as features.
3. 4D features: MS1 feature finding with mobility for timsTOF, isotope
   envelopes, charge states; link identifications to features.
4. Alignment and MBR across runs, with an FDR on transfers (e.g. decoy
   features or decoy transfers in the style of IonQuant's MBR FDR, from its
   paper).
5. Quantification: MaxLFQ over features (reuse `quant.rs`), normalisation.
6. Later: mass-offset and open search, glyco, labile modifications.

Data and benchmarks:
- ProteoBench DDA quantification module (HYE mixtures with known ratios; public
  submissions of MaxQuant, FragPipe, Sage, etc. to compare against). Download to
  `/husky/otherdataset/ms/dda/` with a MANIFEST.md like
  `/husky/otherdataset/ms/dia/MANIFEST.md`.
- The FASTA `/husky/otherdataset/ms/dia/ProteoBench_FASTA/` (HYE).
- Metrics: identified precursors and proteins at 1% FDR, MBR transfer FDR
  (entrapment or two-species designs), ratio accuracy (median absolute error
  against expected log2 A/B: human 0, yeast +1, E. coli -2), speed and memory.
- Compare with Sage run locally (MIT) and with the ProteoBench submissions.

## F. Predictor fine-tuning and open model zoo (handover)

Gap 9: predictors are mostly open code but Python-only, and model-weight
licences vary. The DIA engine runs AlphaPeptDeep generic models (Apache-2.0),
exported to ONNX and run with tract. Evidence that better models pay off
directly: predicting the timsTOF library with peptdeep's timsTOF instrument
setting gave +4.7% identifications (and +4.6% overlap with DIA-NN), while its
Astral setting cost 8% on Astral data, so the generic weights are uneven across
instruments.

Goal: fine-tuned and newly trained MS2, RT and CCS models with open weights,
per instrument family (Orbitrap/Astral, timsTOF, SCIEX TOF), exported to ONNX
and drop-in for `dia --models`. Training in Rust (burn or candle) is
preferred; Python training is acceptable if it produces open weights, but the
inference path stays pure Rust.

Current setup:
- Models: `/husky/otherdataset/ms/models/peptdeep/` (pretrained_models_v3.zip
  and `onnx/`: ms2.onnx, rt.onnx, ccs.onnx, peptdeep_features.json,
  peptdeep_reference.json, LICENSE.txt, NOTICE).
- Export: `dia/tools/export_peptdeep.py`; check: `dia/tools/check_onnx.py`.
  Python venv with peptdeep 1.5.1 and torch: make your own under
  /husky/temp (do not depend on another session's scratchpad).
- Inference contract: `dia/src/predict.rs` (input encoding: amino-acid indices,
  modification features, raw charge and NCE, instrument index; outputs RT, CCS,
  and b/y z1/z2 intensities). Tests `matches_peptdeep` and `batch_equals_single`
  need `MASSDIA_PEPTDEEP` set to the onnx directory. New models must keep this
  contract or extend it in a backward-compatible way (coordinate with track A
  before changing `predict.rs`).
- `massdia predict --instrument --nce` and `massdia repredict <lib>` build
  libraries with a given model directory.

Training data (licences must allow open redistribution of derived weights):
- Our own identifications: `massdia search` writes `<out>.emp.bin`
  (`pipeline::EmpiricalRun`: per passing precursor, observed RT and the
  fragment intensities of its library fragments; target-decoy winners at
  q <= max_q). Runs: Astral, QE HF-X, Exploris, timsTOF in
  `/husky/otherdataset/ms/dia/` (results under `out/`).
- Public resources: ProteomeTools (synthetic peptides, Orbitrap and timsTOF),
  and PRIDE datasets. Check each dataset's licence before use and record it.
- DIA-NN or other closed-tool outputs are for evaluation only, never labels.

Evaluation:
- Held-out spectral angle / Pearson for MS2, RT and CCS error on peptides
  never seen in training (split by peptide sequence).
- Downstream: identifications with `massdia search` at 1% FDR, using the
  standard test libraries (A has the commands): timsTOF 1:65 library
  `/husky/temp/tims_dil10.lib` (current 5,424 with timsTOF prediction), Astral
  10% library `/husky/otherdataset/ms/dia/libs/HYE_sub10.lib` (9,314), and the
  full libraries for final numbers. Use `repredict` to rebuild them with new
  models.
- Record model licences and provenance in `PREDICTOR_LICENSES.md` (the model
  zoo index).

Note: /data is nearly full. Keep training data, checkpoints and libraries on
/husky (`/husky/otherdataset/ms/models/` for released weights, /husky/temp for
scratch).
