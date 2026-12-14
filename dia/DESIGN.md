# massrust-dia: design

A library-free DIA proteomics search engine in Rust (gap 1 of
`../OPEN_SOURCE_GAPS.md`). Licence: Apache-2.0, so code from alphaDIA,
alphabase and alphadia-search-rs (Apache-2.0, MannLabs) can be ported with
attribution. Sage (MIT) and OpenSWATH/OpenMS (BSD) may also be read and
ported. DIA-NN is closed, so only its papers are used.

## Decisions (2026-12-12)

- Separate crate in `massrust/dia`: a library plus the `massdia` CLI. Raw data is
  read through the mzdata fork (`../mzdata`), using the native Thermo reader.
- First target: Thermo Orbitrap and Astral DIA. timsTOF diaPASEF comes later on
  the same core, with an optional mobility dimension.
- Predictors: existing open weights (see `../PREDICTOR_LICENSES.md`).
  AlphaPeptDeep generic MS2/RT/CCS models (Apache-2.0) are exported to ONNX
  offline and run with `tract`, which is pure Rust. `ort` may be added later
  behind a feature.
- Library defaults follow alphaDIA:
  - trypsin (cuts after every K/R);
  - 1 missed cleavage, length 7-35, charge 2-4, precursor m/z 400-1200,
    fragment m/z 200-2000;
  - fixed Carbamidomethyl@C; variable Oxidation@M and Acetyl@Protein_N-term,
    at most 2;
  - DIA-NN-style decoys (second and second-to-last residues mutated).

  Using the same defaults makes results directly comparable with alphaDIA.

## Pipeline

1. **Library.** FASTA, digestion, modifications, charges, decoys (`library.rs`).
   Then predicted fragment intensities, RT and (later) mobility for every
   precursor. Only the top-k fragments are kept.
2. **Run.** Centroided MS1 and MS2 grouped by isolation window, as compressed
   rows of f32 (`run.rs`). Thermo profile scans are replaced by the
   instrument's centroids.
3. **Calibration.** Search a subset of precursors over the whole RT range with
   wide tolerances. Then fit predicted-to-observed RT with LOESS (as
   alphadia-search-rs `calibration/loess.rs`) and the fragment and precursor
   m/z error, and narrow the tolerances. Iterate as alphaDIA's optimization
   loop does.
4. **Extraction and peak-group scoring.** For each precursor, take the
   fragment XICs within the RT window. Candidate peak groups come from
   fragment co-elution, from a convolution with a Gaussian kernel as
   alphaDIA does. The features include:
   - fragment correlations;
   - spectral angle to the prediction;
   - mass errors;
   - RT deviation;
   - MS1 isotope pattern and correlation;
   - fragment coverage.
5. **FDR.** Semi-supervised target-decoy classification: first LDA, then a
   small MLP as alphadia-search-rs `mlp/` does. q-values come at precursor
   level, then protein grouping and protein q-values.
6. **Quantification.** Fragment-area precursor quantities; across runs,
   match-between-runs and MaxLFQ-style protein quantities.
7. **Output.** `precursors.tsv` and `protein_groups.tsv`, with column names
   close to alphaDIA and DIA-NN where meanings agree.

## Validation

- Unit tests against hand-computed masses and alphabase behaviour.
- Test data in `/husky/otherdataset/ms/dia` (see its `MANIFEST.md`): runs with
  deposited DIA-NN or alphaDIA results, and mixed-species benchmarks with
  known ratios. The measures:
  - identifications at 1% FDR;
  - overlap with DIA-NN and alphaDIA;
  - entrapment or species-based FDR checks;
  - quantitative accuracy against the known ratios.

## Milestones

- [x] M1: crate, FASTA, digestion, modifications, decoys, fragments, run
  loading.
- [x] M2: predictors.
  - AlphaPeptDeep is exported to ONNX (`tools/export_peptdeep.py`) and run
    with tract.
  - Rust agrees with peptdeep to 1e-5 (`predict::tests`).
  - About 850 targets/s on 40 cores; decoys reuse their target's predictions.
  - The library is cached on disk (bincode).
- [x] M3: XIC extraction, candidate selection, 24 features, a two-pass
  calibration (RT curve, fragment and MS1 offsets and tolerances).
- [~] M4: scoring and output.
  - LDA rounds, then a 2-fold cross-fitted MLP (64-32), target-decoy
    competition and q-values; `precursors` TSV output;
    `tools/compare_reference.py`.
  - First result, 2026-12-12, Astral 15 min (PXD070049 A), on a 30k-target
    slice of the HYE library:
    - 574 precursors at 1% FDR;
    - 544 of the 861 reachable DIA-NN 2.5.1 identifications found;
    - 14 of our 574 are found by neither DIA-NN nor alphaDIA.
  - Full HYE library (11.2M precursors), same run, 2026-12-13:
    - 47,301 precursors and 5,049 protein groups at 1% FDR;
    - DIA-NN 2.5.1: 116,189 precursors, 10,857 protein groups;
    - we find 44,879 of DIA-NN's precursors (39%);
    - 722 of ours (1.5%) are found by neither DIA-NN nor alphaDIA;
    - 23.5 min wall clock, 19 GB peak memory (library load 41 s, run load
      132 s, main pass extraction 7 min, scoring 11 min).
  - Same run, 2026-12-13, after a ridge retention time correction on
    sequence composition (q95 error 52 s to 36 s, window 188 s to 109 s),
    a 150k-target calibration sample, MLP training on all targets or on
    confident targets (whichever gives more identifications), whole-peak
    MS1 features:
    - 87,641 precursors and 8,333 protein groups at 1% FDR (41 min);
    - 79,866 of DIA-NN's 116,189 precursors (69%); 3.2% of ours in neither
      reference.
  - Entrapment checks, 2026-12-13. The first two designs were flawed:
    - Design: 15% of the HYE proteins plus shuffled
      (`tools/make_entrapment.py`) or Arabidopsis
      (`tools/make_foreign_entrapment.py`) entrapment proteins.
    - Flaw: 85% of the proteins in the sample were then absent from the
      library, so entrapment peptides identical or nearly identical
      (isobaric swaps such as TV/SI) to them matched real signal. Examples:
      ubiquitin, tubulin, HSP70, DDX5.
    - Their estimates (1-2% shuffled, 3-9% Arabidopsis at q 0.01) are
      therefore not FDR measurements.
    - Correct design: the full HYE library plus the reviewed Arabidopsis
      proteome UP000006548 (`massdia merge`), with entrapment peptides
      identical to an HYE peptide (I = L) left out; 16.98M precursors,
      entrapment-to-target ratio r = 0.508.
    - Result at q 0.01 (`tools/entrapment.py`; lower bound and combined
      estimator of Wen et al. 2025):
      - first pass, run A: 76,951 precursors, FDP 0.49% to 1.45%; run B
        similar;
      - second pass with a refined library selected per run: 0.68% to
        2.0% (inflated, see M5);
      - second pass with experiment-wide selection (runs A and B: 88,400
        and 89,238 precursors): 0.52% to 1.53%. For a refined library
        the original r is used.
    - The combined estimator is an upper bound, so the FDR is controlled
      at about the nominal level.
  - Target-decoy competition now needs both members of a pair searchable:
    a target whose decoy falls outside every window no longer wins
    unopposed.
- [x] M5: protein inference, quantification, match-between-runs.
  - `src/protein.rs`: per-run parsimony groups with picked q-values.
  - `src/refine.rs` (`massdia refine`): a refined library from the
    first-pass identifications of all runs, with observed retention times
    and fragment intensities.
    - Pair selection is experiment-wide: the best run-level q of each
      target-decoy pair, cut where decoy winners are at most 1% of target
      winners. Per-run selection (keep a pair found in any run) let the
      FDR of the union grow with the number of runs.
    - A decoy mirrors its target: the same retention time, and the same
      intensity per fragment kind.
  - Searching each run with the refined library is a second search with
    empirical spectra and match-between-runs.
  - `src/quant.rs` (`massdia quant`): experiment-wide q-values, parsimony
    protein groups with picked q-values, and MaxLFQ.
  - Precursor quantities: the summed traces of up to 6 well-correlated
    fragments, less baseline.
  - Astral HYE A vs B (ProteoBench module 7 runs), `tools/ratio_eval.py`:
    - first pass: 96,810 precursors, 10,762 protein groups; precursor
      log2FC median |error| 0.268; E. coli -1.82 (expected -2);
    - second pass: 104,589 precursors, 11,698 protein groups; median |error|
      0.325; E. coli -1.68 at precursor level, -1.46 at protein level;
    - DIA-NN 2.5.1 on the same runs: 126,081 precursors, 11,076 protein
      groups; median |error| 0.331; E. coli -1.85;
    - the compression comes from precursors carried from run B into run
      A, where E. coli is 4 times lower (identified in one run in the first
      pass: E. coli -1.51; new in the second pass: -1.02).
  - After the experiment-wide refine selection and best-run q-values in
    `quant` (2026-12-14):
    - first pass: 98,517 precursors, 10,940 protein groups; precursors
      median |error| 0.268, E. coli -1.82; proteins 0.156, E. coli -1.80;
    - second pass: 97,811 precursors (95,815 and 96,017 per run), 11,035
      protein groups; precursors 0.322, E. coli -1.70; proteins 0.194,
      E. coli -1.56.
    - The second pass identifies 14% more per run but its ratios are
      compressed. Precursors with a high fragment correlation have
      accurate ratios (correlation >= 0.71 in both runs: E. coli -1.80,
      median |error| 0.213). Restricting MaxLFQ to such precursors did not
      improve protein ratios, so the option exists (`min_quality`) but is
      off.
    - For quantification the first-pass tables are the better choice
      until the second pass interference is handled.
- [~] M6: other instruments and speed.
  - Thermo raw loading 132 s to 15 s. mzdata `new_without_checksum` skips
    the SHA-1 of the whole file, and the reader is now `Clone`, opened once
    and cloned per worker.
  - A coarse per-scan m/z index (8 Th bins): peak lookups were 60% of the
    search; CPU time -24%.
  - MLP training parallel over batch chunks (deterministic); at most 150k
    rows per class.
  - Q Exactive HF-X (PXD028735 A, 8 Th staggered windows, 2 h gradient),
    first pass:
    - 54,247 precursors;
    - DIA-NN 1.9.2 reports 84,418, and we find 51,147 of them.
  - Exploris 480 (ProteoBench 70_20_10_2, wide windows): 22,561
    precursors; DIA-NN reports 59,808, and we find 21,185 of them.
  - timsTOF `.d` input (PXD080610, timsTOF Ultra, 140 SPD, 7 min):
    - with mobility summed per diaPASEF window, fragments from co-eluting
      peptides of the whole window overlap: 4 precursors on the full
      library, 4,874 on a library of DIA-NN's 8,529;
    - points now keep their 1/K0; lookups are restricted to the expected
      mobility (library CCS converted as alphabase does, then a linear
      calibration, tolerance 4 times the median deviation, initially
      0.06); features `im_deviation` and `im_spread` (intensity-weighted
      spread of the fragments' mobilities at the apex); subset library:
      6,426;
    - the full library still fails (calibration finds almost nothing,
      also with a calibration sample enlarged up to 9.6M targets).
      Diluting DIA-NN's precursors with other library precursors shows
      the loss of separation: 1:1 5,745; 1:7 5,527; 1:65 4,260 (3,621
      without `im_spread`); the full library is about 1:660. RT
      residuals are not the cause (median 4.5 s, q95 15.5 s).
    - Peak detection in retention time and mobility together
      (`search::select_2d`: per-fragment grid of scans by 0.004 1/K0 bins,
      separable Gaussian smoothing, 2D local maxima; features within
      +-0.02 of the candidate's apex mobility): dilutions 1:1 6,484; 1:7
      6,135; 1:65 4,804; with the combined initial score (below) 1:65
      4,959.
    - Full library with 2D detection (2026-12-14): calibration needed the
      sample enlarged to 2.4M targets (204, then 531 identifications);
      1,664 precursors and 628 protein groups at 1% FDR, 1,567 of them
      among DIA-NN's 8,529; 2 h 6 min.
    - `.d` loading is parallel (16 readers on contiguous parts): 53 s; 19
      GB for the run, mostly 550M MS1 points with mobility.
    - 2D scoring skips mobility columns without points, rows outside the
      retention time kernel of a point and `ln_1p` of empty cells (exact:
      identical results): the 1:65 library from 1,598 s to 737 s.
    - mzdata `TDFSpectrumReader::new_without_checksum` (each of the 17
      readers hashed the 1.8 GB `analysis.tdf_bin`).
    - With today's speedups and the selection start: the same 1,664 in
      5,430 s. The combined start does worse in calibration on the full
      library (4, 176, 124 identifications at samples of 0.3M, 1.2M and
      4.7M targets), so the full library runs with
      `--initial-score selection`.
    - Diagnosis on the full library: for 84% of DIA-NN's precursors our
      best candidate is within 6 s of DIA-NN's apex, so peak picking is
      mostly right; of those only 22% pass 1% FDR. With 4.7M decoys a
      precursor must beat about the 99.9997th decoy percentile. 75% of
      the decoys above the 99.99th percentile elute in 60-120 s (the
      crowded first quarter of the 7 min gradient) and are short
      (median length 9).
    - Observed retention time as a feature (`rt`) and MLP self-training
      on targets at 5% FDR (`--mlp-self-rounds`, default 2, kept only when
      it gains; in practice it helps in calibration, not in the main
      pass): 1:65 4,959 to 5,182; full library 1,664 to 2,231 precursors
      (2,094 among DIA-NN's), 700 protein groups, 2,537 s (calibration
      now succeeds at 1.2M targets). Astral A full library 85,254 to
      89,559 (8,212 protein groups); Astral 10% library 8,739 to 9,314.
    - Open: better separation at low prevalence, e.g. a feature for
      fragments already explained by a co-eluting identification.
  - Second pass from a single run adds nothing (QE 54,247 to 53,785;
    Exploris 22,561 to 22,466): the refined library holds only that run's
    identifications. Its use is multi-run match-between-runs.
  - MLP training variance: adding one constant feature changed only the
    random initialisation and moved Astral A from 87,934 to 82,811
    precursors (on the 10% library the final counts agree within 0.2%).
    Constant features are now left out of scoring, and each fold trains
    an ensemble of 5 networks from different seeds with averaged logits
    (`--mlp-ensemble`, `--mlp-seed`): Astral A single networks 85,227 and
    82,829 (seeds 1, 2), ensembles 85,254 and 86,204 (seeds 1, 101).
  - Initial score of the semi-supervised rounds: a fixed sum of
    standardised features (`--initial-score combined`, default) instead
    of the selection score. On timsTOF at 1:65 it keeps 49% of DIA-NN's
    identifications above the 99.9th decoy percentile (selection score:
    10%); Astral 10% library unchanged (8,739 vs 8,738).
