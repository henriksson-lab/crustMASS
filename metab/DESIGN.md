# massrust-metab: design

Untargeted LC-MS/MS metabolomics in Rust: workstream B of `../ROADMAP.md`,
gaps 2 and 3 of `../OPEN_SOURCE_GAPS.md`. Licence: Apache-2.0. Ideas and code
may come from asari (BSD-3), OpenMS (BSD-3) and mzmine (MIT); SIRIUS and
other restricted tools are used through their papers only.

## Decisions (2026-12-14)

- Separate crate in `massrust/metab`: a library plus the `massmetab` CLI.
  Raw data is read through the mzdata fork (`../mzdata`): Thermo `.raw` with
  the native reader (instrument centroids) and centroided mzML.
- A polarity-switching file becomes one run per polarity; features carry
  their polarity.
- Input is centroided. Profile data is rejected for now.
- Retention times are in seconds throughout.

## Pipeline

1. **Run** (`run.rs`): MS1 centroids as compressed rows (m/z in f64), MS2
   scans with precursor m/z and charge.
2. **Mass traces** (`traces.rs`): seeds in decreasing intensity above
   `seed_snr` times the noise level (the median MS1 centroid intensity),
   each extended in both directions with the nearest unused centroid within
   `ppm` of the trace's running weighted m/z, ending after `max_gap` missed
   scans. As OpenMS MassTraceDetection.
3. **Elution peaks** (`peaks.rs`): gaps filled linearly, Gaussian smoothing
   with a width from the expected FWHM, local maxima merged while the valley
   between them is above `valley_ratio` of the lower one, bounds at the
   valleys or where the signal falls to `edge_ratio` of the apex. Measures:
   apex RT (parabola), height, trapezoid area, FWHM, weighted m/z and its
   ppm spread, S/N against the noise level.
4. **Isotopes** (`features.rs`): in increasing m/z, each peak tries charges
   1..=3 and collects co-eluting peaks (apex within the monoisotopic peak,
   profile correlation >= 0.7) at k * 1.00336 / z. The M+1 ratio is bounded
   by the carbon count the mass allows. The charge with the longest pattern
   wins; isotope peaks are folded into their monoisotopic feature.
5. **MS2 linking**: each MS2 scan goes to the most intense feature whose m/z
   matches its precursor and whose peak contains its RT.
6. **Adducts** (`adducts.rs`): features with apexes within 3 s and
   profile correlation >= 0.8 are linked when two common adducts of the
   polarity ([M+H]+, [M+Na]+, [M+NH4]+, [M+K]+, [M+H-H2O]+, [2M+H]+,
   [2M+Na]+, [M+2H]2+; [M-H]-, [M+Cl]-, [M+FA-H]-, [M-H-H2O]-,
   [M+Na-2H]-, [2M-H]-, [M-2H]2-) give one neutral mass. Each connected
   group takes the neutral mass that explains most members. As CAMERA and
   mzmine ion identity networking.
7. **Output**: `features.tsv`, one row per feature, with polarity, isotope
   pattern, MS2 count, compound group, adduct and neutral mass.
8. **Alignment** (`align.rs`, `massmetab align`): per polarity, the run
   with most features is the reference. Landmarks are isotope-confirmed
   features that are each other's unique match; a robust LOESS of the RT
   difference, made monotone, warps each run. Features of all runs, most
   intense first, take the nearest feature of every other run (one per run)
   within ppm and an RT tolerance widened to half the FWHM for broad peaks.
   Consensus features at one m/z with overlapping RT ranges and no run in
   common are then merged: overloaded peaks move their apex with the amount
   injected (about 20 s over 10 runs on MTBLS733), and a greedy chain
   breaks there.
   Missing cells are gap-filled by integrating the raw MS1 signal over the
   consensus window mapped back to the run's time; a filled cell whose
   apex is below 3x the run's noise level is flagged (-1: no peak, the
   area is noise or below the detection limit). Output: a matrix of
   areas plus detected/filled flags.
9. **Recalibration** (`recal.rs`, `--recal auto|none|<tsv>`, default
   auto): after feature finding, each run's m/z error is estimated from
   calibrant ions: common ESI background ions by default (siloxanes,
   phthalates, fatty acid amides, PEG; fatty acids and PEG formate in
   negative mode), or a user list such as internal standards. Each
   calibrant takes its most intense feature (S/N >= 10) within 20 ppm. The
   median error is kept only when at least 3 calibrants agree within
   3 ppm; with 10 or more over 300 Th it is a Theil-Sen line in m/z. The
   correction is applied to the MS1 centroids, the MS2 scans and the
   features.
10. **Library search** (`library.rs`, `entropy.rs`, `annotate.rs`,
   `massmetab search`): MassBank records and MSP; spectral entropy
   similarity and Flash entropy search (identity, open, neutral loss,
   hybrid) ported from ms_entropy 1.6.2 (Apache-2.0) and checked against it
   to 1e-6. Library curation policy and rebuild: `LIBRARIES.md`.
   Identity search runs on a precursor-sorted library (`speclib.rs`,
   `massmetab index`): spectra cleaned, weighted and sorted by precursor
   with their decoys, memory-mapped, so a 1.9 million spectrum library
   opens in a millisecond. Flash is used for the precursor-free modes.

10b. **Annotation FDR** (`decoy.rs`, `massmetab search --decoys`, default
    naive): decoy spectra built from the cleaned target spectrum (naive,
    spectrum-based as Scheubert et al. 2017, or mirror: neutral losses as
    fragments), same precursor and entropy; target-decoy competition with
    the +1 correction gives q-values, pooled over all runs given to
    `massmetab search`. Calibrated at the formula level on
    MassBank-vs-MassBank and on EPA ENTACT mixtures, but not at the
    structure level: isomers dominate the wrong hits (`FDR.md`).
11. **Formulas** (`formula.rs`, `formula_score.rs`, `massmetab
    formulas`): candidate formulas for each feature's neutral mass (CHNOPS
    by default, optional F, Cl, Br, I, Si; Kind and Fiehn's seven golden
    rules), scored on mass error, isotope pattern (extracted from the raw
    scans, with an instrument isotope-ratio bias), MS2 fragments explained
    by subformulas, and a linear formula prior fitted to CC0/CC-BY MassBank
    formulas, and for adduct-group members every ion type that a reading
    of the group allows, with the other members' m/z as evidence. No
    fragmentation trees. Evaluation in `FORMULA.md`: 63-64% top-1 and 92-94%
    top-10 on the MTBLS733 standards from MS1 (close to the 64% / 94%
    with the true ion given), and 68% top-1 on MassBank spectra from MS2.

12. **Structure candidates** (`structure.rs`, `massmetab structures`,
    `tools/structure_model.py`, `tools/candidate_sources.py`): a network
    trained on the curated open library predicts a 2215-bit fingerprint
    (Morgan plus MACCS) from MS2. Candidates from open structure databases
    (PubChemLite, ChEBI, COCONUT and the library's own structures, 1.13 M
    in all, memory-mapped) are ranked by fingerprint log-likelihood, the
    share of the spectrum explained by subformulas of each candidate's
    formula, and a literature and database prior. The weights are fitted on
    validation spectra by conditional logit. The softmax gives a
    probability for each candidate, and from it an estimated FDR per
    feature; both assume the compound is among the candidates. The forward
    pass is in plain Rust. On ENTACT compounds held out from training: 65%
    top-1 and 95% top-10 among a median of 44 candidates (32% and 73%
    without the prior), with conservative probabilities (`STRUCTURE.md`).

## Next

- Structures: detecting compounds outside the candidate databases; the
  MS1 formula score (with halogens) as a ranking term (`STRUCTURE.md`).

- FDR: model isomer confusion (structure-level FDR); q-values per
  consensus feature after alignment (`FDR.md`).
- Formulas: pool members' isotope patterns and MS2 over the adduct group;
  estimate the isotope bias per run; fragment-level plausibility in the
  MS2 score.

- In-source fragment grouping, and adduct-group scoring that does not rely
  on one fixed adduct list.
- Recalibration from confident library hits, and RT-dependent mass drift.
- Compare alignment with asari's mass tracks, which avoid per-sample
  feature lists.
- Search: use precursor charge; GNPS/MoNA CC0/CC-BY subsets.
- Benchmark MS2 annotation on a dataset with MS2 and named standards
  (MTBLS733 is MS1 only).
- Then formula annotation and annotation FDR (ROADMAP B2, B4).

## Validation

- Benchmark against known standards (MTBLS733), with asari and OpenMS as
  references: `BENCHMARK.md`.

- Unit tests on synthetic traces and peaks (`cargo test -p massrust-metab`).
- Test files under `/husky/temp/metab/` (downloaded from MetaboLights):
  - MTBLS1210 `KC-3-pos.raw`: Q Exactive HF, polarity switching, sparse
    MS1 (72 scans per polarity): a smoke test only.
  - MTBLS66 `20130103_NP+ve_001.raw`: Q Exactive, positive mode, m/z
    from 200 (a non-polar extract), 2401 MS1 scans. First result
    (2026-12-14): 7804 peaks, 5954 features, 1391 with isotopes, 502
    adduct groups, in 1.8 s after a 0.9 s read. 89% of the MS2 scans
    (4233 of 4763) fall on a feature; 17 pairs of features share m/z and
    overlapping RT (split peaks). Median m/z spread within a peak is
    2.1 ppm.
  - MTBLS66 runs 001-006 aligned (2026-12-14): 4-11k features per run,
    30190 consensus features, 3329 detected in all of 003-006 (similar
    samples; 001 and 002 differ). Between runs, isotope-confirmed features
    agree to about 1 ppm (q10-q90 -1..+1.2) and RT shifts are 1-4 s (23 s
    for 001). Same-m/z consensus pairs with disjoint runs, 10-30 s apart,
    are spread evenly over that range: no sign of a systematic RT error.
    Feature finding, not alignment, limits completeness: even in the top
    height quartile, 12% of a run's features have no m/z match in another
    run.
  - Library search of MTBLS66 004 against curated MassBank (65169 positive
    spectra): 545 features with MS2, 48 annotated (similarity >= 0.5),
    0.9 s index build, 0.02 s search.
