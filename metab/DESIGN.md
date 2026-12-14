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
   Missing cells are gap-filled by integrating the raw MS1 signal over the
   consensus window mapped back to the run's time. Output: a matrix of
   areas plus detected/filled flags.
9. **Library search** (`library.rs`, `entropy.rs`, `annotate.rs`,
   `massmetab search`): MassBank records and MSP; spectral entropy
   similarity and Flash entropy search (identity, open, neutral loss,
   hybrid) ported from ms_entropy 1.6.2 (Apache-2.0) and checked against it
   to 1e-6. Library curation policy and rebuild: `LIBRARIES.md`.

## Next

- In-source fragment grouping, and adduct-group scoring that does not rely
  on one fixed adduct list.
- Mass recalibration per run: MTBLS66 runs sit at +6..+10 ppm against
  library masses (consistent between runs to about 1 ppm). Estimate the
  offset from confident library hits or known background ions.
- Compare alignment with asari's mass tracks, which avoid per-sample
  feature lists.
- Search: use precursor charge; GNPS/MoNA CC0/CC-BY subsets.
- Gap filling aware of the detection limit (noise-level fills compress
  fold changes; see BENCHMARK.md).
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
