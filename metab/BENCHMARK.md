# Feature-finding benchmark: MTBLS733

## Data

MetaboLights MTBLS733 (Li et al. 2018, Anal Chim Acta 1029:50), a benchmark
built for comparing metabolomics software:

- **Samples:** two mixtures of 1100 standards, SA1-SA5 and SB1-SB5.
- **Instrument:** Q Exactive HF, positive ESI, C18, 40 min runs, MS1 only.
- **Published answers:** 836 standard features with formula, m/z and RT.
  130 compounds vary between the mixtures with a known SB:SA ratio (1/16
  to 16); the rest are at 100 nM in both.

## Reproducing

The data and outputs live under `/husky/temp/metab/bench/MTBLS733/`.

1. `metab/tools/bench_run.sh <dir> pos 1e4`: converts .raw to mzML
   (`examples/to_mzml.rs`), then runs massmetab, OpenMS and asari.
2. `metab/tools/mtbls733_standards.py`: builds `standards.tsv` from the
   study's metabolite table. Ions are re-derived from m/z; the table labels
   them all "[M-H]+".
3. `massmetab align raw/S{A,B}{1..5}.raw -o ours_align/matrix.tsv`.
4. `metab/tools/score_standards.py <dir>`.

Reference tools: asari 2.1.19 with defaults, and OpenMS 3.6.0 via pyopenms.
For OpenMS: MassTraceDetection at 10 ppm with noise 1e4,
ElutionPeakDetection with FWHM 5 s, FeatureFindingMetabo with no isotope
model. Full parameters are in the header of each OpenMS table. massmetab
ran with its defaults.

## Results (2026-12-14)

A standard is found in a run when a feature lies within 5 ppm and 15 s of
its published m/z and RT. Column meanings:

- **recall/run:** the fraction of standards found, averaged over runs.
- **CV:** the median replicate CV of the area at equal concentration.
- **FC:** observed against expected log2(SB/SA) for the varying
  standards.
- **candidates/hit:** features within tolerance of a found standard
  (redundancy).

asari's per-run tables are slices of its aligned table. massmetab runs
with recalibration from background ions (the default) and merges drift
chains in alignment.

Standards: 836; tolerance 5.0 ppm, 15.0 s of the published RT.

| tool | features/run | recall/run | in all 10 | RT err med / p95 (s) | ppm err med | candidates/hit | CV med (n) | FC r | FC med abs err (log2) | FC within 2x (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours | 38466 | 0.944 | 765 | 0.7 / 8.0 | 0.06 | 1.04 | 0.053 (1409) | 0.975 | 0.17 | 0.93 (75) |
| openms | 35319 | 0.942 | 752 | 0.7 / 8.0 | 1.74 | 1.02 | 0.057 (1402) | 0.981 | 0.15 | 0.94 (72) |
| asari | 50639 | 0.956 | 745 | 0.4 / 6.2 | 1.91 | 1.18 | 0.091 (1406) | 0.842 | 0.57 | 0.57 (69) |

Aligned tables (one consensus per standard: nearest in RT within the tolerances):

| table | consensus rows | standards found | with area in all 10 | CV med (n) | FC r | FC med abs err (log2) | FC within 2x (n) |
|---|---|---|---|---|---|---|---|
| ours aligned + gap filled | 80719 | 797 | 790 | 0.054 (1437) | 0.979 | 0.17 | 0.93 (75) |
| asari aligned | 72898 | 822 | 692 | 0.087 (1343) | 0.842 | 0.52 | 0.59 (66) |

Reading:

- **Per run:** massmetab matches OpenMS FeatureFinderMetabo on recall,
  RT and quantification, and finds more standards in all 10 runs (765 vs
  752).
- **Recalibration:** background ions alone (33-39 calibrants per run)
  bring the median m/z error from +1.1..+2.0 ppm to +0.06 ppm. The
  estimated offset rises with run order, from +1.0 ppm (SA1) to +2.1 ppm
  (SB4). OpenMS and asari keep the instrument's +1.7..+1.9 ppm.
- **asari:** finds slightly more standards per run, but its quantification
  is clearly weaker here: CV 0.09 against 0.05, and 57% of fold changes
  within 2x against 93%.
- **Aligned and gap-filled:** 790 of 836 standards have an area in all 10
  runs, against asari's 692, with fold changes as good as per run.
  - Before the merge of complementary consensus features, 85% of fold
    changes were within 2x. High-concentration standards drift by about
    20 s over the runs, and the greedy clustering split them in two.
- **Noise-level fills:** a gap-filled cell whose apex is below 3x the
  run's noise level (the median MS1 centroid intensity) gets `-1` in its
  `detected:` column: no peak in the window, and the area is noise or a
  signal below the detection limit. On MTBLS733, 270,169 of the 422,533
  filled cells (64%) are flagged. Of the standards' 7,970 cells, 7,884 are
  detected, 46 filled with a peak and 40 flagged (13 standards). Of those
  40:
  - 24 have a filled area of at least 0.3x the standard's median detected
    area. These are weak standards near the limit in every run (e.g.
    C14H11Cl3: filled 1.7-3.1e5 against 2.5-3.1e5 detected), so the signal
    is real but below the limit;
  - 16 have no signal in the window: the peak is outside it, e.g. a
    standard filled at 2e4 against 7e7 when detected.
- **Speed:** massmetab align on the 10 runs (7.3 GB .raw) takes about
  2.5 min wall time at 3.1 GB peak memory.
