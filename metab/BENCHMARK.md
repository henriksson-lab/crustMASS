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

## Results (2026-12-14, massmetab at commit after 1cc6637)

A standard is found in a run when a feature lies within 5 ppm and 15 s of
its published m/z and RT. Column meanings:

- **recall/run:** the fraction of standards found, averaged over runs.
- **CV:** the median replicate CV of the area at equal concentration.
- **FC:** observed against expected log2(SB/SA) for the varying
  standards.
- **candidates/hit:** features within tolerance of a found standard
  (redundancy).

asari's per-run tables are slices of its aligned table.

Standards: 836; tolerance 5.0 ppm, 15.0 s of the published RT.

| tool | features/run | recall/run | in all 10 | RT err med / p95 (s) | ppm err med | candidates/hit | CV med (n) | FC r | FC med abs err (log2) | FC within 2x (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours | 38466 | 0.946 | 766 | 0.7 / 8.0 | 1.74 | 1.04 | 0.053 (1416) | 0.976 | 0.17 | 0.93 (73) |
| openms | 35319 | 0.942 | 752 | 0.7 / 8.0 | 1.74 | 1.02 | 0.057 (1402) | 0.981 | 0.15 | 0.94 (72) |
| asari | 50639 | 0.956 | 745 | 0.4 / 6.2 | 1.91 | 1.18 | 0.091 (1406) | 0.842 | 0.57 | 0.57 (69) |

Aligned tables (one consensus per standard: nearest in RT within the tolerances):

| table | consensus rows | standards found | with area in all 10 | CV med (n) | FC r | FC med abs err (log2) | FC within 2x (n) |
|---|---|---|---|---|---|---|---|
| ours aligned + gap filled | 85036 | 798 | 789 | 0.057 (1439) | 0.973 | 0.24 | 0.85 (74) |
| asari aligned | 72898 | 822 | 692 | 0.087 (1343) | 0.842 | 0.52 | 0.59 (66) |
Reading:

- **Per run:** massmetab matches OpenMS FeatureFinderMetabo on recall,
  RT, m/z and quantification. It finds more standards in all 10 runs (766
  vs 752).
- **asari:** finds slightly more standards per run, but its quantification
  is clearly weaker here: CV 0.09 against 0.05, and 57% of fold changes
  within 2x against 93%.
- **Aligned and gap-filled:** 789 of 836 standards have an area in all 10
  runs, against asari's 692. Gap filling makes the fold changes worse (85%
  within 2x). For compounds near absence in one mixture (1/16), it
  integrates noise and compresses the ratio. A detection-limit-aware fill
  is still to do.
- **Mass calibration:** the median m/z error is +1.7 ppm for every tool,
  so this is the instrument's calibration, not a tool effect.
- **Speed:** massmetab align on the 10 runs (7.3 GB .raw) took 2 min 38 s
  wall time at 3.1 GB peak memory.
