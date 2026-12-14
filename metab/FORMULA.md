# Formula annotation: methods and evaluation

Workstream B item 2 of `../ROADMAP.md`. Code: `src/formula.rs` (elements,
formulas, isotope patterns, decomposition, Kind and Fiehn rules) and
`src/formula_score.rs` (scoring, `annotate_formulas`, TSV). Benchmarks:
`examples/formula_bench.rs`. Results from 2026-12-14.

## Method

Candidates are computed per adduct hypothesis, with the charge from
`Feature::charge`. A feature outside an adduct group gets [M+H]+ / [M-H]-
(or all common adducts with `all_adducts`). A feature in an adduct group
(`annotate_formulas`, `group_queries`; default, `--no-group` to turn off)
gets every ion type that a reading of the group gives it, plus
[M+H]+ / [M-H]-. A reading is a neutral mass, from one member under one
adduct, that explains two or more members (each taking its nearest adduct
within 10 ppm). The other members are partners: each one whose m/z a
common adduct of the candidate formula explains adds a likelihood-ratio
term (see the module documentation). Grouping alone picks one reading, and
when that reading is wrong it removed the true formula; now the readings
compete on isotopes, MS2, prior and partner masses. Without grouping
(`--no-group`, or `feature_query` alone), only the adduct from grouping is
used.

1. **Candidates:** decomposition of the neutral mass within `ppm` over the
   chosen elements (default CHNOPS; `ElementSet::all()` adds F 12, Cl 6,
   Br 4, I 4, Si 2), with the Kind and Fiehn rules: element counts per mass
   range (#1), SENIOR and LEWIS (#2), H/C and heteroatom/C ratios (#4, #5;
   extended ranges by default, since the common ranges reject ATP and
   hexose phosphates) and multiple element counts (#6). With raw isotopes,
   the observed M+2 bounds Cl, Br, S and Si, and candidates whose M+1 is
   more than 6 sd from the observed one are dropped (rule #3).
2. **Scores** (log-likelihoods, summed): mass error (Gaussian, sd 2 ppm);
   isotope ratios M+1..M+3 against the aggregated pattern with an
   intensity-dependent error model, missing isotopes treated as censored
   below the detection limit; isotope spacings against the mean m/z of each
   aggregated peak; MS2 (fragments explained by subformulas of the
   precursor ion, weighted by intensity and mass error, for the 300 best
   candidates by MS1); a linear formula prior.
3. **Isotope intensities** come from the raw centroids summed over the
   peak top (windows that hold every fine-structure peak of a nominal
   shift) or from the feature's 13C-spaced isotope chain.

Fitted quantities and where they come from:

- **Isotope bias:** Q Exactive HF centroids read M+1, M+2 and M+3 at 0.91,
  0.81 and 0.80 of theory (medians over the MTBLS733 standards in run SB1;
  flat over intensity). Likely causes: Orbitrap isotope-ratio
  underestimation, and weak fine-structure peaks (15N, 18O, 2H) missing
  from the instrument centroids. Cl/Br-rich M+2 reads about 0.9, and M+1
  spacings are about 0.8 ppm wider than the aggregated mean, as expected
  if 15N is lost. The default bias is 1.0 (`--iso-bias` sets it). The error
  model terms (relative sd 0.06 / 0.12 / 0.15, shot 1.2, additive 1.5,
  spacing 1.2 ppm plus an S/N term) come from the same SB1 residuals.
  Evaluation is on SA1, a different run.
- **Prior:** 22 weights (`PRIOR_WEIGHTS`) trained as a softmax ranker of
  2755 MassBank formulas against up to 300 other candidates within 5 ppm
  each. The training compounds are CC0 / CC BY records only, outside the
  MS2 test split, with every MTBLS733 standard formula removed. The
  strongest terms penalise Si, F, I, Br and P, and penalise RDBE/C and O/C
  far from typical values.
- **MS2 parameters:** a grid on a separate tuning split of 992 MassBank
  spectra was flat (68-71% top-1 for weights up to 1). Chosen: fragment sd
  6 ppm, noise 0.1, weight 0.5.

No code was ported. The rule tables come from Kind and Fiehn (2007). The
isotope convolution and decomposition are standard and written from their
descriptions. pyopenms is used only to produce test reference values; see
NOTICE.

## Speed

Candidate enumeration with the rules applied, single thread, random
neutral masses (`formula_bench timing`):

| elements | mass range (Da) | ppm | queries | candidates/query (mean) | time/query (us) |
|---|---|---|---|---|---|
| CHNOPS | 100-300 | 5 | 2000 | 1.0 | 49 |
| CHNOPS | 100-300 | 10 | 2000 | 2.0 | 17 |
| CHNOPS | 300-500 | 5 | 2000 | 19.2 | 91 |
| CHNOPS | 300-500 | 10 | 2000 | 38.4 | 105 |
| CHNOPS | 500-800 | 5 | 300 | 185.5 | 378 |
| CHNOPS | 500-800 | 10 | 300 | 370.9 | 450 |
| CHNOPS | 800-1200 | 5 | 300 | 882.4 | 1259 |
| CHNOPS | 800-1200 | 10 | 300 | 1764.0 | 1626 |
| CHNOPSFClBrISi | 100-300 | 5 | 2000 | 11.9 | 377 |
| CHNOPSFClBrISi | 100-300 | 10 | 2000 | 23.9 | 376 |
| CHNOPSFClBrISi | 300-500 | 5 | 2000 | 775.6 | 8168 |
| CHNOPSFClBrISi | 300-500 | 10 | 2000 | 1551.3 | 8577 |
| CHNOPSFClBrISi | 500-800 | 5 | 300 | 29476.1 | 119944 |
| CHNOPSFClBrISi | 500-800 | 10 | 300 | 58946.2 | 166529 |
| CHNOPSFClBrISi | 800-1200 | 5 | 300 | 618968.0 | 1609784 |

Below 1500 Da, C, H and O come from a precomputed table sorted by mass
(900k entries, 7 MB, built once): one binary search per combination of the
other elements. This was about 6x faster than solving C and H in nested
loops (CHNOPS 300-500 Da: 91 against 575 us). With all optional elements,
the number of candidates that pass the rules grows steeply with mass. Above
500 Da it is in the tens of thousands at 5 ppm, so per-feature time is
dominated by the candidates. The isotope-derived bounds and the M+1
pre-filter cut this by about an order of magnitude when raw isotopes are
available.

Whole run (`massmetab formulas`, MTBLS733 SA1, 39204 features, 40
threads, MS1 only):

| elements | annotation time | wall time with reading and feature finding | peak RSS |
|---|---|---|---|
| CHNOPS (default) | 1.4 s | 9.5 s | 0.7 GB |
| CHNOPSF12Cl6Br4I4Si2, `--iso-bias 0.91,0.81,0.80` | 350-450 s | 6-8 min | 3.9 GB |

So 1e4 features take about a second with CHNOPS. With all optional
elements, the time is spent on the high-mass features (m/z up to 1497
here), where up to hundreds of thousands of candidates pass the rules.

## Evaluation A: MTBLS733, MS1 only

Run SA1 (Q Exactive HF, positive). Features come from `find_features` with
`FeatureParams::new()` (39204 features). Each standard is matched to the
feature nearest in RT within 5 ppm and 15 s: 795 of 836 standards. Elements
are `ElementSet::all()` and the window is 5 ppm. The rank counted is that of
the true neutral formula among distinct candidate formulas over all adduct
hypotheses. "Not in list" means the true formula is not among the
candidates. With pipeline adducts these are mostly wrong adduct hypotheses:
449 matched features have an adduct from grouping, and for 383 of them it is
the true ion. The rest are the 5 ppm window on raw m/z, rules (2 standards
fail them), and the isotope pre-filters (5 standards). Cells are top-1 /
top-3 / top-10 %. "isotopes" means raw isotopes with spacings and the SB1
bias; "bias 1" uses the theoretical ratios.

#### raw m/z

| setting | <200 (n=29) | 200-300 (n=125) | 300-400 (n=285) | 400-500 (n=233) | >=500 (n=123) | all (n=795) | not in list |
|---|---|---|---|---|---|---|---|
| mass | 62.1 / 89.7 / 89.7 | 15.2 / 46.4 / 80.8 | 2.8 / 9.5 / 24.9 | 0.0 / 0.4 / 1.7 | 0.0 / 0.0 / 0.0 | 5.7 / 14.1 / 25.4 | 89 |
| mass + prior | 79.3 / 89.7 / 89.7 | 72.8 / 85.6 / 90.4 | 43.9 / 61.4 / 79.3 | 31.3 / 44.6 / 58.4 | 18.7 / 27.6 / 39.8 | 42.1 / 56.1 / 69.2 | 89 |
| mass + isotopes | 75.9 / 89.7 / 89.7 | 74.4 / 84.0 / 88.8 | 38.6 / 63.2 / 78.2 | 24.0 / 43.8 / 70.0 | 0.0 / 16.3 / 43.1 | 35.3 / 54.5 / 72.5 | 90 |
| mass + isotopes + prior | 86.2 / 89.7 / 89.7 | 80.0 / 88.8 / 90.4 | 63.2 / 75.8 / 84.2 | 57.9 / 72.1 / 88.4 | 35.8 / 53.7 / 72.4 | 60.9 / 73.8 / 84.8 | 90 |
| mass + isotopes (bias 1) | 72.4 / 86.2 / 86.2 | 65.6 / 82.4 / 86.4 | 20.0 / 38.6 / 68.4 | 6.4 / 18.0 / 40.8 | 5.7 / 15.4 / 31.7 | 22.9 / 37.6 / 58.1 | 90 |
| mass + isotopes (bias 1) + prior | 82.8 / 86.2 / 86.2 | 78.4 / 85.6 / 90.4 | 48.1 / 66.3 / 83.2 | 34.3 / 55.8 / 75.1 | 32.5 / 52.8 / 67.5 | 47.7 / 64.9 / 79.6 | 90 |
| mass + isotopes (feature heights) + prior | 82.8 / 86.2 / 89.7 | 68.8 / 80.8 / 87.2 | 43.2 / 55.8 / 64.6 | 32.6 / 40.8 / 54.9 | 14.6 / 26.8 / 48.8 | 41.1 / 51.9 / 63.8 | 89 |
| mass + prior + adduct group | 79.3 / 100.0 / 100.0 | 76.0 / 93.6 / 97.6 | 47.0 / 69.1 / 90.2 | 31.8 / 44.2 / 61.4 | 19.5 / 26.8 / 44.7 | 44.0 / 60.3 / 76.2 | 25 |
| mass + isotopes + prior, group readings, no partner term | 86.2 / 96.6 / 96.6 | 83.2 / 96.8 / 97.6 | 67.7 / 85.6 / 95.1 | 58.8 / 74.2 / 92.3 | 40.7 / 58.5 / 78.0 | 64.0 / 80.3 / 92.1 | 27 |
| mass + isotopes + prior + adduct group (default) | 86.2 / 96.6 / 96.6 | 83.2 / 96.8 / 97.6 | 68.1 / 86.0 / 94.7 | 59.2 / 76.0 / 91.8 | 39.8 / 61.0 / 78.9 | 64.2 / 81.3 / 91.9 | 27 |

#### m/z corrected by -1.7 ppm

| setting | <200 (n=29) | 200-300 (n=125) | 300-400 (n=285) | 400-500 (n=233) | >=500 (n=123) | all (n=795) | not in list |
|---|---|---|---|---|---|---|---|
| mass | 62.1 / 79.3 / 89.7 | 16.8 / 47.2 / 72.8 | 2.1 / 8.1 / 31.2 | 1.3 / 7.7 / 18.5 | 0.8 / 2.4 / 11.4 | 6.2 / 15.8 / 33.1 | 82 |
| mass + prior | 79.3 / 86.2 / 89.7 | 74.4 / 83.2 / 89.6 | 44.9 / 61.4 / 78.6 | 28.8 / 45.5 / 60.9 | 25.2 / 32.5 / 47.2 | 43.0 / 56.6 / 70.7 | 82 |
| mass + isotopes | 75.9 / 89.7 / 89.7 | 75.2 / 81.6 / 87.2 | 40.4 / 61.1 / 77.5 | 29.6 / 46.8 / 75.1 | 13.0 / 31.7 / 53.7 | 39.7 / 56.6 / 75.1 | 84 |
| mass + isotopes + prior | 86.2 / 89.7 / 89.7 | 77.6 / 84.8 / 88.8 | 57.5 / 77.9 / 83.9 | 54.9 / 73.0 / 88.8 | 43.1 / 58.5 / 78.9 | 58.7 / 75.0 / 85.5 | 84 |
| mass + isotopes (bias 1) | 72.4 / 86.2 / 86.2 | 64.0 / 80.8 / 85.6 | 24.2 / 41.8 / 68.8 | 9.9 / 20.6 / 42.5 | 13.8 / 23.6 / 42.3 | 26.4 / 40.5 / 60.3 | 86 |
| mass + isotopes (bias 1) + prior | 82.8 / 86.2 / 86.2 | 76.0 / 84.0 / 88.8 | 47.4 / 66.7 / 82.8 | 30.9 / 59.7 / 76.4 | 34.1 / 54.5 / 74.8 | 46.3 / 66.2 / 80.8 | 86 |
| mass + isotopes (feature heights) + prior | 82.8 / 86.2 / 89.7 | 71.2 / 80.0 / 86.4 | 39.6 / 54.7 / 64.9 | 30.5 / 42.5 / 57.1 | 24.4 / 33.3 / 55.3 | 41.1 / 53.0 / 65.4 | 82 |
| mass + prior + adduct group | 79.3 / 96.6 / 100.0 | 77.6 / 90.4 / 96.8 | 50.9 / 68.8 / 89.8 | 32.2 / 48.9 / 66.5 | 26.8 / 39.0 / 52.0 | 46.9 / 62.8 / 78.6 | 19 |
| mass + isotopes + prior, group readings, no partner term | 82.8 / 96.6 / 96.6 | 81.6 / 92.8 / 96.8 | 62.1 / 86.0 / 95.1 | 55.4 / 75.5 / 92.3 | 48.0 / 62.6 / 85.4 | 61.8 / 80.8 / 93.1 | 22 |
| mass + isotopes + prior + adduct group (default) | 86.2 / 96.6 / 96.6 | 80.8 / 92.8 / 96.8 | 62.5 / 86.7 / 95.1 | 57.1 / 76.8 / 92.3 | 49.6 / 67.5 / 87.8 | 62.6 / 82.1 / 93.5 | 22 |

#### True ion given (m/z corrected by -1.7 ppm)

| setting | <200 (n=29) | 200-300 (n=125) | 300-400 (n=285) | 400-500 (n=233) | >=500 (n=123) | all (n=795) | not in list |
|---|---|---|---|---|---|---|---|
| mass + isotopes + prior | 93.1 / 96.6 / 96.6 | 85.6 / 92.8 / 96.8 | 64.9 / 87.7 / 95.8 | 56.7 / 76.4 / 92.7 | 48.8 / 66.7 / 87.0 | 64.3 / 82.3 / 93.7 | 18 |



Reading:

- **Mass alone** ranks the true formula first for 6% of standards: with
  all optional elements there are a median of about 190 candidates within
  5 ppm. Correcting the +1.7 ppm offset changes little at 2 ppm sd.
- **Isotopes** (raw, with the bias) give 40% top-1 and 75% top-10 on their
  own; the theoretical ratios (bias 1) give 26% and 60%. The feature's own
  isotope chain is weaker than raw extraction: it misses 37Cl and 81Br,
  because the M+2 spacing of Cl and Br is not the 13C spacing.
- **Prior plus isotopes:** 59-61% top-1, 85% top-10, and 64% / 82% / 94%
  with the true ion given. The gain from the isotope score with the prior
  in place is about +16 points top-1 (43 to 59) and +15 points top-10.
- **Adduct group:** scoring every group reading recovers almost all of
  the loss from wrong adducts: 62.6% / 82.1% / 93.5% at -1.7 ppm against
  64.3% / 82.3% / 93.7% with the true ion given, and the true formula is
  missing from the candidates for 22 standards instead of 84. Nearly all
  of the gain is from the readings; the partner term adds about 1 point
  top-1 and top-3 (both at the default weight 1, noise 0.1).
- The -1.7 ppm correction helps above 500 Da (43% against 36% top-1), where
  more candidates crowd the window.

## Evaluation B: MassBank MS2 only

Curated MassBank (2026.11). Spectra are [M+H]+ / [M-H]- from QFT, ITFT and
QTOF instruments, with a formula without charge and a precursor within
10 ppm of it: 84781 spectra of 7176 compounds (first InChIKey block). One
random spectrum per compound. Compounds are shuffled with a fixed seed:
the first 1000 are the tuning split, the next 2000 the test split, and the
rest are available for the prior. 1987 test spectra are below 1000 Da
(1261 [M+H]+), and only those are scored, since enumeration over all
elements grows steeply above. Elements are `ElementSet::all()` and the
window is 5 ppm; there are no isotopes.

1497 of the 1987 test precursors lie within 0.5 ppm of the theoretical m/z:
library precursor values are mostly computed, so a mass score would act as
an oracle. The settings therefore use no mass score, or a simulated
precursor m/z (theoretical plus a Gaussian 2 ppm error, mass sd 2 ppm). "Not
in list": formulas beyond the element caps (perfluorinated compounds) and
the rules, plus library precursors more than 5 ppm off.

| setting | <200 (n=433) | 200-300 (n=570) | 300-400 (n=449) | 400-500 (n=221) | >=500 (n=314) | all (n=1987) | not in list |
|---|---|---|---|---|---|---|---|
| prior only (no mass score) | 88.2 / 94.0 / 95.2 | 74.4 / 87.7 / 95.6 | 58.1 / 71.9 / 88.9 | 43.0 / 55.7 / 67.4 | 20.7 / 34.1 / 46.8 | 61.8 / 73.5 / 83.1 | 84 |
| MS2 only (no mass score, no prior) | 82.7 / 92.6 / 94.9 | 43.9 / 63.0 / 84.6 | 18.7 / 27.6 / 50.6 | 12.2 / 17.6 / 28.1 | 2.5 / 4.8 / 13.7 | 36.6 / 47.2 / 61.7 | 84 |
| MS2 + prior (no mass score) | 89.8 / 94.5 / 95.2 | 83.0 / 92.6 / 97.5 | 67.0 / 80.0 / 92.4 | 50.2 / 60.6 / 71.5 | 22.6 / 36.3 / 47.1 | 67.7 / 77.7 / 85.0 | 84 |
| simulated 2 ppm: mass | 63.3 / 87.8 / 97.9 | 18.2 / 38.6 / 69.3 | 8.0 / 15.6 / 32.5 | 1.8 / 4.1 / 14.0 | 1.0 / 1.0 / 2.2 | 21.2 / 34.3 / 50.5 | 77 |
| simulated 2 ppm: mass + prior | 91.7 / 97.2 / 98.2 | 76.7 / 88.4 / 96.0 | 62.8 / 79.1 / 90.9 | 42.5 / 56.6 / 71.0 | 19.7 / 32.5 / 49.7 | 64.0 / 75.8 / 85.2 | 77 |
| simulated 2 ppm: mass + MS2 | 79.2 / 94.0 / 97.9 | 33.0 / 59.6 / 80.5 | 9.8 / 21.4 / 45.4 | 2.3 / 4.5 / 16.3 | 1.0 / 1.6 / 3.8 | 29.3 / 43.2 / 57.1 | 77 |
| simulated 2 ppm: mass + MS2 + prior | 93.1 / 97.7 / 98.2 | 83.5 / 93.2 / 97.7 | 67.9 / 84.6 / 94.4 | 45.7 / 59.7 / 75.6 | 21.7 / 34.1 / 45.2 | 68.1 / 79.2 / 86.3 | 77 |
| library m/z: mass + MS2 + prior | 90.5 / 94.7 / 95.2 | 86.3 / 94.4 / 97.7 | 71.7 / 86.2 / 94.9 | 56.6 / 66.1 / 79.2 | 32.5 / 42.4 / 51.0 | 72.1 / 81.2 / 87.1 | 84 |

Reading:

- **MS2 alone** (no prior, no mass score) works below 300 Da (83% / 44%
  top-1) and fails above 400 Da. Candidate formulas rich in N, O and S
  explain nearly every fragment by subformulas, so the explained fraction
  separates few candidates.
- **The prior does most of the work,** and MS2 adds about +4 to +6 points
  top-1 on top of it (64 to 68% with simulated 2 ppm errors), most at
  200-400 Da.
- **Above 500 Da** (a median of about 11000 candidates) top-1 is about
  20-30%.

## Comparison with published tools (in words)

Not run here; from the papers, from memory, and not checked against them.
SIRIUS (isotope pattern scoring, Boecker et al. 2009; fragmentation trees,
Duehrkop and Boecker 2015) and BUDDY (Xing et al., Nature Methods 2023,
bottom-up MS/MS interrogation with machine-learned ranking) report clearly
higher molecular-formula top-1 rates on reference MS/MS data than our
MS2-only numbers. For both, top-1 falls with mass, as here, and BUDDY
reports gains over SIRIUS. The numbers are not directly comparable:

- element sets differ (ours includes F, Cl, Br, I and Si on every query,
  which multiplies candidates);
- mass windows differ;
- the test sets and their overlap with training data differ;
- SIRIUS also uses MS1 isotope patterns where available.

Our MS1 result on MTBLS733 (isotopes plus prior, about 60% top-1 and 85%
top-10 over 795 drug-like standards with all optional elements) is in the
range one would expect from isotope-pattern-only ranking. The main gap to
these tools is in MS2 scoring: a tree-free explained-intensity score
separates candidates much less than fragmentation trees or learned
fragment-level features.

## Open problems

- **Isotope bias is instrument-specific.** It should be estimated per run,
  for example from features with confident library hits or from the
  recalibration step, or replaced by a resolution-aware model: fine
  structure from the formula, merged at the instrument's resolution and
  thresholded at the centroiding limit.
- **MS2:** use fragment-level plausibility (fragment RDBE, typical neutral
  losses, losses between fragments, consistency between fragments). This is
  where tree-based and learned methods gain. Scoring only the 300 best
  candidates by MS1 can drop the true formula when the prior misranks it.
- **Adducts:** solved for the common adduct list by scoring every group
  reading (above). Ions outside `adducts::common` (e.g. in-source
  fragments such as [M+H-H2O]+ as the only ion) are still missed. Members'
  isotope patterns and MS2 are not yet pooled over the group: only their
  m/z enters the partner term.
- **High masses** with all optional elements: enumeration above 800 Da
  runs to hundreds of thousands of candidates. Element detection from
  isotopes for F and I is impossible (monoisotopic), so the caps or
  MS2-driven element detection must limit them.
- **Pre-filters:** the M+1 pre-filter (6 sd) drops 5 true formulas on
  MTBLS733. Its width trades speed against recall.
- **Prior:** the prior is trained on MassBank compounds (drugs, natural
  products, environmental chemicals), so it is biased towards library-like
  chemistry. It is not an FDR, and the scores are not calibrated
  probabilities (ROADMAP B4).

## Reproducing

```
cargo run --release --example formula_bench -- timing
cargo run --release --example formula_bench -- mtbls733 raw/SB1.raw standards.tsv calib_SB1.tsv   # residuals for the bias
cargo run --release --example formula_bench -- mtbls733 raw/SA1.raw standards.tsv
cargo run --release --example formula_bench -- prior massbank-2026.11-curated.msp standards.tsv 2000 1000
cargo run --release --example formula_bench -- massbank massbank-2026.11-curated.msp 2000 1000
python tools/isotope_fixture.py > tests/data/isotope_fixture.txt   # pyopenms 3.6.0
```
