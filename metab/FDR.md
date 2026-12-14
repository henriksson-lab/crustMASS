# Annotation FDR: decoy spectra and q-values

ROADMAP B4. `massmetab search --decoys <method>` adds one decoy spectrum per
library spectrum and gives each hit a q-value (`q_value` column). This
file documents the methods and checks whether estimated q-values track the
true false discovery proportion (FDP).

## Methods (`src/decoy.rs`)

Decoys are made from the cleaned library spectra as they are indexed:
same precursor m/z, same peak count, and the target's intensities (so the
same spectral entropy and entropy weighting). Decoy peaks are at least
0.05 Da apart and below precursor - 1.6 Da, so cleaning leaves them
unchanged. Seeded splitmix64, one stream per spectrum: decoys do not depend
on thread count.

| `--decoys` | rule |
|---|---|
| `naive` | Scheubert et al. 2017: fragment m/z drawn from all library fragments (same polarity), intensities of the target shuffled |
| `spectrum` | Scheubert et al. 2017, spectrum-based: start at the precursor; for each new decoy peak, draw 5 fragments from library spectra containing its m/z (5 ppm, at least 0.001 Da) into a candidate set; draw the next decoy peak from the candidates. Spectra of the target's own compound (first InChIKey block, else name) are not used. Naive draw when the candidates run out |
| `mirror` | each fragment m becomes `precursor - m + proton` (negative mode: minus): neutral losses as fragment ions. Deterministic. A tree-free relative of the paper's re-rooted fragmentation trees |

The paper's best method, re-rooted fragmentation trees, needs SIRIUS-style
formula-annotated trees and is not implemented (see open problems).

| `--fdr` | estimate |
|---|---|
| `concatenated` (default) | target-decoy competition: each feature keeps its better hit (decoy wins ties); FDR(s) = (decoy winners + 1) / target winners at score >= s. Features whose decoy won get q = 1 |
| `separate` | Scheubert et al.: separate searches, FDR(s) = pi0 * D(s) / T(s); pi0 by Storey's method on decoy-based p-values (the paper fits an empirical Bayes mixture for pi0) |
| `separate-nopi0` | as `separate` with pi0 = 1 |

The q-value of a score is the smallest FDR of any threshold that accepts
it. `--max-q` drops hits above a q-value.

## Benchmark 1: MassBank against MassBank

`cargo run --release --example fdr_bench -- massbank-2026.11-curated.msp`
(6 s on 40 threads).

- Library: curated MassBank 2026.11 (`LIBRARIES.md`), 93,826 MS2 spectra
  with an InChIKey.
- Split by contributor (accession prefix; Eawag and RIKEN prefixes merged):
  two folds of 46,913 spectra, balanced greedily by size. Each fold's
  spectra are queries against the other fold (plus its decoys), and the
  results are pooled. Polarity matched.
- Identity search: precursor 10 ppm, fragments 0.02 Da, weighted entropy,
  no minimum similarity (every best hit counts), at least one matched peak.
- Truth: the best target hit is correct when its first InChIKey block (2D
  structure) equals the query's. "Formula" also counts a hit with the
  query's molecular formula as correct (an isomer).
- "all": every query. "present": queries whose structure is in the other
  fold's library with the same polarity; for those the q-values are
  estimated again on that subset alone.
- 93,826 queries, 44,096 present. 47,680 have a target hit; 23.2% of
  those are wrong (5.9% among present). Two decoy seeds differ by at most
  0.002 in FDP and 1% in accepted counts.

### The wrong hits are isomers

| best-hit score | wrong hits | same formula as the query | wrong, query present | same formula |
|---|---:|---:|---:|---:|
| 0.0-0.5 | 7336 | 72.2% | 898 | 71.6% |
| 0.5-0.7 | 1489 | 93.6% | 432 | 91.7% |
| 0.7-0.9 | 1496 | 91.1% | 619 | 86.9% |
| 0.9-1.0 | 738 | 91.3% | 362 | 87.8% |

Examples at score >= 0.9: L-valine / L-norvaline (1.000), L-norleucine /
L-isoleucine, testosterone / gestodene-like steroids, salicylic acid /
4-hydroxybenzoic acid, glucose 1-phosphate / glucose 6-phosphate,
4- / 5-methylbenzotriazole, TCPP isomers. MS2 alone cannot separate many of
these. Even among present queries, a similarity of 0.9 leaves 2.8% wrong
structures, so no score threshold reaches a 1% structure-level FDP:

| subset | threshold | accepted | correct | true FDP | FDP, formula |
|---|---:|---:|---:|---:|---:|
| all | 0.5 | 35466 | 31743 | 0.105 | 0.008 |
| all | 0.7 | 28425 | 26191 | 0.079 | 0.007 |
| all | 0.9 | 13315 | 12577 | 0.055 | 0.005 |
| present | 0.5 | 33156 | 31743 | 0.043 | 0.005 |
| present | 0.7 | 27172 | 26191 | 0.036 | 0.005 |
| present | 0.9 | 12939 | 12577 | 0.028 | 0.003 |

Oracle (truth known, best score threshold): at structure-level FDP <= 5%,
0 accepted on all queries; 34,540 correct among present queries (threshold
0.287).

### Estimated q-value against true FDP: concatenated competition

| decoys | subset | q <= | accepted | correct | true FDP (structure) | FDP (formula) | score threshold |
|---|---|---:|---:|---:|---:|---:|---:|
| naive | all | 0.01 | 37810 | 33253 | 0.121 | 0.010 | 0.398 |
| naive | all | 0.05 | 42667 | 35388 | 0.171 | 0.021 | 0.165 |
| naive | all | 0.10 | 44784 | 35893 | 0.199 | 0.033 | 0.023 |
| naive | all | 0.20 | 44864 | 35910 | 0.200 | 0.034 | 0.004 |
| naive | present | 0.01 | 36277 | 34496 | 0.049 | 0.006 | 0.284 |
| naive | present | 0.05 | 37998 | 35910 | 0.055 | 0.009 | 0.007 |
| naive | present | 0.10 | 37998 | 35910 | 0.055 | 0.009 | 0.007 |
| naive | present | 0.20 | 37998 | 35910 | 0.055 | 0.009 | 0.007 |
| spectrum | all | 0.01 | 29762 | 27299 | 0.083 | 0.007 | 0.666 |
| spectrum | all | 0.05 | 41584 | 34955 | 0.159 | 0.017 | 0.201 |
| spectrum | all | 0.10 | 43984 | 35704 | 0.188 | 0.030 | 0.054 |
| spectrum | all | 0.20 | 44432 | 35799 | 0.194 | 0.034 | 0.002 |
| spectrum | present | 0.01 | 33150 | 31774 | 0.042 | 0.005 | 0.488 |
| spectrum | present | 0.05 | 37838 | 35799 | 0.054 | 0.009 | 0.006 |
| spectrum | present | 0.10 | 37838 | 35799 | 0.054 | 0.009 | 0.006 |
| spectrum | present | 0.20 | 37838 | 35799 | 0.054 | 0.009 | 0.006 |
| mirror | all | 0.01 | 36162 | 32195 | 0.110 | 0.009 | 0.469 |
| mirror | all | 0.05 | 45877 | 36090 | 0.213 | 0.037 | 0.030 |
| mirror | all | 0.10 | 46197 | 36136 | 0.218 | 0.041 | 0.002 |
| mirror | all | 0.20 | 46197 | 36136 | 0.218 | 0.041 | 0.002 |
| mirror | present | 0.01 | 34816 | 33216 | 0.046 | 0.005 | 0.394 |
| mirror | present | 0.05 | 38339 | 36136 | 0.057 | 0.010 | 0.003 |
| mirror | present | 0.10 | 38339 | 36136 | 0.057 | 0.010 | 0.003 |
| mirror | present | 0.20 | 38339 | 36136 | 0.057 | 0.010 | 0.003 |

In the "present" rows q stops increasing because every hit is already
accepted: the total wrong share is 5.9% by structure and 1.1% by formula.

### Separate searches

With Storey pi0 (true pi0 among queries with a hit: 0.232 by structure,
0.049 by formula on all queries; 0.059 / 0.011 present):

| decoys | subset | pi0 estimate | q <= | accepted | correct | true FDP | FDP (formula) |
|---|---|---:|---:|---:|---:|---:|---:|
| naive | all | 0.103 | 0.01 | 40255 | 34456 | 0.144 | 0.014 |
| naive | all | 0.103 | 0.05 | 44846 | 36045 | 0.196 | 0.028 |
| spectrum | all | 0.124 | 0.01 | 37845 | 33251 | 0.121 | 0.010 |
| spectrum | all | 0.124 | 0.05 | 43313 | 35602 | 0.178 | 0.023 |
| mirror | all | 0.015 | 0.01 | 47680 | 36621 | 0.232 | 0.049 |
| naive | present | 0.031 | 0.01 | 37733 | 35674 | 0.055 | 0.008 |
| spectrum | present | 0.040 | 0.01 | 37037 | 35100 | 0.052 | 0.007 |
| mirror | present | 0.005 | 0.01 | 38932 | 36621 | 0.059 | 0.011 |

With pi0 = 1 (`separate-nopi0`):

| decoys | subset | q <= | accepted | correct | true FDP | FDP (formula) | score threshold |
|---|---|---:|---:|---:|---:|---:|---:|
| naive | all | 0.01 | 32436 | 29436 | 0.092 | 0.008 | 0.600 |
| naive | all | 0.05 | 38550 | 33631 | 0.128 | 0.011 | 0.372 |
| naive | all | 0.10 | 40329 | 34489 | 0.145 | 0.014 | 0.292 |
| naive | all | 0.20 | 41995 | 35135 | 0.163 | 0.018 | 0.220 |
| naive | present | 0.01 | 31428 | 30159 | 0.040 | 0.005 | 0.571 |
| naive | present | 0.05 | 35558 | 33849 | 0.048 | 0.006 | 0.352 |
| spectrum | all | 0.01 | 17044 | 16083 | 0.056 | 0.005 | 0.864 |
| spectrum | all | 0.05 | 36034 | 32121 | 0.109 | 0.009 | 0.478 |
| spectrum | all | 0.10 | 38660 | 33691 | 0.129 | 0.011 | 0.367 |
| spectrum | all | 0.20 | 40765 | 34691 | 0.149 | 0.015 | 0.273 |
| spectrum | present | 0.01 | 17925 | 17408 | 0.029 | 0.003 | 0.849 |
| spectrum | present | 0.05 | 33858 | 32370 | 0.044 | 0.005 | 0.462 |
| mirror | all | 0.01 | 25892 | 24047 | 0.071 | 0.007 | 0.748 |
| mirror | all | 0.05 | 36449 | 32392 | 0.111 | 0.009 | 0.460 |
| mirror | all | 0.10 | 39435 | 34077 | 0.136 | 0.012 | 0.333 |
| mirror | all | 0.20 | 42686 | 35379 | 0.171 | 0.020 | 0.192 |

### Findings

1. **Decoy q-values estimate the formula-level FDR, not the structure-level
   FDR.** With competition, q <= 1% gives a 0.7-1.0% formula-level FDP for
   all three decoy methods on all queries. q <= 5% gives 1.7-3.7%. The
   structure-level FDP at q <= 1% is 8-12% on all queries and 4-5% on
   present ones. Decoys model chance matches. They cannot model isomers
   whose spectra are as similar as replicates, and those are 90% of the
   wrong hits above 0.5. This is the failure Scheubert et al. report:
   estimates near 0 where the true q is below about 0.05, caused by
   isomers.
2. **Correct annotations at 1% estimated FDR** (competition, all queries):
   33,253 (naive), 27,299 (spectrum-based), 32,195 (mirror), out of 36,621
   correct best hits. The spectrum-based decoys are the strongest
   (threshold 0.67 against 0.40) and the most conservative at 1%. At 5% the
   three methods are close.
3. **Absent compounds**: queries whose structure is not in the library give
   only wrong hits. 8,748 of the 49,730 absent queries get a target hit,
   about 78% of them an isomer (same formula). The structure-level FDP on
   all queries is two to three times that on present queries at every q.
4. **Separate search with Storey pi0 is not reliable here.** Decoy best
   scores are lower than the scores of wrong target hits. The decoy-based
   p-values of wrong hits are therefore too small, and pi0 is
   underestimated: 0.10-0.12 against a true 0.23 for naive and
   spectrum-based, and 0.015 for mirror, which then accepts everything.
   With pi0 = 1, separate search is conservative at the formula level
   (0.5-0.8% at 1%) but accepts fewer hits than competition. The default
   is therefore competition with `naive` or `spectrum` decoys.
5. The mirror decoys estimate well at 1% but are too weak at 5% and above
   (formula-level 3.7% at q 5%, structure-level 21% at q 5%).

## Benchmark 2: LC-MS/MS runs of standard mixtures

Data: EPA ENTACT synthetic mixtures, MassIVE MSV000091754 (Talavera Andujar
et al. 2023): Q Exactive HF, reverse phase, DDA with an inclusion list of
the mix masses, one collision energy per run, centroided mzML. Each mix
has about 95-365 named substances (`other/Unblinded_files/MixNNN_CmpdList.csv`,
with InChIKey and formula). Files are under
`/husky/temp/metab/bench/MSV000091754/` and come from
`https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile?forceDownload=true&file=f.MSV000091754/peak/20200303_ENTACT_RP_mzML/mixNNN/20200303_ENTACT_RP_mixNNN_{pos,neg}_CE30.mzML`.
MassIVE returned HTTP 429 after the first few requests (about one file per
30 minutes after that), so only three CE30 runs are evaluated so far:
mix499 pos and neg, and mix501 pos (2,502 features with MS2).

The MassBank `MSBNK-LCSB-` records (5,582 spectra) were made from these
runs and are removed from the library. The run is processed as in
`massmetab search`: `LcmsRun::open`, `find_features` with defaults,
identity search with weighted entropy, 10 ppm, 0.02 Da, top 1, no minimum
similarity, decoys as in benchmark 1.

```sh
cargo run --release --example fdr_lcms -- massbank-2026.11-curated.msp \
  /husky/temp/metab/bench/MSV000091754/lists MSBNK-LCSB- 0 \
  /husky/temp/metab/bench/MSV000091754/mzml/*.mzML
```

Truth: a rank-1 hit is correct when its first InChIKey block is in the
run's mix. "mix mass": features whose m/z is the [M+H]+ / [M-H]- of a mix
compound (5 ppm), so that the true compound is known up to isomers. On
all features the hits outside the mix list are mostly real chemicals:
solvent and plastic background, e.g. caprolactam, N-methylpyrrolidone,
amine-oxide and quaternary-ammonium surfactants, acetyl tributyl citrate,
MEHP and dicyclohexylurea, often at many retention times. Counted as false,
they give an upper bound on the FDP. (`fdr_lcms` also gives a lower bound
that excludes compounds recurring outside their mix in 3 or more runs; with
3 runs this excludes nothing yet.)

Of the 285 mix compounds over the three runs, 171 are in the library at the
run's polarity.

Concatenated competition, q-values per run (as `massmetab search`):

| decoys | features | q <= | accepted | correct | FDP (structure) | FDP (formula) | mix compounds found |
|---|---|---:|---:|---:|---:|---:|---:|
| naive | mix mass | 0.01 | 0 | 0 | - | - | 0 |
| naive | mix mass | 0.05 | 106 | 96 | 0.094 | 0.000 | 81 |
| spectrum | mix mass | 0.05 | 112 | 99 | 0.116 | 0.000 | 82 |
| mirror | mix mass | 0.05 | 113 | 97 | 0.142 | 0.000 | 81 |
| naive | all | 0.05 | 212 | 104 | 0.509 (upper) | 0.462 (upper) | 83 |
| spectrum | all | 0.05 | 243 | 107 | 0.560 (upper) | 0.506 (upper) | 84 |

A run has about 100 annotated features. With the +1 correction the lowest
reachable q is then about 1/100, so q <= 0.01 accepts nothing per run.
Pooling the three runs' features (`search_features` + `assign_q_values`
over all of them) makes 1% reachable:

| decoys | features | q <= | accepted | correct | FDP (structure) | FDP (formula) | mix compounds found |
|---|---|---:|---:|---:|---:|---:|---:|
| naive | mix mass | 0.01 | 78 | 72 | 0.077 | 0.000 | 61 |
| naive | mix mass | 0.05 | 109 | 96 | 0.119 | 0.000 | 80 |
| spectrum | mix mass | 0.01 | 78 | 72 | 0.077 | 0.000 | 61 |
| spectrum | mix mass | 0.05 | 113 | 100 | 0.115 | 0.000 | 83 |
| mirror | mix mass | 0.01 | 0 | 0 | - | - | 0 |
| mirror | mix mass | 0.05 | 115 | 98 | 0.148 | 0.000 | 81 |
| naive | all | 0.01 | 122 | 73 | 0.402 (upper) | 0.352 (upper) | 62 |

Separate search, pi0 = 1, per run: q <= 0.01 gives 87 accepted at mix
masses (naive; 81 correct, FDP 0.069, formula 0.000) and 80 (spectrum;
FDP 0.075). Fixed thresholds without decoys, mix masses: similarity 0.5
gives 101 accepted, FDP 0.109; 0.7 gives 81, FDP 0.074; 0.9 gives 50, FDP
0.040.

At mix masses, every wrong hit has the mix compound's formula: an isomer
in the library, mostly where the mix compound itself is not in the library.
So the real-data result matches benchmark 1. The q-values are right for
chance matches (formula-level FDP 0 against an estimated 1-5%:
conservative on these clean standards). Isomer confusion of 7-12% comes on
top and no decoy method sees it. Full output: `fdr_lcms` (tables also for
q <= 0.1 and 0.2).

## Open problems

- Structure-level FDR. Decoys do not model isomer confusion. Options:
  - report q-values with an explicit formula-level meaning;
  - flag hits where a different structure with the same formula scores
    within some margin of the best hit (isomer-ambiguous);
  - model isomer hits from the library itself, using the best hit of
    another structure with the query's formula as the null, similar to the
    "second-rank" decoy reported for CSI:FingerID.
- Re-rooted fragmentation-tree decoys (the paper's best method) need
  formula-annotated fragmentation trees (ROADMAP B2).
- The empirical Bayes mixture of Scheubert et al. (Gamma for false hits,
  mirrored Gamma/Gumbel/Weibull for true hits, fitted by EM) for pi0 and
  posterior error probabilities is not implemented. Storey pi0 from decoys
  underestimates pi0.
- Library redundancy: many library spectra per compound (collision
  energies, labs) and one decoy per spectrum. Competition is per query, so
  this is balanced, but compound-level FDR (several features, one
  compound) is not estimated.
- With about 100 annotated features per run, the +1 correction makes
  q <= 0.01 unreachable for a single run (ENTACT, MTBLS66 004).
  `massmetab search` therefore takes several runs and pools their
  features for q-values (both polarities together; `--per-run` for the
  old behaviour). Pooling is over features, so one compound seen in many
  runs counts many times; q-values per consensus feature after alignment
  are still to do.
- The ENTACT benchmark covers only 3 of 20 CE30 runs (MassIVE rate limits);
  rerun `fdr_lcms` when the rest are downloaded. The recurring-background
  lower bound needs more runs.
