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
the mix masses, one collision energy per run, centroided mzML. There are
ten mixes (499-508), with 94-365 named substances each
(`other/Unblinded_files/MixNNN_CmpdList.csv`, with InChIKey and formula).
All 20 CE30 runs (10 mixes, positive and negative) are evaluated, under
`/husky/temp/metab/bench/MSV000091754/`. The HTTPS download endpoint
rate-limits (HTTP 429), so they were fetched over FTPS:
`curl --ssl-reqd ftp://massive-ftp.ucsd.edu/v05/MSV000091754/peak/20200303_ENTACT_RP_mzML/mixNNN/`
(mix500's files are named `20200303_ENTACT_mix500_*`, without `RP_`). The
compound lists are under `.../v05/MSV000091754/other/Unblinded_files/`.

The MassBank `MSBNK-LCSB-` records (5,582 spectra) were made from these
runs and are removed from the library (89,192 spectra remain). Each run is
processed as in `massmetab search`: `LcmsRun::open`, `find_features` with
defaults, identity search with weighted entropy, 10 ppm, 0.02 Da, top 1,
no minimum similarity, and decoys as in benchmark 1.

```sh
cargo run --release --example fdr_lcms -- massbank-2026.11-curated.msp \
  /husky/temp/metab/bench/MSV000091754/lists MSBNK-LCSB- 0 \
  /husky/temp/metab/bench/MSV000091754/mzml/*.mzML
```

The 20 runs take 41 s and give 19,338 features with MS2. Mix compounds
summed over the runs number 3,868; 2,024 of them are in the library at the
run's polarity.

Truth: a rank-1 hit is correct when its first InChIKey block is in the
run's mix. "mix mass" restricts to features whose m/z is the
[M+H]+ / [M-H]- of a mix compound (5 ppm), where the true compound is known
up to isomers.

On all features, the hits outside the mix list are mostly real chemicals:
solvent and plastic background, surfactants, plasticisers. Counting them
as false gives the "upper" FDP. 65 compounds are the rank-1 hit
(similarity >= 0.5) outside their mix in 3 or more runs of one polarity.
Examples:
- caprolactam, N-methylpyrrolidone, dicyclohexylurea;
- amine oxides and quaternary ammonium surfactants, lauryl and tetradecyl
  sulfate;
- tributyl acetylcitrate, DEHP, mono(2-ethylhexyl) adipate;
- dicarboxylic acids, TFA.

The "lower" FDP leaves those recurring compounds out. Some are also
ENTACT compounds carried over between injections.

### q-values per run against pooled over the 20 runs

Concatenated competition (the default). Rank-1 hits; "found" counts
distinct mix compounds over runs.

| decoys | q-values | features | q <= | accepted | correct | FDP upper | FDP lower | FDP formula | found |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| naive | per run | mix mass | 0.01 | 647 | 599 | 0.074 | 0.048 | 0.000 | 517 |
| naive | per run | mix mass | 0.05 | 1364 | 1200 | 0.120 | 0.068 | 0.004 | 958 |
| naive | pooled | mix mass | 0.01 | 1160 | 1057 | 0.089 | 0.048 | 0.000 | 867 |
| naive | pooled | mix mass | 0.05 | 1401 | 1233 | 0.120 | 0.067 | 0.004 | 977 |
| spectrum | pooled | mix mass | 0.01 | 0 | 0 | - | - | - | 0 |
| spectrum | pooled | mix mass | 0.05 | 1375 | 1217 | 0.115 | 0.060 | 0.003 | 966 |
| mirror | pooled | mix mass | 0.01 | 1130 | 1034 | 0.085 | 0.047 | 0.000 | 850 |
| mirror | pooled | mix mass | 0.05 | 1494 | 1268 | 0.151 | 0.101 | 0.005 | 991 |
| naive | pooled | all | 0.01 | 1675 | 1091 | 0.349 | 0.122 | 0.286 (upper) | 882 |
| naive | pooled | all | 0.05 | 2413 | 1293 | 0.464 | 0.233 | 0.395 (upper) | 997 |

Separate searches with pi0 = 1, naive decoys, pooled, at mix masses:
- q <= 0.01: 1025 accepted, FDP 0.085 upper / 0.045 lower, formula 0.000;
- q <= 0.05: 1306 accepted, FDP 0.110 / 0.056.

Fixed similarity thresholds without decoys, at mix masses:

| similarity >= | accepted | FDP upper | FDP lower | found |
|---:|---:|---:|---:|---:|
| 0.5 | 1281 | 0.105 | 0.052 | 932 |
| 0.7 | 1058 | 0.086 | 0.047 | 802 |
| 0.9 | 563 | 0.052 | 0.027 | 470 |

Full output, including q <= 0.1 and 0.2: `fdr_lcms`.

Reading:

- **Pooling.** A run has 50-150 annotated features, so per run the +1
  correction keeps q above 0.01 in many runs. Pooling the 20 runs accepts
  1,160 hits at q <= 0.01 instead of 647, and finds 867 mix compounds
  instead of 517, with the same formula-level FDP (0). `massmetab search`
  with several inputs pools by default. `massmetab search mzml/*.mzML`
  over the 20 runs takes 29 s and peaks at 0.6 GB.
- **Calibration.** At the formula level the estimate holds or is
  conservative: formula FDP 0.000 at q <= 0.01 and 0.004 at q <= 0.05.
  Among mix masses, the wrong structures all have a mix compound's formula,
  so they are isomers in the library. Mostly they occur where the mix
  compound itself is not in the library. Structure-level FDP is 5-9% at
  q <= 0.01 and 7-12% at q <= 0.05, between the lower and upper bounds.
  As in benchmark 1, no decoy method sees isomer confusion.
- **Spectrum-based decoys** reach high similarities for a few queries.
  Pooled, their decoy share above every threshold stays over 1%, so
  q <= 0.01 accepts nothing (per run, some runs still reach it: 155
  accepted). Naive decoys remain the default.
- **Recall.** 867 of the 2,024 library-covered mix compounds (43%) are
  found at q <= 0.01, and 977 (48%) at q <= 0.05. With no threshold at
  all, at most 1,033 (51%) have a correct rank-1 hit. The rest are lost
  before scoring: no feature with MS2 at that polarity, a weak or chimeric
  spectrum, or a library spectrum at a different collision energy or on a
  different instrument. Of all 3,868 mix compounds, 22% are found at
  q <= 0.01. The library's coverage of the mixes (52%) limits recall as
  much as the search does.

### Structural ambiguity

Each hit carries `next_structure_similarity` (the best similarity, for the
same feature, of a library entry of another structure) and `n_structures`
(distinct structures among the feature's hits above the threshold). The
margin `similarity - next_structure_similarity` measures whether the
spectrum tells the structures apart.

Naive decoys, concatenated, pooled, MassBank library, rank-1 hits at
mix-compound masses:

| q <= | stratum | accepted | correct | FDP upper | FDP lower | FDP formula |
|---:|---|---:|---:|---:|---:|---:|
| 0.01 | one structure hits | 663 | 644 | 0.029 | 0.023 | 0.000 |
| 0.01 | margin >= 0.2 | 289 | 272 | 0.059 | 0.032 | 0.000 |
| 0.01 | margin 0.05-0.2 | 135 | 100 | 0.259 | 0.153 | 0.000 |
| 0.01 | margin < 0.05 | 73 | 41 | 0.438 | 0.212 | 0.000 |
| 0.05 | one structure hits | 777 | 748 | 0.037 | 0.027 | 0.001 |
| 0.05 | margin >= 0.2 | 334 | 301 | 0.099 | 0.056 | 0.006 |
| 0.05 | margin 0.05-0.2 | 181 | 125 | 0.309 | 0.183 | 0.000 |
| 0.05 | margin < 0.05 | 109 | 59 | 0.459 | 0.263 | 0.018 |

The decoy q-value controls chance matches; the margin flags isomer
confusion, which decoys cannot see. At q <= 0.01, keeping hits with one
structure or a margin of at least 0.2 accepts 952 hits at about 4%
structure-level FDP (upper bound), instead of 1,160 at 9%. It keeps 916 of
the 1,057 correct hits. Below a margin of 0.05 the structure is close to a
coin toss, while the formula stays right. A wrong hit with one structure
remains possible when the true compound is not in the library and a single
isomer is: about 3% here. Full tables, also over all features: `fdr_lcms`.

### Combined open library

The same benchmark against the combined MassBank + GNPS + MoNA library
(`LIBRARIES.md`; 1,899,808 spectra after dropping `MSBNK-LCSB-`; no GNPS
or MoNA record matches the ENTACT predicate). It takes 5 min 45 s with
three decoy methods and peaks at 28 GB. Library coverage of the mix
compounds rises from 2,024 to 2,290 (of 3,868). Naive decoys,
concatenated, pooled, at mix masses:

| library | q <= | accepted | correct | FDP upper | FDP lower | FDP formula | found |
|---|---:|---:|---:|---:|---:|---:|---:|
| MassBank | 0.01 | 1160 | 1057 | 0.089 | 0.048 | 0.000 | 867 |
| combined | 0.01 | 1350 | 1215 | 0.100 | 0.060 | 0.006 | 981 |
| MassBank | 0.05 | 1401 | 1233 | 0.120 | 0.067 | 0.004 | 977 |
| combined | 0.05 | 1545 | 1340 | 0.133 | 0.088 | 0.016 | 1054 |

The larger library finds 13% more mix compounds at q <= 0.01. Formula-level
FDP stays within the estimate (0.6% at q <= 0.01, 1.6% at q <= 0.05).
Structure-level FDP rises by about one point, because more isomers are
available to match.

## Open problems

- Structure-level FDR. Decoys do not model isomer confusion. The margin
  to the next structure (above) separates confident from ambiguous
  structures, but is not yet turned into a calibrated structure-level
  q-value. Options:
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
