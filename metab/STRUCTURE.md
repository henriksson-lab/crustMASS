# Structure candidates from MS2 (ROADMAP B5)

`massmetab structures` ranks candidate structures for every feature with
MS2. The candidates are not limited to the library: they come from a
database of structures. A small network predicts a molecular fingerprint
from the spectrum, and each candidate within the mass window gets the
log-likelihood of its fingerprint under the prediction. This is the
open-data and open-code version of the CSI:FingerID idea (Dührkop et al.
2015). It has no fragmentation trees and no kernels, and no code was taken
from SIRIUS, MIST, MassFormer or other tools.

```sh
massmetab structures runs/*.mzML --model model.bin --candidates open.mscand -o structures.tsv [--ppm 5] [--top 5] [--instrument orbitrap]
```

The output has one row per feature and candidate (the `--top` best):
- **Feature columns:** run, feature, polarity, m/z, RT, number of MS2
  scans, ion type, neutral mass, number of candidates.
- **The feature's confidence:** the probability that its top candidate is
  right, and the estimated FDR at that confidence.
- **Candidate columns:** rank, probability, total score, its parts
  (fingerprint log-likelihood, explained share, prior), InChIKey, name,
  formula, mass error (ppm), SMILES and source databases.

The ion type comes from the feature's adduct group if it has one, and is
[M+H]+ / [M-H]- otherwise. `--no-prior` ranks without the prior.
`--present-probability` scales the probabilities by the chance that the
compound is among the candidates at all (see "When the answer is not a
candidate" below).

## Ranking, probability and FDR

Candidates within the mass window are grouped by formula
(`structure::rank_query`; the CLI, the benchmark and the ranker fit all use
it). For each formula:
- **Fragment annotation:** the fragments of each MS2 scan are annotated
  with subformulas of that formula's precursor ion. Tolerance is 15 ppm,
  at least 3 mDa; radical and even-electron ions are both allowed.
- **Explained share:** the intensity-weighted share of the peaks
  annotated, with weights the square root of intensity over the 64 most
  intense peaks. It is averaged over the scans.
- **Fingerprint score:** each candidate gets its log-likelihood
  `b . z - sum softplus(z)`, with the logits averaged over the scans.

The ranking:
- **Total score:** `a * fingerprint + e * explained + prior . w`. `a`, `e`
  and `w` are fitted on validation spectra and stored in the model file
  (`structure_model.py fit`).
- **The fit:** a conditional logit, the softmax over each query's
  candidates. It maximises the probability of the true structure, so the
  softmax of the totals is the probability that a candidate is right,
  given that the right structure is among the candidates.
  - The fit uses only candidates that are in at least one database.
    Otherwise "only in the spectral library" would give the answer away:
    every validation query is a library structure.
  - The components come from the Rust code (`examples/structure_eval.rs`),
    so the fitted weights apply to exactly what the CLI computes.
- **Prior features:** from PubChemLite, `log1p` of the PubMed and patent
  counts and the number of annotation types; and whether the structure is
  in PubChemLite, ChEBI or COCONUT (`tools/candidate_sources.py`). They
  are stored per structure in the candidate file.
- **Fitted weights** (model run 3):
  - `a` = 0.027.
  - Explained share: `e` = 2.65.
  - PubMed +0.14 and patents +0.19 per log unit; annotation types -0.02.
  - In PubChemLite +0.27, in ChEBI +1.09, in COCONUT +0.55.
- **Estimated FDR:** features are sorted by the probability of their top
  candidate. A feature's estimated FDR is the mean of (1 - p) over the
  features at least as confident, made monotone.

**What the prior does.** It prefers well-studied compounds. That suits
environmental and metabolomics samples, and the library-based fit captures
it: compounds in spectral libraries are well studied. But it ranks a novel
or rarely reported compound lower than its spectrum alone would.

## Model

- **Targets:** RDKit Morgan fingerprint (radius 2, 2048 bits) plus the 167
  MACCS keys, 2215 bits.
- **Input:** the spectrum cleaned as for library search
  (`AnnotateParams::clean`), up to its 64 most intense peaks, intensities
  summing to 1.
  - Fragments are binned at 0.05 Da up to 1500.
  - Neutral losses (precursor minus fragment) are binned at 0.05 Da up to
    500.
  - Both are summed in an embedding bag (512 dimensions), each weighted by
    the square root of its intensity.
  - Embeddings for the adduct (20 common types plus "other"), the
    instrument class (Orbitrap/FT, TOF, ion trap, other), the polarity and
    the precursor m/z (10 Da bins up to 2000) are added to the input.
- **Network:** LayerNorm, two GELU layers of 1024, dropout 0.2, and a
  linear output of 2215 logits. 24 M parameters, 97 MB as f32.
- **Training:** binary cross-entropy, AdamW, a one-cycle learning rate
  (peak 2e-3), batch 1024, 8 epochs, about 60 s per epoch on a Quadro RTX
  5000 (shared).
- **Ablations, the same 8 to 12 epochs:**
  - The precursor-mass embedding (run 3 against run 1) changes little:
    test top-1 against library candidates is 40.6% for both. Against
    database candidates it is 32.1% against 30.9%.
  - Capping at 8 spectra per structure and epoch (run 2,
    `--per-structure 8`) raises top-1 on all test structures from 40.6% to
    43.4%. But it lowers it for structures in the databases (29.6%) and on
    held-out ENTACT library spectra (62.3% against 64.4%).
  - **Formula-conditioned model** (run 4, `--formula`): adds fragment
    subformulas and the precursor ion formula as input. A small network
    per peak sees fragment counts, loss counts, each element's share and
    RDBE; its outputs are summed with intensity weights. During training
    it gets the true formula, 10% of spectra without one.
    - 96.6% of the training spectra have a precursor ion formula
      consistent with their precursor m/z. With it, 83% of peaks (94% of
      intensity) get a subformula.
    - Within one formula it is a little better: test top-1 41.8% against
      40.6%, and at ≥ 10 candidates 28.5% / 72.0% top-1 / top-10 against
      26.5% / 68.9%. On held-out ENTACT library spectra it is level.
    - **Across formulas it is worse:** 40.1% against 42.3% top-1 with all
      terms. Told a wrong formula, the model predicts a fingerprint
      consistent with that formula, so its likelihood cannot tell formulas
      apart.
    - A hybrid did not help either (42.4%): run 3 across formulas plus
      run 4's log-softmax within each formula.
    - The option and its Rust inference are kept for later experiments
      (`Model::logits_with`).
  - Run 3 is the model in use.
- **Score:** `b . z` for candidate fingerprint `b` and logits `z`. This is
  the Bernoulli log-likelihood without the softplus term, which is the
  same for every candidate. With several MS2 scans per feature, the logits
  are averaged.
- **Rust inference:** `structure.rs` runs the forward pass itself, so no
  ML runtime is needed. It agrees with PyTorch to 7e-4 in the logits. The
  only exception is a peak lying exactly on a bin edge, where the f32 m/z
  may fall into the next bin; `examples/structure_check.rs` reports this.

## Data and licences

- **Training spectra:** the curated open library (`LIBRARIES.md`:
  MassBank, GNPS and MoNA subsets; CC0, CC BY and CC BY-SA only).
  1,840,350 spectra of 247,578 structures (first InChIKey block) have a
  SMILES and peaks left after cleaning
  (`examples/export_training.rs`).
- **Splits:**
  - Spectra are split by structure, by hash of the first InChIKey block:
    5% test, 5% validation, 90% training.
  - Every spectrum of an ENTACT mixture compound (1,235 structures, in all
    the lists in `MSV000091754/lists`) is held out from training,
    validation and test.
  - That leaves 1,618,911 spectra for training.
- **Candidate databases:** all of them allow commercial use and
  redistribution. Downloaded 2026-12-15, kept outside the repository.

  | source | version | licence | structures |
  |---|---|---|---:|
  | library structures | the curated open library | as the records | 247,568 |
  | PubChemLite for Exposomics | 20261127 (Zenodo 10.5281/zenodo.24777699) | CC BY 4.0 | 470,275 |
  | ChEBI | release 258 | CC BY 4.0 | 141,293 |
  | COCONUT | 2026-12 | CC0 | 479,689 |
  | merged with the library structures (first InChIKey block) | | | 1,134,963 |

  - Redistributing a candidate file built from PubChemLite or ChEBI
    requires attribution:
    - PubChemLite: Schymanski et al., J Cheminform 13:19 (2021), plus the
      Zenodo DOI.
    - ChEBI: "ChEBI data is from http://www.ebi.ac.uk/chebi, release 258".
  - ChEBI SUBMITTED (uncurated) entries are included. ChEBI entries without
    an InChIKey (mostly generic R-group structures) are left out.
  - LOTUS: Wikidata is CC0, but the Zenodo dumps are CC BY. EPA DSSTox has
    no simple bulk file. Neither is included yet.

## Recipe

All scratch files are under `/husky/temp/metab/structure/`, and candidate
downloads are under `/husky/temp/metab/candidates/`.

```sh
cargo run --release --example export_training -- open-2026.12-curated.msp data   # 30 s, with fragment subformulas
python3 -I metab/tools/structure_model.py fingerprints data          # 1 min, 24 processes
python3 -I metab/tools/structure_model.py featurize data             # 1 min
python3 -I metab/tools/structure_model.py train data run3 --holdout MSV000091754/lists --epochs 8 --mass   # 10 min
python3 -I metab/tools/candidate_sources.py candidates pubchemlite chebi coconut
python3 -I metab/tools/structure_model.py candidates open.mscand library=data/structures.tsv \
    candidates/pubchemlite.tsv candidates/chebi.tsv candidates/coconut.tsv                                # 14 min
python3 -I metab/tools/structure_model.py export run3 --data data   # model.bin, check.tsv
cargo build --release --example structure_eval
python3 -I metab/tools/structure_model.py fit data run3 open.mscand --bin target/release/examples/structure_eval \
    --holdout MSV000091754/lists                                    # ranker.json, from the Rust ranking code
python3 -I metab/tools/structure_model.py export run3 --data data   # again: model.bin with the ranker
cargo run --release --example structure_check -- run3/model.bin run3/check.tsv
```

- **Candidate TSVs:** tab-separated with a header containing at least
  `smiles`, and optionally `id`, `name`, `inchikey`, `source`/`sources`
  and the PubChemLite counts.
  - RDKit recomputes the InChIKey and formula.
  - Structures are deduplicated by the first InChIKey block, keeping the
    first file's entry. Sources are merged, a missing name is filled in,
    and counts take the maximum.
- **The `.mscand` file:** magic `MSCAND01`, a text header, then 64-byte
  aligned sections: `mass` (f64, ascending), packed fingerprints (277 bytes
  per structure), string offsets, strings, and `prior` (6 f32 per
  structure). It is memory-mapped; 1.13 M structures take 600 MB.

## Evaluation

All numbers are for model run 3.

**Library spectra against library structures.** One spectrum per test
structure (a structure-disjoint fold, 12,135 structures). Candidates are
the library's structures with the same formula; no prior.

| subset | n | top-1 | top-5 | top-10 | median rank / candidates | random top-1 |
|---|---:|---:|---:|---:|---:|---:|
| all | 12,135 | 40.6% | 70.3% | 80.0% | 2 / 21 | 18.8% |
| ≥ 2 candidates | 10,951 | 34.1% | 67.0% | 77.8% | 3 / 26 | 10.0% |
| ≥ 10 candidates | 7,821 | 26.5% | 55.4% | 68.9% | 4 / 48 | 3.0% |

**Library spectra against the databases.**
- **Queries:** test structures that are in PubChemLite, ChEBI or COCONUT
  and have a precursor ion formula, one spectrum each (1,492).
- **Candidates:** the database structures within 5 ppm of the true mass.
- **Fit:** the ranker was fitted on 1,501 validation structures.

| ranking | top-1 | top-5 | top-10 | median rank / candidates |
|---|---:|---:|---:|---:|
| fingerprint only | 31.0% | 60.3% | 74.7% | 3 / 38 |
| fingerprint and explained share | 31.8% | 61.0% | 75.3% | 3 / 38 |
| explained share and prior | 32.4% | 64.2% | 76.0% | 3 / 38 |
| all three | 42.3% | 72.9% | 82.1% | 2 / 38 |

- Random top-1 is 7.2%.
- **Calibration** (all three): the mean predicted probability of the top
  candidate against the observed rate, by bin:

  | P(top-1) | 0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-0.95 | 0.95-1 |
  |---|---:|---:|---:|---:|---:|---:|
  | predicted | 0.12 | 0.29 | 0.49 | 0.70 | 0.88 | 0.99 |
  | observed | 0.16 | 0.34 | 0.47 | 0.64 | 0.88 | 0.96 |

- At an estimated FDR of 0.05, 192 of the 1,492 (13%) are accepted, with
  an observed FDR of 0.062.

**ENTACT LC-MS (MSV000091754, 20 runs, Orbitrap, CE 30).**
- **Query set:** features with MS2 whose m/z is the [M+H]+ / [M-H]- of a
  compound in that run's mixture (5 ppm).
- **Candidates:** the merged databases plus the library structures
  (1,134,963), within 5 ppm of the neutral mass.
- **Reported:** the rank of the best-ranked mixture compound of that mass.
  None of these compounds' spectra were used in training or in fitting
  the ranker.
- **Why it is a lower bound:** some of these features are background, or
  isomers of other compounds, at the same mass
  (`examples/structure_bench.rs`).

| ranking | n | top-1 | top-5 | top-10 | median rank / candidates | random top-1 |
|---|---:|---:|---:|---:|---:|---:|
| fingerprint only | 1,945 | 31.5% | 60.5% | 72.3% | 3 / 44 | 5.8% |
| fingerprint and explained share | 1,945 | 32.3% | 61.2% | 73.2% | 3 / 44 | 5.8% |
| all three | 1,945 | 65.1% | 91.4% | 95.3% | 1 / 44 | 5.8% |
| same, ≥ 10 candidates | 1,700 | 62.5% | 90.3% | 94.6% | 1 / 55 | 2.7% |
| all three, only candidates of the true formula (oracle) | 1,945 | 69.8% | 92.5% | 95.9% | 1 / 29 | 17.2% |

- **By polarity** (all three): positive mode 66.6% top-1 and 95.3%
  top-10; negative mode 63.5% and 95.3%.
- The true compound is missing from the candidates for 2 features.
- **Calibration** (all three): the predictions are conservative.

  | P(top-1) | 0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-0.95 | 0.95-1 |
  |---|---:|---:|---:|---:|---:|---:|
  | n | 457 | 453 | 398 | 266 | 199 | 172 |
  | predicted | 0.12 | 0.30 | 0.49 | 0.70 | 0.88 | 0.98 |
  | observed | 0.35 | 0.52 | 0.69 | 0.87 | 0.97 | 1.00 |

- **Accepted by estimated FDR:**

  | estimated FDR | accepted | observed FDR |
  |---|---:|---:|
  | 0.05 | 299 (15%) | 0.013 |
  | 0.10 | 449 (23%) | 0.033 |
  | 0.20 | 727 (37%) | 0.095 |

**When the answer is not a candidate.** I simulated this by removing the
true structure from each library test query (1,473 queries):
- **The top candidate still gets confident probabilities:** median 0.27;
  0.5 or more for 23% of queries, and 0.9 or more for 5.6%.
- **Mixing in absent answers breaks the FDR:**

  | share of features with the answer present | estimated FDR | accepted | observed FDR |
  |---|---:|---:|---:|
  | 100% | 0.05 | 192 | 0.06 |
  | 80% | 0.05 | 226 | 0.20 |
  | 50% | 0.05 | 301 | 0.39 |

- **Nothing simple tells present from absent.** The top candidate's
  fingerprint log-likelihood, explained share, probability, margin and
  candidate count separate them only weakly: AUC 0.54 to 0.58 each, 0.62
  for a logistic model of all of them. The best candidate for an absent
  compound fits about as well as the compound would.
- **Scaling the probabilities by the share present** (`--present-probability`)
  makes the estimate safe, but accepts almost nothing at 80%.
- **Wrong top candidates are rarely close analogues.** Their Tanimoto to
  the true structure (Morgan 2048 bits) has median 0.20; 0.5 or more for
  20%, and 0.7 or more for 8%. That holds whether the answer is present
  or absent.
- **So the probabilities and FDR hold for compounds that are in the
  candidate databases.** For samples where many compounds may be missing,
  treat them as upper bounds.

**Reading.**
- **The prior is half the result on ENTACT.** Top-1 doubles, from 32% to
  65%, and top-10 rises from 73% to 95%. On library test spectra the gain
  is smaller, from 32% to 42%.
  - ENTACT compounds are EPA chemicals with many patents and papers, even
    more so than the average library compound. That also explains why the
    probabilities are conservative on ENTACT and accurate on library test
    spectra.
  - For a truly unknown compound with little literature, expect the
    fingerprint-only numbers.
- **The explained share adds about 1 point of top-1.** It is the only
  formula-level evidence available from MS2 alone.
- **The fingerprint alone** puts the true compound in the top 10 among 44
  candidates for 72% of features. That is about the same as on library
  test spectra, so the model transfers from library spectra to real LC-MS
  runs.
- **A formula filter is worth little now.** Even a perfect formula filter
  adds 5 points of top-1 (65.1% to 69.8%). The formula score is right
  first for about 63% of features (`FORMULA.md`), so the realistic gain is
  smaller.
- **Speed:** a run of about 450 features with MS2 is ranked in 1.3 s
  against 1.13 M candidates, using 210 MB.

## Open problems

- **Compounds outside the databases:** the probabilities assume the answer
  is a candidate, and nothing tried here detects when it is not (see
  above). A larger candidate space (all of PubChem, generated structures)
  shrinks the problem but makes ranking harder.
- **Formula score:** integrating the MS1 formula score (`FORMULA.md`)
  needs halogens in the formula search, and a weight fitted on LC-MS data
  with MS1. Library spectra have no MS1 for it. The oracle bound is
  +5 points, and the explained share already captures part of it.
- **Model:**
  - Fragment subformulas as input help within a formula but not across
    formulas (run 4 above).
  - A larger model, or a transformer over peaks, was not tried.
- **Training data imbalance:** Enveda-180 (timsTOF, 1.16 M spectra of
  natural-product-like compounds) is 63% of the exported spectra.
  - Capping spectra per structure helps structures outside the databases
    and hurts those in them.
  - Most library structures in the validation fold are in none of
    PubChemLite, ChEBI or COCONUT.
