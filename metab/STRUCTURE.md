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
- **Candidate columns:** rank, probability, total score, its fingerprint
  and prior parts, InChIKey, name, formula, mass error (ppm), SMILES and
  source databases.

The ion type comes from the feature's adduct group if it has one, and is
[M+H]+ / [M-H]- otherwise. `--no-prior` ranks by the fingerprint alone.

## Ranking, probability and FDR

- **Total score:** `a * (b . z) + prior . w`. `b . z` is the fingerprint
  log-likelihood. `a` and the prior weights `w` are fitted on validation
  spectra (`structure_model.py evaluate`) and stored in the model file.
- **Prior features:** from PubChemLite, `log1p` of the PubMed and patent
  counts and the number of annotation types; and whether the structure is
  in PubChemLite, ChEBI or COCONUT (`tools/candidate_sources.py`). They
  are stored per structure in the candidate file.
- **The fit:** a conditional logit, the softmax over each query's
  candidates. It maximises the probability of the true structure, so the
  softmax of the totals is a probability that the candidate is right,
  given that the right structure is among the candidates.
  - The fit uses only candidates that are in at least one database.
    Otherwise "only in the spectral library" would give the answer away:
    every validation query is a library structure.
- **Fitted weights** (run 3):
  - `a` = 0.027.
  - PubMed +0.15 and patents +0.19 per log unit; annotation types -0.03.
  - In PubChemLite +0.26, in ChEBI +1.15, in COCONUT +0.55.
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
cargo run --release --example export_training -- open-2026.12-curated.msp data
python3 -I metab/tools/structure_model.py fingerprints data          # 1 min, 24 processes
python3 -I metab/tools/structure_model.py featurize data             # 1 min
python3 -I metab/tools/structure_model.py train data run3 --holdout MSV000091754/lists --epochs 8 --mass   # 10 min
python3 -I metab/tools/candidate_sources.py candidates pubchemlite chebi coconut
python3 -I metab/tools/structure_model.py candidates open.mscand library=data/structures.tsv \
    candidates/pubchemlite.tsv candidates/chebi.tsv candidates/coconut.tsv                                # 14 min
python3 -I metab/tools/structure_model.py evaluate data run3 open.mscand --holdout MSV000091754/lists      # ranker.json
python3 -I metab/tools/structure_model.py export run3 --data data   # model.bin with the ranker, check.tsv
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

**Library spectra against the databases.** The test structures that are
in PubChemLite, ChEBI or COCONUT, one spectrum each (1,550). Candidates are
the database structures within 5 ppm of the true mass. The ranker was
fitted on 1,570 validation structures.

| ranking | top-1 | top-5 | top-10 | median rank / candidates |
|---|---:|---:|---:|---:|
| fingerprint only | 32.1% | 60.8% | 74.5% | 3 / 36 |
| prior only | 32.0% | 64.4% | 77.0% | 3 / 36 |
| fingerprint and prior | 41.5% | 72.3% | 82.3% | 2 / 36 |

- Random top-1 is 7.6%.
- **Calibration** (fingerprint and prior): the mean predicted probability
  of the top candidate against the observed rate, by bin:

  | P(top-1) | 0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-0.95 | 0.95-1 |
  |---|---:|---:|---:|---:|---:|---:|
  | predicted | 0.12 | 0.30 | 0.50 | 0.69 | 0.88 | 0.99 |
  | observed | 0.14 | 0.33 | 0.46 | 0.68 | 0.88 | 0.96 |

- At an estimated FDR of 0.1, 283 of the 1,550 (18%) are accepted, with
  an observed FDR of 0.124.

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
| fingerprint and prior | 1,945 | 63.9% | 90.7% | 95.0% | 1 / 44 | 5.8% |
| same, ≥ 10 candidates | 1,700 | 61.4% | 89.6% | 94.3% | 1 / 55 | 2.7% |
| fingerprint and prior, only candidates of the true formula (oracle) | 1,945 | 69.2% | 92.3% | 95.8% | 1 / 29 | 17.2% |

- **By polarity** (fingerprint and prior): positive mode 65.3% top-1 and
  94.9% top-10; negative mode 62.4% and 95.1%.
- The true compound is missing from the candidates for 2 features.
- **Calibration** (fingerprint and prior): the predictions are
  conservative.

  | P(top-1) | 0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-0.95 | 0.95-1 |
  |---|---:|---:|---:|---:|---:|---:|
  | n | 457 | 463 | 398 | 272 | 196 | 159 |
  | predicted | 0.12 | 0.30 | 0.49 | 0.70 | 0.87 | 0.98 |
  | observed | 0.33 | 0.51 | 0.70 | 0.86 | 0.95 | 1.00 |

- **Accepted by estimated FDR:**

  | estimated FDR | accepted | observed FDR |
  |---|---:|---:|
  | 0.05 | 278 (14%) | 0.018 |
  | 0.10 | 424 (22%) | 0.038 |
  | 0.20 | 704 (36%) | 0.102 |

**Reading.**
- **The prior is half the result on ENTACT.** Top-1 doubles, from 31.5% to
  63.9%, and top-10 rises from 72% to 95%. On library test spectra the gain
  is smaller, from 32% to 42%.
  - ENTACT compounds are EPA chemicals with many patents and papers, even
    more so than the average library compound. That also explains why the
    probabilities are conservative on ENTACT and accurate on library test
    spectra.
  - For a truly unknown compound with little literature, expect the
    fingerprint-only numbers.
- **The fingerprint alone** puts the true compound in the top 10 among 44
  candidates for 72% of features. That is about the same as on library
  test spectra, so the model transfers from library spectra to real LC-MS
  runs.
- **A formula filter is worth little now.** Even a perfect formula filter
  adds 5 points of top-1 (63.9% to 69.2%). The formula score is right
  first for about 63% of features (`FORMULA.md`), so the realistic gain is
  smaller.
- **Speed:** a run of about 450 features with MS2 is ranked in 4 s against
  1.13 M candidates, using 190 MB.

## Open problems

- **Calibration outside the libraries:** the probabilities hold for
  compounds like the library's, and are conservative for well-studied
  chemicals. They are not tested on compounds missing from all databases,
  where the right answer is not a candidate. Being right "given that the
  answer is a candidate" ignores that case.
- **Formula score:** integrating it (`FORMULA.md`) needs halogens in the
  formula search, and a weight fitted on LC-MS data with MS1. Library
  spectra have no MS1 for it. The oracle bound above is +5 points.
- **Model:**
  - Only binned peaks, with no subformula annotation of the fragments.
    Peak formulas are the strongest feature in published models.
  - A 2-layer MLP; a larger model, or a transformer over peaks, was not
    tried.
- **Training data imbalance:** Enveda-180 (timsTOF, 1.16 M spectra of
  natural-product-like compounds) is 63% of the exported spectra.
  - Capping spectra per structure helps structures outside the databases
    and hurts those in them.
  - Many library structures (most of the validation fold) are in none of
    PubChemLite, ChEBI or COCONUT.
