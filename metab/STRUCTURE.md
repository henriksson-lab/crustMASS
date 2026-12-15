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

The output has one row per feature and candidate: run, feature, polarity,
m/z, RT, MS2 count, ion type, neutral mass, rank, score, the score gap to
the next candidate, the number of candidates, then the candidate's
InChIKey, name, formula, mass error (ppm), SMILES and source databases.
The ion type comes from the feature's adduct group if it has one, and is
[M+H]+ / [M-H]- otherwise.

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
    instrument class (Orbitrap/FT, TOF, ion trap, other) and the polarity
    are added to the input.
- **Network:** LayerNorm, two GELU layers of 1024, dropout 0.2, and a
  linear output of 2215 logits. 24 M parameters, 97 MB as f32.
- **Training:** binary cross-entropy, AdamW, a one-cycle learning rate
  (peak 2e-3), batch 1024, 8 epochs, about 60 s per epoch on a Quadro RTX
  5000 (shared).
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
  | merged (first InChIKey block) | | | 1,132,278 |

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

All scratch files are under `/husky/temp/metab/structure/`.

```sh
cargo run --release --example export_training -- open-2026.12-curated.msp data
python3 -I metab/tools/structure_model.py fingerprints data          # 1 min, 24 processes
python3 -I metab/tools/structure_model.py featurize data             # 1 min
python3 -I metab/tools/structure_model.py train data run1 --holdout MSV000091754/lists --epochs 8
python3 -I metab/tools/structure_model.py export run1 --data data    # model.bin, check.tsv
cargo run --release --example structure_check -- run1/model.bin run1/check.tsv
python3 -I metab/tools/structure_model.py candidates open.mscand data/structures.tsv candidates/merged.tsv   # 6.5 min
```

- **Candidate TSVs:** tab-separated with a header containing at least
  `smiles`, and optionally `id`, `name`, `inchikey` and `source`/`sources`.
  RDKit recomputes the InChIKey and formula. Structures are deduplicated
  by the first InChIKey block, keeping the first file's entry and merging
  the sources.
- **The `.mscand` file:** magic `MSCAND01`, a text header, then 64-byte
  aligned sections: `mass` (f64, ascending), packed fingerprints
  (277 bytes per structure), string offsets, and strings. It is
  memory-mapped; 1.13 M structures take 573 MB.

## Evaluation

**Library spectra.** One spectrum per held-out structure (structure-disjoint
test fold, 12,135 structures). Candidates are the library's structures with
the same formula.

| subset | n | top-1 | top-5 | top-10 | median rank / candidates | random top-1 |
|---|---:|---:|---:|---:|---:|---:|
| all | 12,135 | 40.6% | 70.7% | 80.4% | 2 / 21 | 18.8% |
| ≥ 2 candidates | 10,951 | 34.1% | 67.6% | 78.3% | 3 / 26 | 10.0% |
| ≥ 10 candidates | 7,821 | 27.0% | 56.2% | 69.6% | 4 / 48 | 3.0% |

**ENTACT LC-MS (MSV000091754, 20 runs, Orbitrap, CE 30).**
- **Query set:** features with MS2 whose m/z is the [M+H]+ / [M-H]- of a
  compound in that run's mixture (5 ppm).
- **Candidates:** within 5 ppm of the neutral mass.
- **Reported:** the rank of the best-ranked mixture compound of that mass.
  None of these compounds' spectra were used in training.
- **Why it is a lower bound:** some of these features are background, or
  isomers of other compounds, at the same mass
  (`examples/structure_bench.rs`).

| candidates | n (true compound present) | top-1 | top-5 | top-10 | median rank / candidates | random top-1 |
|---|---:|---:|---:|---:|---:|---:|
| library structures (248 k) | 1,910 (37 absent) | 56.6% | 85.7% | 93.7% | 1 / 6 | 30.6% |
| same, ≥ 10 candidates | 743 | 38.5% | 67.7% | 83.8% | 2 / 23 | 5.0% |
| open databases merged (1.13 M) | 1,945 (2 absent) | 30.6% | 59.1% | 73.8% | 4 / 44 | 5.8% |
| same, ≥ 10 candidates | 1,696 | 26.1% | 53.6% | 69.9% | 5 / 55 | 2.6% |

By polarity, against the merged databases: positive mode 32.0% top-1 and
75.3% top-10; negative mode 29.1% and 72.1%.

**Reading.**
- Against 1.13 M structures, the true compound is in the top 10 for three
  features in four, and in first place for almost one in three. That is
  five times random.
- The ENTACT mixtures are environmental chemicals (pesticides, PFAS,
  pharmaceuticals, industrial compounds). Their spectra were held out from
  training, but compound classes like them are in the training library.
- A query against the library-structure candidates is an easier question
  (median 6 candidates), and its top-1 rate partly reflects the prior of
  being in a spectral library.
- Speed: a run of about 450 features with MS2 is ranked in 3.5 s against
  1.13 M candidates, on 40 cores under load.

## Open problems

- **No confidence:**
  - The score gap to the next candidate is reported but not calibrated.
  - There is no q-value. A target-decoy scheme over candidate structures
    (decoy fingerprints, or held-out structures) would give one.
- **Candidate prior:** COCONUT natural products dominate some masses. A
  prior from the number of sources, or from PubChemLite's annotation
  counts, would help, as metadata scores do in MetFrag.
- **Formula and structure kept apart:** combining with the formula score
  (`FORMULA.md`) would prune candidates of the wrong formula at the same
  nominal mass and ppm.
- **Model:**
  - Only binned peaks, with no subformula annotation of the fragments. Peak
    formulas (the formula-annotation code exists) are the strongest
    feature in published models.
  - 8 epochs of a 2-layer MLP. A larger model, or a transformer over
    peaks, was not tried.
- **Training data imbalance:** Enveda-180 (timsTOF, 1.16 M spectra of
  natural-product-like compounds) is 63% of the exported spectra. Weighting
  by structure or by source was not tried.
