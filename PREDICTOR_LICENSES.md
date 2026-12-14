# Peptide property predictors: licence audit for an open DIA engine

Audit date: 2026-12-12. Scope: predictors that a permissively licensed (commercial
use allowed) Rust DIA search engine could embed or ship weights for.

Criterion for "open": OSI-licensed code AND weights that may be used commercially
and redistributed. "Free for academics", non-commercial, or no-licence = NOT open.
CC-BY-4.0 weights are counted as usable (commercial use + redistribution allowed,
attribution required); CC-BY is not an OSI software licence, so this is noted.

Method: licence files read from cloned repositories (git clone --depth 1 of the
default branch on 2026-12-12), GitHub API licence metadata, Zenodo REST API
(`https://zenodo.org/api/records/<id>`, field `metadata.license`), DataCite API
for figshare DOIs, and paper full text via Europe PMC. Every claim carries its
source URL. Where a fact was inferred rather than read, it says "INFERRED".
Where something is unclear, it says "AMBIGUOUS".

---------------------------------------------------------------------------

## 1. Summary table

Legend for "Embeddable?": YES = code and weights both under permissive / CC-BY
terms with an explicit statement found; YES* = usable but with a caveat listed
in the detail section; NO = closed, non-commercial, copyleft, or no licence.

| Predictor (task) | Code licence | Weights licence (source) | Framework / ONNX | Embeddable? |
|---|---|---|---|---|
| AlphaPeptDeep MS2 (frag) | Apache-2.0 | Apache-2.0 by inclusion: GitHub release of the Apache repo; Koina copy on Zenodo explicitly Apache-2.0 | PyTorch; no ONNX shipped | YES* (see 2.1) |
| AlphaPeptDeep RT | Apache-2.0 | same as above | PyTorch; no ONNX | YES* |
| AlphaPeptDeep CCS | Apache-2.0 | same as above | PyTorch; no ONNX | YES* |
| AlphaPeptDeep charge | Apache-2.0 | same release (charge.pth in pretrained_models_v3.zip) | PyTorch; no ONNX | YES* |
| Prosit 2019 (frag + iRT) | Apache-2.0 (archived repo) | Apache-2.0 (figshare/DataCite) and Apache-2.0 / CC-BY-4.0 (Koina Zenodo) | Keras/TF; TF SavedModel on Koina | YES |
| Prosit 2020 HCD/CID/TMT, 2023 timsTOF, 2024/2025 PTM, XL, MultiFrag | dlomix MIT, Koina Apache-2.0 | CC-BY-4.0 (Zenodo, per record) | TF SavedModel (MultiFrag: PyTorch) | YES (attribution) |
| MS2PIP (XGBoost) | Apache-2.0 | CC-BY-4.0 (Zenodo 13270668); Koina JSON copies Apache-2.0 (Zenodo 12903888) | XGBoost JSON; Rust feature code exists (ms2rescore-rs, Apache-2.0) | YES |
| pDeep3 | Apache-2.0 | weights committed in the Apache-2.0 repo, no separate licence | TF1/TF2 checkpoints | YES* (repo also bundles proprietary Thermo/Sciex DLLs) |
| UniSpec | NIST software statement (permissive, not OSI-listed) | NIST statement (in repo) and CC-BY-4.0 (Koina Zenodo 10391561) | PyTorch | YES* (training data = NIST libraries, see 2.5) |
| PredFull | NONE (no LICENSE file); README says "Free for academic uses." | Google Drive, no licence | Keras/TF | NO |
| AlphaPept | Apache-2.0 | n/a: AlphaPept has no DL property predictor; Koina "AlphaPept_*" models are AlphaPeptDeep | - | n/a |
| DeepDIA (frag, iRT, detectability) | BSD-3-Clause | weights committed in the BSD-3 repo | Keras HDF5 | YES* (old, unmodified peptides only) |
| Chimerys / Inferys | proprietary (MSAID / Thermo) | not public | - | NO |
| DeepLC (RT) | Apache-2.0 | weights in the Apache repo; Koina copy Apache-2.0 (Zenodo 7971241) | PyTorch (v4); TF SavedModel on Koina | YES |
| Chronologer (RT) | Apache-2.0 | weights in the Apache repo; Koina copy Apache-2.0 (Zenodo 13742304, uploaded by the author) | PyTorch / TorchScript | YES |
| AutoRT (RT) | GPL-3.0 | weights in the GPL-3.0 repo | Keras HDF5 | NO (copyleft) |
| IM2Deep (CCS) | Apache-2.0 | weights in the Apache repo; Koina copy Apache-2.0 (Zenodo 13134482) | PyTorch Lightning; TF SavedModel on Koina | YES |
| Meier et al. 2021 CCS = theislab/DeepCollisionalCrossSection | BSD-3-Clause (theislab); MIT (mannlabs analysis repo) | checkpoint.zip committed in the BSD-3 repo | TF 1.13 checkpoint | YES* (TF1, needs conversion) |
| pFly (detectability) | model code in dlomix (MIT); no standalone repo found | MIT (Zenodo 15101723) | TF SavedModel | YES |
| DIA-NN built-in predictor | proprietary ("All rights are reserved") | not public | TorchScript files for tuned models | NO |

Rust inference runtimes:

| Runtime | Licence | Pure Rust? | LSTM / GRU / Transformer ONNX ops | Maturity |
|---|---|---|---|---|
| tract (sonos) | MIT OR Apache-2.0 | yes | LSTM, GRU, RNN, Scan, LayerNormalization, Attention all registered | v0.23.11 (2026-11-27), 5.1M crate downloads |
| burn + burn-onnx | MIT OR Apache-2.0 | yes (ndarray backend; also wgpu/cuda) | LSTM, GRU, RNN, Scan, Loop, LayerNormalization, Attention listed as supported | burn 0.22.1, burn-onnx 0.22.0; pre-1.0, fast-moving |
| candle (huggingface) | MIT OR Apache-2.0 | yes | candle-onnx: LSTM, RNN only; NO GRU, NO LayerNormalization op; candle-nn has native LSTM and GRU modules | candle 0.11.1; ONNX path is secondary |
| ort (pykeio) | MIT OR Apache-2.0 (onnxruntime itself MIT) | no: wraps native C++ onnxruntime; optional ort-tract / ort-candle backends | full onnxruntime op set | 2.0.0-rc.15, 30.7M downloads; still release-candidate |

---------------------------------------------------------------------------

## 2. Fragment intensity predictors

### 2.1 AlphaPeptDeep (peptdeep), MannLabs

- Code licence: Apache-2.0. Repo LICENSE.txt and README "freely available with an
  Apache License".
  https://github.com/MannLabs/alphapeptdeep/blob/main/LICENSE.txt
  https://github.com/MannLabs/alphapeptdeep#license
- Weights: downloaded at runtime from the repo's GitHub release
  `pre-trained-models`, asset `pretrained_models_v3.zip` (2025-05-01; contains
  generic/ms2.pth, rt.pth, ccs.pth, charge.pth, phospho/rt_phos.pth,
  digly/rt_digly.pth). URL hard-coded in
  peptdeep/constants/default_settings.yaml (`model_url`).
  https://github.com/MannLabs/alphapeptdeep/releases/tag/pre-trained-models
  https://github.com/MannLabs/alphapeptdeep/blob/main/peptdeep/constants/default_settings.yaml
  - AMBIGUOUS (minor): the release page and the zip contain no licence statement
    of their own (zip listing checked: no LICENSE file). They are release assets
    of an Apache-2.0 repository published by the same authors, so Apache-2.0 is
    the natural reading, but it is INFERRED, not stated.
  - Independent explicit statement: the Koina team re-published TorchScript
    exports of the AlphaPeptDeep generic models on Zenodo under Apache-2.0:
    MS2 https://zenodo.org/records/7576749 , RT https://zenodo.org/records/7576813 ,
    CCS https://zenodo.org/records/7576732 (all `license: apache2.0`, creator
    Lautenbacher, TUM, i.e. a third party, not MannLabs). These are 2023
    snapshots, older than pretrained_models_v3.
  - Recommendation: if shipping the weights, ask MannLabs for a one-line
    confirmation (e.g. a LICENSE in the release) to remove the ambiguity.
- Training data: public PRIDE data (ProteomeTools and others per the paper).
  ProteomeXchange resources moved to a default CC0 licence in 2020
  (https://pmc.ncbi.nlm.nih.gov/articles/PMC9825490/ , NAR 2023 PX update);
  older datasets followed EMBL-EBI terms of use
  (https://pmc.ncbi.nlm.nih.gov/articles/PMC7145525/). No constraint on weights
  found.
- Framework: PyTorch. No ONNX export code in the repo (grep for "onnx" in
  peptdeep source: no hits). ONNX export via torch.onnx is INFERRED feasible
  (standard nn.LSTM, Conv1d, HuggingFace BertEncoder) but NOT TESTED.
- Architecture (read from the *.pth.txt model summaries inside
  pretrained_models_v3.zip):
  - MS2: ModelMS2Bert; AA embedding 27x240 + modification embedding from a
    103-element chemical-composition vector + meta embedding (charge, NCE,
    instrument; Linear 9->7); 4 BERT layers, hidden 256, FFN 1024, GELU; output
    4 channels per fragment position (b, y, b_modloss, y_modloss) x charge 1-2.
    ms2.pth 16.2 MB (approx. 4M fp32 params, INFERRED from file size).
  - RT: ModelRT_LSTM: 3 Conv1d (k=3,5,7) + 2-layer bidirectional LSTM(128) +
    attention-sum + MLP. rt.pth 2.8 MB.
  - CCS: ModelCCS_LSTM: same CNN + biLSTM(128, 2 layers) encoder, charge
    concatenated before the decoder. ccs.pth 2.9 MB.
  - Charge: ChargeModelForModAASeq, transformer, hidden_dim 128
    (peptdeep/model/charge.py). charge.pth 3.4 MB.
  https://github.com/MannLabs/alphapeptdeep/blob/main/peptdeep/model/ms2.py
  https://github.com/MannLabs/alphapeptdeep/blob/main/peptdeep/model/rt.py
  https://github.com/MannLabs/alphapeptdeep/blob/main/peptdeep/model/ccs.py
- Inputs: sequence, modifications (any modification expressible as an elemental
  composition, via the mod_elements feature vector), precursor charge, NCE,
  instrument in {QE, Lumos, timsTOF, SciexTOF, ThermoTOF}
  (peptdeep/constants/model_const.yaml).
  https://github.com/MannLabs/alphapeptdeep/blob/main/peptdeep/constants/model_const.yaml
- Outputs: b/y (+ modloss) intensities charge 1-2; RT (normalised); CCS (and
  mobility via conversion); precursor charge probabilities.

### 2.2 Prosit (all variants) and Koina-hosted Prosit weights

- Original code: kusterlab/prosit, Apache-2.0, archived.
  https://github.com/kusterlab/prosit/blob/master/LICENSE
  README points to dlomix for training code and Koina for current models.
- Training code dlomix: MIT. https://github.com/wilhelm-lab/dlomix/blob/main/LICENSE
- Koina server code: Apache-2.0. https://github.com/wilhelm-lab/koina/blob/main/LICENSE
  (Koina also ships NVIDIA_Deep_Learning_Container_License.pdf for its Triton
  Docker base image; irrelevant if only the weights are reused.)
- Prosit 2019 original weights (figshare project 35582): DataCite rights
  "Apache 2.0" for "Prosit - Model - Fragmentation" (10.6084/m9.figshare.6965753),
  "Prosit - Model - iRT" (10.6084/m9.figshare.6965801) and "Prosit (Non
  tryptic) - Model - Fragmentation" (10.6084/m9.figshare.12936947).
  https://api.datacite.org/dois/10.6084/m9.figshare.6965753.v1
  https://api.datacite.org/dois/10.6084/m9.figshare.6965801.v1
  https://api.datacite.org/dois/10.6084/m9.figshare.12936947.v1
  (Note: the figshare API itself returned an empty licence field and the
  figshare web page returned HTTP 403 to automated fetch; the licence was read
  from DataCite metadata registered by figshare.)
  The ProteomeTools training data on figshare is likewise "Apache 2.0" per
  DataCite (10.6084/m9.figshare.6860261, 6874778, 12937092).
- Koina weight records (Zenodo; URLs taken from the `.zenodo` files in
  https://github.com/wilhelm-lab/koina/tree/main/models ):
  | Koina model | Zenodo record | Licence |
  |---|---|---|
  | Prosit_2019_intensity | https://zenodo.org/records/7565518 | apache2.0 |
  | Prosit_2019_irt | https://zenodo.org/records/7671314 | cc-by-4.0 |
  | Prosit_2019_irt_supplement | https://zenodo.org/records/7671350 | cc-by-4.0 |
  | Prosit_2020_intensity_CID | https://zenodo.org/records/7681435 | cc-by-4.0 |
  | Prosit_2020_intensity_HCD | https://zenodo.org/records/7681452 | cc-by-4.0 |
  | Prosit_2020_intensity_TMT | https://zenodo.org/records/7681498 | cc-by-4.0 |
  | Prosit_2020_irt_TMT | https://zenodo.org/records/7681553 | cc-by-4.0 |
  | Prosit_2023_intensity_timsTOF | https://zenodo.org/records/8211811 | cc-by-4.0 |
  | Prosit_2024_intensity_cit / irt_cit | https://zenodo.org/records/14673884 , https://zenodo.org/records/13891386 | cc-by-4.0 |
  | Prosit_2024_intensity_PTMs_gl / irt_PTMs_gl | https://zenodo.org/records/14060540 , https://zenodo.org/records/14060493 | cc-by-4.0 |
  | Prosit_2025_intensity_22PTM | https://zenodo.org/records/14060540 (same file as PTMs_gl) | cc-by-4.0 |
  | Prosit_2025_intensity_40PTM / irt_40PTM | https://zenodo.org/records/17641485 , https://zenodo.org/records/18935907 | cc-by-4.0 |
  | Prosit_2025_irt_22PTM | https://zenodo.org/records/17798879 | cc-by-4.0 |
  | Prosit_2025_intensity_lac / irt_lac | https://zenodo.org/records/17522962 , https://zenodo.org/records/17523023 | cc-by-4.0 |
  | Prosit_2025_intensity_ptm2 / irt_ptm2 | https://zenodo.org/records/15389237 , https://zenodo.org/records/15389155 | cc-by-4.0 |
  | Prosit XL CMS2 / CMS3 / NMS2 | https://zenodo.org/records/10277646 , https://zenodo.org/records/10281001 , https://zenodo.org/records/11259344 | cc-by-4.0 |
  | Prosit_2025_intensity_MultiFrag (HCD/ECD/EID/UVPD) | https://zenodo.org/records/15064340 | cc-by-4.0 |
  Uploaders are Kuster/Wilhelm lab members (Lautenbacher, Gabriel, Giurcoiu,
  Kalhor) or the model author (Lapin for MultiFrag), i.e. the rights holders'
  groups. CC-BY-4.0 permits commercial use and redistribution with attribution.
- Format: TensorFlow SavedModel (zip, approx. 13-21 MB each); MultiFrag is
  PyTorch. ONNX: none provided; tf2onnx (Apache-2.0,
  https://github.com/onnx/tensorflow-onnx) is the expected path, NOT TESTED.
- Architecture (dlomix re-implementation, MIT): embedding (dim 16) ->
  bidirectional GRU (256) -> GRU (512) with attention -> regressor 512; meta
  inputs precursor charge (one-hot) and collision energy; output 174 values
  (29 cleavage positions x b/y x charge 1-3); max peptide length 30.
  https://github.com/wilhelm-lab/dlomix/blob/main/src/dlomix/models/prosit.py
  INFERRED: the Koina SavedModels match this architecture (not opened).
- Modifications: 2019/2020 HCD: Carbamidomethyl C (fixed), Oxidation M; TMT
  variant: TMT labels; 2024/2025 PTM variants: extended PTM sets (22 / 40
  PTMs per model name). Instrument: implicit (Orbitrap) except timsTOF model.

### 2.3 MS2PIP (XGBoost), CompOmics

- Code: Apache-2.0. https://github.com/compomics/ms2pip/blob/main/LICENSE
- Weights: downloaded from https://genesis.ugent.be/uvpublicdata/ms2pip/ with
  fallback to Zenodo record 13270668 (ms2pip/_utils/xgb_models.py).
  Zenodo 13270668 "MS2PIP XGBoost model files": cc-by-4.0.
  https://zenodo.org/records/13270668
  https://github.com/compomics/ms2pip/blob/main/ms2pip/_utils/xgb_models.py
  Koina JSON conversions: https://zenodo.org/records/12903888 (apache2.0),
  HCD2021 B/Y https://zenodo.org/records/7576604 , https://zenodo.org/records/7576711
  (apache2.0); served by Triton FIL backend.
- Models: HCD (2019, 2021), CID, TTOF5600, TMT, iTRAQ, iTRAQphospho, CID_TMT,
  Immuno_HCD, timsTOF 2023 and 2024 (ms2pip/constants.py, Zenodo file list).
  Sizes from 1.6 MB to 614 MB (Immuno_HCD_Y) per file.
- Inputs: hand-crafted per-fragment feature vectors computed from sequence,
  modifications and precursor charge; no NCE input (one model per instrument /
  fragmentation). Feature computation is ALREADY IMPLEMENTED IN RUST in
  ms2rescore-rs (Apache-2.0, src/ms2pip), which ms2pip depends on.
  https://github.com/compomics/ms2rescore-rs
- Outputs: b, y (some models b2, y2, c, z) intensities.
- Rust embedding: evaluate XGBoost JSON trees directly (no NN runtime needed).
  ONNX: not provided (onnxmltools can convert XGBoost, NOT TESTED).

### 2.4 pDeep3, pFind Studio

- Code: LICENSE.txt "Licensed under the Apache License, Version 2.0" (GitHub
  reports NOASSERTION because of the preamble line).
  https://github.com/pFindStudio/pDeep3/blob/master/LICENSE.txt
- Weights: TF checkpoints committed in the repo at pDeep/tmp/model/
  (pretrain-180921-modloss-mod8D, pretrain-tf2-200412, tf1-mod8D-unknown-ce=30,
  EThcD-*-Lumos-CE28, RT-model; approx. 9.3 MB each). No separate weight
  licence: covered by the repo Apache-2.0 (INFERRED by inclusion).
  https://github.com/pFindStudio/pDeep3/tree/master/pDeep/tmp/model
- CAVEAT: the same repo bundles proprietary Thermo RawFileReader and Sciex
  DLLs under pDeep/psmLabel/ with THERMO_LICENSE.txt ("You may not commercially
  exploit this Software ..."). These are not part of the weights, but the repo
  must not be vendored wholesale.
  https://github.com/pFindStudio/pDeep3/blob/master/THERMO_LICENSE.txt
- Framework: TensorFlow 1.13 (TF2 variants also present). Last push 2020-12.
  Superseded by AlphaPeptDeep (same lead author, Wen-Feng Zeng).
- Inputs: sequence, modinfo (pDeep modification config), precursor charge,
  instrument, NCE (README). Outputs: b, y, b-ModLoss, y-ModLoss (HCD) or b, y, c,
  z (EThcD; ProteomeTools Lumos CE28 only), charge 1-2; plus RT model.
  https://github.com/pFindStudio/pDeep3#readme

### 2.5 UniSpec, NIST

- Code: NIST Software Licensing Statement (permissive: use, copy, modify,
  distribute; keep notice; acknowledge NIST; no copyright in the US for NIST
  employee work). Not an OSI-listed licence. AMBIGUOUS: outside the US the
  copyright status of US-government works is not defined by the statement.
  https://github.com/usnistgov/UniSpec/blob/main/LICENSE.md
- Weights: in repo at saved_models/unispec23 (ckpt 59.8 MB) under the same
  statement; Koina copy https://zenodo.org/records/10391561 cc-by-4.0
  (uploaded by Lapin, a UniSpec author).
- Training data: NIST MSP spectral libraries (README "raw mass spectral data
  from NIST MSP files"). Terms of those libraries NOT checked here; flag if
  re-training. Weights themselves are released under the terms above.
- Architecture: transformer, 9 blocks, embed 256, talking-heads attention,
  seq_len 40, output 7919-dim dictionary of ion annotations (full fragment
  series incl. internal / immonium); PyTorch
  (saved_models/unispec23/model_config.yaml, models.py).
- Inputs: sequence, charge 1-8, NCE, modifications {Acetyl, Carbamidomethyl,
  Gln->pyro-Glu, Glu->pyro-Glu, Oxidation, Phospho, Pyro-carbamidomethyl}
  (saved_models/unispec23/modifications.txt, dic.yaml).
  https://github.com/usnistgov/UniSpec
- ONNX: none provided.

### 2.6 PredFull

- NO LICENSE file in the repo; GitHub licence field empty. README states
  "Free for academic uses." Weights (pm.h5) on Google Drive with no licence.
  https://github.com/lkytal/PredFull#readme
- Verdict: NOT usable.

### 2.7 AlphaPept

- Code Apache-2.0. https://github.com/MannLabs/alphapept
- The AlphaPept package contains no deep-learning property predictor (module
  list: search, score, matching, feature_finding, quantification, ...; no model
  files). https://github.com/MannLabs/alphapept/tree/master/alphapept
- Koina's "AlphaPept_ms2_generic" etc. are AlphaPeptDeep models (Koina notes
  cite the AlphaPeptDeep paper).
  https://github.com/wilhelm-lab/koina/tree/main/models/AlphaPept

### 2.8 DeepDIA

- Code: BSD-3-Clause. https://github.com/lmsac/DeepDIA/blob/master/LICENSE
- Weights in repo: data/models/charge2, charge3 (MS/MS), irt, detectability
  (Keras HDF5), trained on HeLa Q Exactive HF data (Bruderer 2017). Covered by
  repo BSD-3 (INFERRED by inclusion).
- Inputs: unmodified standard-amino-acid sequences, length <= 50; separate
  models per precursor charge 2 and 3. Outputs: b/y intensities, iRT,
  detectability. Old (TF2/Keras) and narrow; low priority.
  https://github.com/lmsac/DeepDIA#readme

### 2.9 Chimerys / Inferys (MSAID)

- Closed. CHIMERYS is developed by MSAID and distributed by Thermo; requires a
  Proteome Discoverer licence and a CHIMERYS account; INFERYS predictions run
  as a cloud service.
  https://docs.thermofisher.com/r/Proteome-Discoverer-3.1-User-Guide/en-US1296965387v1
  https://assets.thermofisher.com/TFS-Assets/CMD/posters/PO66098-lsms-CHIMERYS_ProteomeDiscoverer-ASMS-PO66098.pdf
- MSAID's only public CHIMERYS repo holds manuscript analysis scripts (MIT),
  not the engine or models. https://github.com/msaid-de/chimerys-manuscript
- Verdict: NOT usable (confirmed closed).

---------------------------------------------------------------------------

## 3. Retention time predictors

### 3.1 DeepLC, CompOmics
- Code Apache-2.0. https://github.com/compomics/DeepLC/blob/main/LICENSE
- Weights in repo deeplc/package_data/models/ (full_hc_PXD005573_pub_*.pt,
  2.6-5.7 MB; multitask_*.pt 10.7 and 23.2 MB), PyTorch, v4.5.1. Covered by
  repo Apache-2.0 (INFERRED by inclusion). Training data PXD005573 (PRIDE).
  Koina copy of the older Keras model: https://zenodo.org/records/7971241
  (apache2.0, TF SavedModel).
- Inputs: sequence + any modification via atomic-composition features;
  outputs RT (calibrated per run). https://github.com/compomics/DeepLC#readme
- Architecture: CNN on one-hot / atomic composition / di-AA features (Koina
  preprocessing steps Deeplc_Preprocess_*); parameter count not stated.

### 3.2 Chronologer, Searle lab
- Code Apache-2.0. https://github.com/searlelab/chronologer/blob/main/LICENSE
- Weights in repo models/Chronologer_20220601193755.pt (0.5 MB, PyTorch).
  Koina copy: https://zenodo.org/records/13742304 (apache2.0, uploaded by
  D. Wilburn, the first author).
- Trained on a harmonised database of >2.6M RT observations from 11 community
  datasets; 17 built-in modification types (Carbamidomethyl, Oxidation,
  Phospho STY, Acetyl, Succinyl, GG, methylations, ...), length 6-50; output in
  % ACN (C18). https://github.com/searlelab/chronologer#readme
- Architecture: 1D CNN (figure in README); exact parameter count not checked.

### 3.3 AlphaPeptDeep RT
- See 2.1. Apache-2.0; CNN + biLSTM, 2.8 MB; generic, phospho, digly variants.

### 3.4 Prosit RT (iRT)
- See 2.2. 2019 iRT Apache-2.0 (figshare/DataCite) / CC-BY-4.0 (Koina);
  2020 TMT and 2024/2025 PTM iRT models CC-BY-4.0.

### 3.5 AutoRT, Zhang lab
- Code and committed weights (models/general_base_model/*.h5) under GPL-3.0.
  https://github.com/bzhanglab/AutoRT/blob/master/LICENSE
- Verdict: NOT usable for a permissively licensed engine (copyleft; whether
  GPL obligations attach to weights is legally unsettled, AMBIGUOUS, but that
  uncertainty alone disqualifies it here).

---------------------------------------------------------------------------

## 4. Ion mobility / CCS predictors

### 4.1 IM2Deep, CompOmics
- Code Apache-2.0. https://github.com/compomics/IM2Deep/blob/main/LICENSE
- Weights in repo im2deep/models/TIMS/ (IM2DeepUni.ckpt, IM2DeepMulti.ckpt,
  approx. 10.7 MB each, PyTorch Lightning). Koina copy:
  https://zenodo.org/records/13134482 (apache2.0, TF SavedModel of the
  DeepLC-style CCS model).
- Inputs: sequence, Unimod-named modifications at positions, charge; output CCS
  (single or multi-conformer); calibration recommended.
  https://github.com/compomics/IM2Deep#readme

### 4.2 AlphaPeptDeep CCS
- See 2.1. Apache-2.0; CNN + biLSTM, 2.9 MB; charge input; any modification
  via composition.

### 4.3 Meier et al. 2021 CCS model = DeepCollisionalCrossSection
- These are the same item. Paper code availability: "available on GitHub
  (https://github.com/theislab/DeepCollisionalCrossSection and
  https://github.com/mannlabs/DeepCollisionalCrossSection)".
  https://pmc.ncbi.nlm.nih.gov/articles/PMC7896072/ (read via Europe PMC
  full-text API)
- theislab repo: BSD-3-Clause; pre-trained checkpoint out/checkpoint.zip
  (13.5 MB) committed in the repo (covered by BSD-3, INFERRED by inclusion).
  https://github.com/theislab/DeepCollisionalCrossSection/blob/master/LICENSE
- mannlabs repo: MIT; analysis notebooks/figures, no model.
  https://github.com/mannlabs/DeepCollisionalCrossSection
- Training data: PRIDE PXD019086, PXD010012 (paper data availability).
- Architecture (paper Methods): L x 26 one-hot input (20 AA + ox/ac etc.),
  2-layer bidirectional LSTM, 500 hidden units, last outputs concatenated to a
  256-dim feature vector, charge appended, regression head. TensorFlow 1.13
  (requirements.txt). Inputs: sequence (Oxidation M, N-term acetyl), charge.
- Practical note: TF1 graph checkpoint; conversion to ONNX requires the TF1
  graph (tf2onnx); AlphaPeptDeep CCS and IM2Deep are easier routes.

### 4.4 "DeepCollisionalCrossSection" as a separate model
- No separate model found; see 4.3.

---------------------------------------------------------------------------

## 5. Detectability / charge state

- AlphaPeptDeep charge model (ChargeModelForModAASeq): Apache-2.0, in
  pretrained_models_v3.zip (added 2025-05-01 per release notes). See 2.1.
  alphaDIA exposes it as `predict_charge` (default false).
  https://github.com/MannLabs/alphadia/blob/main/alphadia/constants/default.yaml
- pFly (detectability, flyer classes): weights https://zenodo.org/records/15101723
  licence mit-license (TF SavedModel, 1.1 MB). Model code lives in dlomix
  (src/dlomix/models/detectability.py, MIT). No standalone pfly repo found
  (github.com/wilhelm-lab/pfly returns 404). Trained on ProteomeTools
  (PXD004732, PXD010595, PXD021013) and fine-tuned on PXD024364 (Koina notes).
  https://github.com/wilhelm-lab/koina/blob/main/models/pfly/pfly_2024_fine_tuned/notes.yaml
- DeepDIA detectability: BSD-3 (see 2.8).
- dlomix also has charge-state models (chargestate.py), MIT; no released
  weights checked.

---------------------------------------------------------------------------

## 6. What DIA-NN and alphaDIA use

- alphaDIA: uses peptdeep. requirements.txt pins `peptdeep>=1.4.1`;
  alphadia/libtransform/prediction.py imports
  `peptdeep.pretrained_models.ModelManager`; default.yaml sets
  `peptdeep_model_type: 'generic'` and instrument default Lumos. So alphaDIA's
  in-silico library = AlphaPeptDeep generic MS2/RT/CCS (Apache-2.0).
  https://github.com/MannLabs/alphadia/blob/main/requirements/requirements.txt
  https://github.com/MannLabs/alphadia/blob/main/alphadia/libtransform/prediction.py
  alphaDIA itself is Apache-2.0. https://github.com/MannLabs/alphadia
- DIA-NN: own built-in deep-learning predictors for spectra, RT and IM
  (README "Fine tuning prediction models"; tuned models saved as TorchScript
  `.pt` files with distillation levels d0/d1/d2). Closed: repo LICENSE.md "All
  rights are reserved. Unauthorised copying ... is prohibited." 2.x is split
  into "Enterprise" (paid, via Aptila / Thermo) and "Academia" ("for non-profit
  academic research").
  https://github.com/vdemichev/DiaNN/blob/master/LICENSE.md
  https://github.com/vdemichev/DiaNN#readme
  NOT usable.

---------------------------------------------------------------------------

## 7. Koina: exports and licences

- Koina serves models via NVIDIA Triton; each model directory has a
  config.pbtxt and a `.zenodo` file pointing to the weight archive on Zenodo
  (and a figshare mirror). Formats observed:
  - `pytorch_libtorch` (TorchScript): AlphaPept(Deep) ms2/rt/ccs, Chronologer
  - `pytorch` (Python backend): UniSpec, MultiFrag, Altimeter, 3DMolMS
  - `tensorflow_savedmodel`: all Prosit, DeepLC, IM2Deep, pFly
  - `fil` (XGBoost JSON): MS2PIP
  - `onnxruntime`: only Altimeter_2024_eval_splines (Zenodo 14896508)
  https://github.com/wilhelm-lab/koina/tree/main/models
- So Koina does NOT provide ONNX exports of the predictors in scope. It does
  provide clean, explicitly licensed (Zenodo) TorchScript / SavedModel / JSON
  copies, which are convenient sources for offline ONNX conversion.
- Licences: see per-model tables above. Summary: Prosit family and UniSpec,
  MultiFrag, Altimeter, 3DMolMS = CC-BY-4.0; AlphaPeptDeep, Chronologer,
  DeepLC, IM2Deep, MS2PIP (JSON) and Prosit_2019_intensity = Apache-2.0;
  pFly = MIT.
- Not audited in depth (out of requested scope): Altimeter (Goldfarb lab;
  weights CC-BY-4.0 https://zenodo.org/records/14894501 ; code repo licence not
  checked).

---------------------------------------------------------------------------

## 8. Pure-Rust inference options

### 8.1 tract (Sonos)
- Licence: MIT OR Apache-2.0 (repo LICENSE, LICENSE-APACHE, LICENSE-MIT;
  crates.io tract-onnx 0.23.11 "MIT OR Apache-2.0").
  https://github.com/sonos/tract/blob/main/LICENSE
  https://crates.io/crates/tract-onnx
- ONNX ops: rec.rs registers GRU, LSTM, RNN, Scan; nn registers
  LayerNormalization, Attention, MultiHeadAttention, Gelu, Softmax, etc.
  https://github.com/sonos/tract/blob/main/onnx/src/ops/rec.rs
  https://github.com/sonos/tract/blob/main/onnx/src/ops/nn/mod.rs
  Also reads NNEF and (partially) TensorFlow 1 graphs.
- Maturity: v0.23.11 released 2026-11-27, approx. 5.1M downloads, used in
  production by Sonos; CPU-focused (repo also has metal/cuda/wgpu crates).
- Fit: covers every architecture in this audit (biLSTM, GRU+attention, BERT
  encoder, CNN). Pure Rust, no native deps.

### 8.2 burn + burn-onnx (Tracel)
- Licence: MIT OR Apache-2.0 (crates.io burn 0.23.0-pre.3, burn-onnx
  0.23.0-pre.3). GitHub API shows Apache-2.0 for the burn-onnx repo; crate
  metadata says dual. https://github.com/tracel-ai/burn
  https://crates.io/crates/burn-onnx
- ONNX: burn-onnx generates Rust code at build time; SUPPORTED-ONNX-OPS.md
  lists LSTM, GRU, RNN, Scan, Loop, LayerNormalization, Attention, Gelu, Erf
  as supported (import and export). The book warns "Opset coverage does not
  mean every configuration of an operator is supported."
  https://github.com/tracel-ai/burn-onnx/blob/main/SUPPORTED-ONNX-OPS.md
  https://github.com/tracel-ai/burn/blob/main/burn-book/src/onnx-import.md
- Maturity: 0.22.x stable / 0.23 pre-release; API still changes between minor
  versions. Pure-Rust ndarray CPU backend plus wgpu/CUDA GPU backends.

### 8.3 candle (Hugging Face)
- Licence: MIT OR Apache-2.0 (LICENSE-APACHE + LICENSE-MIT; crates.io
  candle-core 0.11.1). https://github.com/huggingface/candle
- ONNX (candle-onnx eval.rs match arms): includes LSTM and RNN, but NOT GRU
  and NOT LayerNormalization (so Prosit GRU models fail; BERT exported with
  opset >= 17 fails unless LayerNorm is decomposed).
  https://github.com/huggingface/candle/blob/main/candle-onnx/src/eval.rs
- candle-nn provides native LSTM and GRU modules (rnn.rs), embedding,
  layer_norm, attention: models can be re-written natively in Rust and loaded
  from safetensors. https://github.com/huggingface/candle/tree/main/candle-nn/src
- Maturity: widely used for LLM inference (13.6M downloads); ONNX import is a
  secondary feature.

### 8.4 ort (pyke)
- Licence: MIT OR Apache-2.0 (crates.io ort 2.0.0-rc.15). Wraps Microsoft
  ONNX Runtime (MIT, https://github.com/microsoft/onnxruntime).
  https://github.com/pykeio/ort
- NOT pure Rust: needs the native onnxruntime shared/static library (C++).
  Offers alternative pure-Rust backends `ort-tract` and `ort-candle`
  (backends/ dir; README "support for other pure-Rust runtimes").
- Ops: full ONNX Runtime coverage; fastest; GPU execution providers.
- Maturity: very widely used (30.7M downloads) but 2.0 is still a release
  candidate; native lib complicates Windows/macOS/old-x86 portable builds.

---------------------------------------------------------------------------

## 9. Recommendation

Cleanly usable (explicit permissive or CC-BY licence on both code and weights):

- Fragment intensity:
  1. AlphaPeptDeep generic MS2 (Apache-2.0). Best fit: handles arbitrary
     modifications via composition, NCE and 5 instrument classes, timsTOF
     support, and it is exactly what alphaDIA uses, so benchmarks are directly
     comparable. Only caveat: the GitHub-release weights carry no licence of
     their own (Apache-2.0 by inclusion); the Koina Zenodo copy is explicit
     Apache-2.0. Ask MannLabs for a written confirmation before shipping.
  2. Prosit 2020 HCD / 2023 timsTOF / 2025 PTM models (CC-BY-4.0, attribution
     notice required in the distribution). Fixed PTM vocabulary, length <= 30.
  3. MS2PIP XGBoost (CC-BY-4.0; Apache-2.0 JSON copies) as a GPU-free
     fallback; feature code already exists in Rust (ms2rescore-rs, Apache-2.0)
     and trees can be evaluated without any NN runtime.
  - Also usable with caveats: UniSpec (NIST statement + CC-BY-4.0), pDeep3
    (Apache-2.0, superseded, do not vendor its proprietary DLLs), DeepDIA
    (BSD-3, narrow).
- Retention time: AlphaPeptDeep RT (Apache-2.0) as default, consistent with
  the MS2 model; Chronologer (Apache-2.0, small, explicit author-uploaded
  Apache record) and DeepLC (Apache-2.0, any-modification) as alternatives.
  Prosit iRT (Apache-2.0 / CC-BY-4.0) also fine.
- Ion mobility: AlphaPeptDeep CCS (Apache-2.0) or IM2Deep (Apache-2.0,
  any-modification, multi-conformer). Meier et al. biLSTM (BSD-3) is usable but
  stuck in TF1.
- Detectability / charge: AlphaPeptDeep charge (Apache-2.0); pFly (MIT).

Exclude: PredFull (no licence, "Free for academic uses"), AutoRT (GPL-3.0),
DIA-NN predictors (all rights reserved), Chimerys/Inferys (proprietary).

Inference runtime:
- Default: export the PyTorch / TF models to ONNX offline (torch.onnx for
  AlphaPeptDeep, Chronologer, DeepLC, IM2Deep; tf2onnx for Prosit SavedModels)
  and run them with tract. It is MIT/Apache, pure Rust, mature, and its ONNX
  importer registers every op these models need (LSTM, GRU, LayerNormalization,
  Attention). This matches the portable-build requirement (no native libs).
- Optional feature flag: ort for users who want onnxruntime speed or GPU.
- burn-onnx is a credible second pure-Rust option (op list includes all needed
  ops, GPU backends) but is pre-1.0 and changes quickly.
- candle: only if hand-porting models natively (candle-nn has LSTM/GRU);
  its ONNX importer lacks GRU and LayerNormalization.
- Caveats NOT verified here: actual ONNX export of each model and numerical
  parity of tract vs PyTorch outputs. Featurisation (AlphaPeptDeep mod
  composition vectors, Prosit encoding, DeepLC atomic features) must be
  re-implemented in Rust regardless of runtime; do a per-model parity test
  before relying on any of them.

Attribution obligations to carry in the distribution: Apache-2.0 NOTICE /
licence text for AlphaPeptDeep, DeepLC, Chronologer, IM2Deep, MS2PIP code;
CC-BY-4.0 attribution (title, authors, Zenodo DOI, licence link, note of
modification e.g. "converted to ONNX") for every CC-BY weight file; NIST
acknowledgement if UniSpec is used.
