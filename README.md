# crustMASS

Open-source mass spectrometry software in Rust, for proteomics and
metabolomics. Several related projects live here together for now, as they
depend on each other; they may be split into separate repositories later.

## Layout

| Path | What |
| --- | --- |
| `dia/` | `massrust-dia` (binary `massdia`): a library-free DIA proteomics engine. See `dia/DESIGN.md`. |
| `metab/` | `massrust-metab` (binary `massmetab`): untargeted LC-MS/MS metabolomics, starting with feature finding. See `metab/DESIGN.md`. |
| `chemo/` | `massrust-chemo`: SIMCA-like multivariate statistics for any numeric matrix: preprocessing and DESeq2-style VST, PCA, PLS(-DA), OPLS(-DA), O2PLS, multiblock, hierarchical and batch evolution models, with cross-validation, permutation tests, CV-ANOVA, T2/DModX diagnostics; dense, sparse and CUDA backends; `chemo` CLI. Checked against R ropls, DESeq2, OmicsPLS and multiblock. No MS dependencies. See `chemo/DESIGN.md`. |
| `mzdata/` | Git submodule: our fork of [mzdata](https://github.com/mobiusklein/mzdata) ([mahogny/mzdata-fork](https://github.com/mahogny/mzdata-fork)), with native readers for vendor formats (Thermo RAW, Bruker TDF/TSF/BAF, Agilent, Waters, Shimadzu). Kept as its own repository so it can follow upstream. |
| `MS_SOFTWARE_LANDSCAPE.md` | Survey of existing MS software, features and formats. |
| `OPEN_SOURCE_GAPS.md` | Ranked gaps in open-source MS tooling; the priority list for this repository. |
| `PREDICTOR_LICENSES.md` | Licence audit of peptide property predictors and their weights. |

## Building

```
git clone --recurse-submodules git@github.com:henriksson-lab/crustMASS.git
cd crustMASS
cargo build --release
```

The crates form one Cargo workspace (`mzdata` is excluded from it and used by
path).

## Licences

Each crate carries its own licence and notices: `dia/`, `metab/` and `chemo/` are Apache-2.0 (see
their `LICENSE` and `NOTICE`), and `mzdata/` is Apache-2.0 as upstream.
Only OSI-approved licences that allow commercial use are used, for our code
and for the third-party code, models and data we build on.

See `ROADMAP.md` for workstreams and the rules for parallel sessions.
