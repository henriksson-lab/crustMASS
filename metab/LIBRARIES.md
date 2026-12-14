# Spectral libraries for `massmetab search`

No library data is kept in this repository. Libraries are rebuilt from their
public sources with the tools here, under `/husky/temp/metab/libs/` or any
scratch directory.

## Policy

A record is kept only if its licence allows commercial use and derived works:

| Licence | Class | Kept |
|---|---|---|
| CC0, public domain, dl-de/zero-2-0 | public domain | yes |
| CC BY (any version), dl-de/by-2-0 | attribution | yes |
| CC BY-SA (any version) | share-alike | yes, flagged |
| anything with NC | non-commercial | no |
| anything with ND | no-derivatives | no |
| missing or unrecognised | unclear | no |

The classification is `library::classify_licence`. Each kept spectrum keeps
its `License` and `Authors` fields in the curated MSP, so attribution
travels with it. Share-alike: a library built from CC BY-SA records,
and data derived from it, must be shared under CC BY-SA. Commercial use is
allowed. Filter on the `License` field if a library without share-alike
records is needed.

Spectra are also required to be MS2 (`MS_TYPE MS2`), with a precursor m/z
and a known ion mode (polarity), and to have peaks.

GNPS and MoNA exports can be read as MSP (`Library::open`, including
`license=` inside MoNA `Comments`). They mix licences per spectrum, so
the same policy applies per record. Only MassBank is curated so far.

## Rebuilding the MassBank library

```sh
mkdir -p /husky/temp/metab/libs && cd /husky/temp/metab/libs
# latest release tag: https://api.github.com/repos/MassBank/MassBank-data/releases/latest
curl -sL -o MassBank-data-2026.11.tar.gz \
  https://api.github.com/repos/MassBank/MassBank-data/tarball/2026.11
tar xzOf MassBank-data-2026.11.tar.gz --wildcards '*/MSBNK-*.txt' |
  cargo run --release -p massrust-metab --example curate_massbank -- \
    - massbank-2026.11-curated.msp CURATION.md "MassBank-data release 2026.11"
```

The example reads concatenated records from stdin (`-`), which is faster
than unpacking 145,000 small files, or an unpacked release directory. It
writes the curated MSP and `CURATION.md`, a report with counts by licence,
MS level, drop reason, polarity, instrument type, precursor type and
contributor.

MassBank-data 2026.11 (2026-12-14): 144,947 records. Kept: 94,774 MS2
spectra (65,169 positive and 26,022 negative after cleaning), 8,358
compounds by first InChIKey block. 19,738 of these are CC BY-SA. Dropped:
42,061 for NC licences, 5,335 for not being MS2, 2,777 for having no
precursor m/z.

## Searching

```sh
massmetab search run.raw --library massbank-2026.11-curated.msp --out hits.tsv
```

The default is identity search: precursor within `--ppm`, entropy
similarity at least 0.5, top 3 hits per feature, and library polarity equal
to the run's. Open, neutral-loss and hybrid modes (`--mode`) search without
the precursor restriction, for analogues. The speed test is
`cargo run --release --example search_bench -- <library.msp> [step]`.
