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

GNPS and MoNA mix licences per library or per spectrum, so the same
policy applies per record; how their licences are determined is below
("Rebuilding the combined open library").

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

## Rebuilding the combined open library (MassBank + GNPS + MoNA)

`examples/curate_open.rs` merges the curated MassBank MSP with the
commercially usable parts of GNPS and MoNA and drops cross-source
duplicates. Inputs are the JSON exports (the MSP exports lack the library
membership, GNPS library class and MoNA licence fields); they are read
with the small streaming JSON reader in `src/json.rs`.

```sh
cd /husky/temp/metab/libs
# GNPS: one JSON file per directly contributed library ("GNPS" type in the
# list on https://external.gnps2.org/gnpslibrary); IMPORT, propagated and
# aggregated libraries are not downloaded. 66 files, 3.3 GB.
mkdir -p gnps/json && cd gnps
curl -s https://external.gnps2.org/gnpslibrary | python3 -I -c "
import re,json,sys
s=sys.stdin.read()
for x in json.loads(re.search(r'library_list : (\[.*?\]),\n',s).group(1)):
    x['type']=='GNPS' and print(x['libraryname'])" > gnps_type_libs.txt
while read l; do curl -s -o json/$l.json https://external.gnps2.org/gnpslibrary/$l.json; sleep 1; done < gnps_type_libs.txt
cd ..
# (GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB.json returned 404 in 2026-12; a
# file that is not JSON stops curate_open, so delete such files.)
# MoNA: the "LC-MS/MS Spectra" JSON export. The predefined exports and their
# download ids are listed at https://mona.fiehnlab.ucdavis.edu/rest/downloads/predefined
# (label "LC-MS Spectra - LC-MS/MS Spectra", jsonExport.id); 3.2 GB zipped,
# 22.7 GB unzipped.
mkdir -p mona
curl -s -o mona/MoNA-export-LC-MS-MS_Spectra-json.zip \
  https://mona.fiehnlab.ucdavis.edu/rest/downloads/retrieve/<jsonExport.id>
unzip -p mona/MoNA-export-LC-MS-MS_Spectra-json.zip |
  cargo run --release -p massrust-metab --example curate_open -- \
    massbank-2026.11-curated.msp gnps/json - open-2026.12-curated.msp \
    CURATION-open.md "input versions"
```

The run takes about 6-8 minutes and 13 GB of memory. It writes the MSP
(with `Source:` massbank/gnps/mona and `Library:` sub-library fields next
to `License` and `Authors`), `CURATION-open.md`, and
`open-2026.12-curated.entact-suspects.txt` (see below).

### Licences

- MassBank: the record's `LICENSE`, curated as above.
- GNPS records carry no licence field. The GNPS documentation
  (ccms-ucsd.github.io/GNPSDocumentation, "License" section of the library
  pages) states: "All GNPS Reference spectra contributed directly to GNPS by
  default will have the CC0 license. Third party libraries imported may not
  conform to the CC BY license and should be verified by users." So the
  libraries of type GNPS are taken as CC0 1.0. Not taken: IMPORT libraries
  (BMDMS-NP, MASSBANK, MASSBANKEU, MONA, RESPECT, HMDB, CASMI, SUMNER,
  BIRMINGHAM-UHPLC-MS-POS/NEG), GNPS-PROPOGATED libraries (including the
  multiplex synthesis libraries), GNPS-NIST14-MATCHES (annotations
  transferred from the commercial NIST14 library), and two libraries of
  computed rather than reference annotations: DEREPLICATOR_IDENTIFIED_LIBRARY
  and GNPS-N-ACYL-LIPIDS-MASSQL. Spectra of GNPS library class other than 1-3
  (gold, silver, bronze) are dropped. The list is `GNPS_EXCLUDED` in the
  example. Checked individually, with no other terms found: MMV_POSITIVE/
  NEGATIVE (deposited by Sirenas), IQAMDB (Sci. Data 2022,
  doi:10.1038/s41597-022-01345-y; spectra deposited to GNPS and MassIVE
  MSV000088909, no other licence stated).
- MoNA: the record's `license` metadata when present (MassBank-imported
  records, MetaboBASE CC BY-NC-SA, some user uploads). Otherwise the MoNA
  default: "The content of the MoNA database is licensed under CC BY 4.0 by
  default. [...] Once your data are submitted our default license will
  apply." (mona.fiehnlab.ucdavis.edu/documentation/license). That default is
  applied only to libraries submitted by their producers; the report lists
  every library and submitter it was applied to. Re-hosted third-party
  libraries are dropped: HMDB (non-commercial terms), ReSpect (copyright
  RIKEN, no licence), BMDMS-NP (re-uploaded by a third party), and the
  MassBank and GNPS copies (taken from their origin instead). A record with
  a copyright statement but no licence is dropped. In-silico spectra are
  dropped. Enveda-180 (1.16 million spectra, submitted by Enveda) is also
  published by Enveda as CC BY 4.0 (zenodo.org/records/20436851).

MoNA's `precursor m/z` is wrong for some Enveda-180 adducts ([M+FA-H]-,
[M+Cl]-; 82 of 3,000 sampled records), while `pepmass` agrees with the
exact mass and adduct. When both are present and differ by more than
0.01, `pepmass` is used.

### Duplicates

Each source is taken from its origin, so MoNA's MassBank and GNPS copies
are not read, and a later record is dropped when its accession (GNPS
`CCMSLIB...`, MassBank accession without the `MSBNK-<contributor>-` prefix,
also via MoNA's `accession` metadata) was already seen in another source.
Remaining cross-source duplicates are found by spectrum: same first
InChIKey block and polarity, precursor within 0.005, cosine > 0.99 with
peaks matched within 0.005 Da, and at least 90 % of the peaks matched.
MassBank is kept over GNPS over MoNA. Records without an InChIKey are kept
but are not compared.

### Counts (2026-12-14)

Inputs: MassBank-data 2026.11 (curated, above); GNPS per-library JSON from
external.gnps2.org (files dated 2026-11-26); MoNA LC-MS/MS JSON export
dated 2026-12-10.

| source | read | pass policy | after dedup | compounds | without InChIKey |
|---|---:|---:|---:|---:|---:|
| MassBank | 94,774 | 94,774 | 94,774 | 8,358 | 948 |
| GNPS | 581,726 | 572,386 | 572,244 | 60,558 | 53,207 |
| MoNA | 1,317,266 | 1,238,897 | 1,238,372 | 188,899 | 5,344 |
| combined | | | 1,905,390 | 247,625 | 59,499 |

Compounds are first InChIKey blocks. Duplicates removed: 667 by spectrum
(298 MoNA of GNPS, 227 MoNA of MassBank, 142 GNPS of MassBank), none by
accession once the MoNA re-hosts are excluded. Dropped from GNPS: 5,763
NIST14 matches, 3,063 MassQL, 379 Dereplicator, 56 by library class, 79
without precursor or peaks. Dropped from MoNA: 51,998 MassBank and 19,375
GNPS copies, 2,748 HMDB, 2,442 ReSpect, 928 non-commercial, 877 without
polarity, MS2 level or precursor, 1 copyright-only. By licence class: GNPS
572,244 public domain; MoNA 1,238,372 attribution; MassBank as above. By
polarity: 1,399,089 positive, 506,301 negative.

Most of MoNA is Enveda-180 (1,158,239 kept: pooled timsTOF spectra of
Enamine compounds, many [2M+X] adducts). Most of GNPS is MSnLib (357,420).
53,207 GNPS spectra have no structure, mostly PNNL lipids (46,722, named
by LIQUID annotation in samples) and GNPS-LIBRARY (3,807).

### ENTACT benchmark overlap

MSV000091754 (ENTACT mixtures, LCSB, University of Luxembourg) has
reference spectra in MassBank. The predicate for records to exclude from a
benchmark on it is: accession starting `MSBNK-LCSB-`, or library, authors,
submitter or name containing `LCSB`, `Luxembourg` or `ENTACT`
(case-insensitive; `entact_suspect` in the example). In the 2026-12
build this matches 5,582 records, all MassBank `MSBNK-LCSB-` (authors
Elapavalore, Kondic, Singh, Schymanski); no GNPS or MoNA record matches.
The ids are written to `<out>.entact-suspects.txt`.

Identity search of `20200303_ENTACT_RP_mix499_pos_CE30.mzML` (1,818
features, 925 with MS2; default parameters, naive decoys), features with a
library hit (similarity >= 0.5, all at q <= 0.05):

| library | spectra | hits | without LCSB records |
|---|---:|---:|---:|
| MassBank 2026.11 curated | 94,774 | 86 | 75 |
| combined open library | 1,905,390 | 100 | 95 |

Without LCSB records the 95 top hits are 55 MassBank, 30 GNPS and 10
MoNA. The combined library takes 98 s to read as MSP, 58 s to index (one
polarity) and about 15 GB of memory, against 3.5 s and 0.4 GB for MassBank
alone.

## Searching

```sh
# once per library (and per decoy method): a precursor-sorted library file
massmetab index open-2026.12-curated.msp -o open-2026.12-curated.mslib
# then
massmetab search run1.raw run2.raw ... --library open-2026.12-curated.mslib --out hits.tsv
```

The default is identity search: precursor within `--ppm`, entropy
similarity at least 0.5, top 3 hits per feature, and library polarity equal
to the run's. Open, neutral-loss and hybrid modes (`--mode`) search without
the precursor restriction, for analogues.

### The library file (`src/speclib.rs`)

Identity search compares a query only with the library spectra whose
precursor is within a few ppm: in the combined library a median of 177
positive-mode spectra (90th percentile 599) for a query at a library mass,
and 13 on average at a random mass. So it needs no fragment index.
`massmetab index` writes the spectra sorted by precursor m/z, already
cleaned and entropy-weighted, with one decoy each (naive by default), and
the metadata reported with hits. `search` memory-maps the file, finds the
precursor window by binary search and merges each candidate with the
query. Only the pages of the candidates are read. Scores, decoys and
q-values are identical to the Flash index path (unit tests; the
20-run ENTACT output is byte-identical).

The file records the cleaning, weighting, decoy method and seed it was
built with, and `search` refuses parameters that disagree. Use another
`index` run for, say, `--decoys spectrum`. Tolerances, minimum similarity
and the number of hits are search-time choices. An MSP given to `search`
is prepared in memory the same way on each run. For open, neutral-loss and
hybrid search a Flash index is built from the file when needed.

| library | MSP | `.mslib` | `index` | ready for search: MSP | ready: `.mslib` | memory: MSP | memory: `.mslib` |
|---|---:|---:|---:|---:|---:|---:|---:|
| MassBank 2026.11 | 82 MB | 45 MB | 2 s | 2.3 s | 0.001 s | 0.4 GB | 0.4 GB |
| combined open 2026.12 | 8.0 GB | 1.2 GB | 98 s (16 GB) | about 90 s | 0.001 s | about 15 GB | 0.6 GB |

Memory is the peak RSS of `search` over the 20 ENTACT runs, mostly
feature finding; the mapped library pages are shared between processes.
The MSP reader parses in parallel: blank-line-separated chunks of the
memory-mapped file. Before the library file, the combined MSP took 98 s
to read and 58 s to index per polarity.

Subsets, at `index` or `search` time (the latter applies them to the
file's entries; a target's decoy goes with it):

- `--source massbank,gnps,mona`;
- `--only-library <names>` / `--exclude-library <names>` (GNPS or MoNA
  sub-library, e.g. `--exclude-library Enveda-180`, which removes
  1.16 million timsTOF spectra of screening compounds);
- `--no-share-alike` (drop CC BY-SA records).

The search speed test is
`cargo run --release --example search_bench -- <library.msp> [step]`.
