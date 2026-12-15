#!/usr/bin/env python3
"""Normalise open structure databases to candidate TSVs for
`structure_model.py candidates` (STRUCTURE.md).

Usage: candidate_sources.py BASE pubchemlite|chebi|coconut ...

Reads under BASE (downloads are not done here; see STRUCTURE.md for URLs):
  pubchemlite/PubChemLite_exposomics_*.csv   (CC BY 4.0, Zenodo 10.5281/zenodo.5995885)
  chebi/{compounds,chemical_data,structures}.tsv.gz   (CC BY 4.0, flat files)
  coconut/coconut_csv_lite-*.csv   (CC0)
Writes BASE/<source>.tsv with columns id, name, inchikey, smiles, formula,
source, pubmed_count, patent_count, annotation_count (the counts from
PubChemLite only, blank elsewhere). Rows without SMILES are dropped; an
InChIKey that is missing or malformed is computed by RDKit, and rows where
that fails (generic R-group structures) are dropped. ChEBI: the default
structure of every compound that is not deprecated (status 7).
"""

import csv
import glob
import gzip
import re
import sys
from collections import Counter

csv.field_size_limit(1 << 30)
IKRE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_chem = None


def inchikey(smiles):
    global _chem
    if _chem is None:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        _chem = Chem
    m = _chem.MolFromSmiles(smiles)
    return _chem.MolToInchiKey(m) if m is not None else ""


def clean(s):
    return (s or "").replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()


def latest(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no file matches {pattern}")
    return files[-1]


def pubchemlite(base):
    with open(latest(f"{base}/pubchemlite/PubChemLite_exposomics_*.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            yield ("CID" + r["Identifier"], r["CompoundName"] or r["Synonym"], r["InChIKey"], r["SMILES"],
                   r["MolecularFormula"], r["PubMed_Count"], r["Patent_Count"], r["AnnoTypeCount"])


def coconut(base):
    with open(latest(f"{base}/coconut/coconut_csv_lite-*.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            yield (r["identifier"], r["name"] or r["iupac_name"], r["standard_inchi_key"], r["canonical_smiles"],
                   r["molecular_formula"], "", "", "")


def chebi(base):
    d = f"{base}/chebi"
    comp = {}
    with gzip.open(f"{d}/compounds.tsv.gz", "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["status_id"] != "7":
                comp[r["id"]] = (r["chebi_accession"], r["name"])
    formula = {}
    with gzip.open(f"{d}/chemical_data.tsv.gz", "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            formula.setdefault(r["compound_id"], r["formula"])
    with gzip.open(f"{d}/structures.tsv.gz", "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["default_structure"].lower() not in ("true", "t"):
                continue
            c = comp.get(r["compound_id"])
            if c is not None:
                yield c[0], c[1], r["standard_inchi_key"], r["smiles"], formula.get(r["compound_id"], ""), "", "", ""


def write(base, name, rows):
    st = Counter()
    with open(f"{base}/{name}.tsv", "w", encoding="utf-8") as out:
        out.write("id\tname\tinchikey\tsmiles\tformula\tsource\tpubmed_count\tpatent_count\tannotation_count\n")
        for id_, nm, ik, smi, form, pm, pa, an in rows:
            st["read"] += 1
            smi, ik = clean(smi), clean(ik)
            if not smi:
                st["no SMILES"] += 1
                continue
            if not IKRE.match(ik):
                ik = inchikey(smi)
                st["InChIKey computed"] += 1
                if not IKRE.match(ik or ""):
                    st["InChIKey failed"] += 1
                    continue
            out.write("\t".join([clean(id_), clean(nm), ik, smi, clean(form), name, pm, pa, an]) + "\n")
            st["written"] += 1
    print(name, dict(st), file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    readers = {"pubchemlite": pubchemlite, "chebi": chebi, "coconut": coconut}
    for which in sys.argv[2:]:
        write(sys.argv[1], which, readers[which](sys.argv[1]))
