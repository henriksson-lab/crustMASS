"""Build standards.tsv for MetaboLights MTBLS733 (benchmark standard mixtures).

MTBLS733 (Li et al. 2018, Anal Chim Acta 1029:50) is a Q Exactive HF,
positive ESI, MS1-only run of two standard mixtures SA and SB (5 injections
each). 970 compounds are at equal concentration (100 nM) in both, 130 at
SB:SA ratios 1/16, 1/4, 1/2, 2, 4, 16. The study's MAF lists the 836
benchmark features found by targeted analysis: formula, m/z, RT (minutes) and
the SB:SA ratio, but no compound names. The MAF labels every ion "[M-H]+";
the m/z values are [M+H]+, except 9 [M+Na]+ and 12 heavy-halogen compounds
listed at their most abundant isotopologue (one 81Br or 37Cl, "M+2"). This
script assigns the ion from the MAF m/z; `mz` is always the monoisotopic m/z
of that ion and `maf_isotope` flags the M+2 rows.

usage: python mtbls733_standards.py <m_MTBLS733_mass_spectrometry_v2_maf.tsv> <out.tsv>
"""
import csv
import re
import sys

PROTON = 1.007276467
MONO = {
    "C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956,
    "S": 31.97207100, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268,
    "Br": 78.9183371, "I": 126.904473, "Si": 27.9769265325, "Na": 22.9897692809,
    "K": 38.96370668,
}
NA = 22.9897692809 - 0.00054857990946
BR81 = 80.9162906 - 78.9183371
CL37 = 36.96590259 - 34.96885268
SOURCE = "MetaboLights MTBLS733 MAF m_MTBLS733_mass_spectrometry_v2_maf.tsv (Li et al. 2018 Anal Chim Acta 1029:50)"


def mono_mass(formula):
    m = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        m += MONO[el] * (int(n) if n else 1)
    return m


def main(maf, out):
    rows = list(csv.DictReader(open(maf, encoding="utf-8"), delimiter="\t"))
    cols = ["name", "formula", "ion", "charge", "mz", "rt_s", "maf_mz", "maf_isotope", "maf_ppm",
            "group", "sb_over_sa", "conc_SA_nM", "conc_SB_nM", "maf_fold_change", "source"]
    bad = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for i, r in enumerate(rows, 1):
            formula = r["chemical_formula"].strip()
            m = mono_mass(formula)
            maf_mz = float(r["mass_to_charge"])
            cands = [("[M+H]+", m + PROTON, "M", m + PROTON), ("[M+Na]+", m + NA, "M", m + NA)]
            if "Br" in formula:
                cands.append(("[M+H]+", m + PROTON, "M+2 (81Br)", m + PROTON + BR81))
            if "Cl" in formula:
                cands.append(("[M+H]+", m + PROTON, "M+2 (37Cl)", m + PROTON + CL37))
            ion, mz, iso, ref = min(cands, key=lambda c: abs(c[3] - maf_mz))
            ppm = (maf_mz - ref) / ref * 1e6
            if abs(ppm) > 5:
                bad += 1
            num, den = r["Compound concentration ratio"].split("\\")
            ratio = float(num) / float(den)
            matrix = ratio == 1.0
            # Absolute concentration is published only for the matrix group.
            sa = "100" if matrix else ""
            sb = "100" if matrix else ""
            w.writerow([
                f"MTBLS733_{i:03d}_{formula}", formula, ion, 1, f"{mz:.5f}",
                f"{float(r['retention_time']) * 60:.1f}", f"{maf_mz:.4f}", iso, f"{ppm:.2f}",
                "matrix" if matrix else "differential", f"{ratio:g}", sa, sb,
                r["Fold change"], SOURCE,
            ])
    print(f"{len(rows)} standards written to {out}; {bad} with MAF m/z more than 5 ppm from the assigned ion",
          file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
