"""Precursor and protein matrices from a DIA-NN report, in the layout of
massdia quant, for tools/ratio_eval.py.
usage: diann_to_matrix.py <report.parquet|tsv> <run A> <run B> <out prefix>
Filters: Q.Value <= 0.01, PG.Q.Value <= 0.01 (protein matrix also
Lib.PG.Q.Value / Global.PG.Q.Value <= 0.01 when present)."""
import sys, pandas as pd
src, a, b, out = sys.argv[1:5]
d = pd.read_parquet(src) if src.endswith(".parquet") else pd.read_csv(src, sep="\t")
d = d[d.Run.isin([a, b]) & (d["Q.Value"] <= 0.01)]
prot = d["Protein.Names"] if "Protein.Names" in d.columns else d["Protein.Group"]
d = d.assign(proteins=prot.astype(str))
p = d.pivot_table(index=["Precursor.Id", "proteins"], columns="Run", values="Precursor.Quantity", aggfunc="max").reset_index()
p = p.rename(columns={a: "A", b: "B"})
p.to_csv(out + ".precursors.tsv", sep="\t", index=False, na_rep="NA")
g = d[d["PG.Q.Value"] <= 0.01]
for c in ("Lib.PG.Q.Value", "Global.PG.Q.Value"):
    if c in g.columns: g = g[g[c] <= 0.01]
q = g.pivot_table(index="proteins", columns="Run", values="PG.MaxLFQ", aggfunc="max").reset_index().rename(columns={a: "A", b: "B"})
q.to_csv(out + ".proteins.tsv", sep="\t", index=False, na_rep="NA")
print(len(p), "precursors,", len(q), "protein groups")
