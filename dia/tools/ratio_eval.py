"""Quantification accuracy on a human/yeast/E. coli mixture, in the manner
of ProteoBench: log2 fold change between two conditions per species,
against the expected values, from massdia quant output.
usage: ratio_eval.py <prefix.precursors.tsv|prefix.proteins.tsv> <column A> <column B>
Expected log2(A/B) for the LFQbench design A = 65/30/5, B = 65/15/20 (w/w):
human 0, yeast 1, E. coli -2. Entries mapping to more than one species are
left out."""
import sys, numpy as np, pandas as pd
EXPECTED = {"HUMAN": 0.0, "YEAST": 1.0, "ECOLI": -2.0}
d = pd.read_csv(sys.argv[1], sep="\t", na_values=["NA"])
a, b = sys.argv[2], sys.argv[3]
def species(p):
    s = {sp for x in str(p).split(";") for sp in EXPECTED if x.endswith("_" + sp)}
    return s.pop() if len(s) == 1 else None
d["species"] = d.proteins.map(species)
if "q" in d.columns:
    d = d[d.q <= 0.01]
both = d.dropna(subset=[a, b, "species"])
both = both[(both[a] > 0) & (both[b] > 0)]
lfc = np.log2(both[a] / both[b])
# ProteoBench centers on the human (unchanged) median
lfc = lfc - lfc[both.species == "HUMAN"].median()
print(f"{len(d)} entries, {len(both)} quantified in both with one species")
tot = []
for sp, e in EXPECTED.items():
    v = lfc[both.species == sp]
    if len(v) == 0: continue
    eps = (v - e).abs()
    tot.append(eps)
    print(f"{sp:6s} n={len(v):6d} median log2FC {v.median():+.3f} (expected {e:+.1f}); mean |error| {eps.mean():.3f}, median |error| {eps.median():.3f}")
allerr = pd.concat(tot)
print(f"all    mean |error| {allerr.mean():.3f}, median |error| {allerr.median():.3f}")
