"""Entrapment estimate of the false discovery proportion of a massdia
search against a library with ENTRAP_ proteins (tools/make_entrapment.py).
The combined estimator (Wen et al., Nat Methods 2025):
FDP = N_e (1 + 1/r) / (N_t + N_e), r = entrapment / target library size;
also the lower bound N_e / (N_t + N_e).
usage: entrapment.py <massdia.tsv> [r]
Give r (the entrapment / target ratio of the original library) for a
search with a refined library, whose own ratio reflects selection."""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1], sep="\t", usecols=["decoy", "proteins", "q"])
d = d[d.decoy == 0]
prots = d.proteins.str.split(";")
ent = prots.map(lambda p: all(x.startswith("ENTRAP_") for x in p))
real = prots.map(lambda p: not any(x.startswith("ENTRAP_") for x in p))
r = float(sys.argv[2]) if len(sys.argv) > 2 else ent.sum() / real.sum()
print(f"scored: {real.sum()} real, {ent.sum()} entrapment (r = {r:.3f}), {(~ent & ~real).sum()} shared")
for q in (0.001, 0.005, 0.01, 0.02, 0.05):
    m = d.q <= q
    nt, ne = (m & real).sum(), (m & ent).sum()
    if nt + ne == 0: continue
    print(f"q <= {q}: {nt} real, {ne} entrapment; FDP combined {ne * (1 + 1 / r) / (nt + ne):.4f}, lower bound {ne / (nt + ne):.4f}")
