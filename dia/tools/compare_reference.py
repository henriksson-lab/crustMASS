"""Compare a massdia precursor table with DIA-NN and alphaDIA results.
usage: compare_reference.py <massdia.tsv> <run name> [--diann report.parquet] [--alphadia precursors.parquet]
Precursors are keyed as (modified sequence in massdia notation, charge).
Only reference precursors that massdia scored (present in its library and
in a window) count as "reachable"."""
import argparse, re
import pandas as pd

UNIMOD = {"4": "Carbamidomethyl", "35": "Oxidation", "1": "Acetyl"}

def diann_key(mod_seq):
    out, nterm = "", []
    s = mod_seq
    m = re.match(r"^\(UniMod:(\d+)\)", s)
    if m:
        nterm.append(UNIMOD.get(m.group(1), "UniMod:" + m.group(1))); s = s[m.end():]
    for aa, mod in re.findall(r"([A-Z])(?:\(UniMod:(\d+)\))?", s):
        out += aa + (f"[{UNIMOD.get(mod, 'UniMod:' + mod)}]" if mod else "")
    return "".join(f"[{n}]-" for n in nterm) + out

def alphadia_key(seq, mods, sites):
    mods = [m for m in str(mods).split(";") if m and m != "nan"]
    sites = [int(x) for x in str(sites).split(";") if x and x != "nan"]
    at = {}; nterm = []
    for m, st in zip(mods, sites):
        name = m.split("@")[0]
        if st == 0: nterm.append(name)
        else: at.setdefault(st, []).append(name)
    return "".join(f"[{n}]-" for n in nterm) + "".join(a + "".join(f"[{n}]" for n in at.get(i + 1, [])) for i, a in enumerate(seq))

ap = argparse.ArgumentParser()
ap.add_argument("ours"); ap.add_argument("run")
ap.add_argument("--diann"); ap.add_argument("--alphadia"); ap.add_argument("--fdr", type=float, default=0.01)
a = ap.parse_args()
ours = pd.read_csv(a.ours, sep="\t")
scored = set(zip(ours.modified_sequence, ours.charge))
mine = ours[(ours.decoy == 0) & (ours.q <= a.fdr)]
mine_keys = set(zip(mine.modified_sequence, mine.charge))
print(f"massdia: {len(scored)} scored, {len(mine_keys)} targets at q <= {a.fdr}")
refs = {}
if a.diann:
    cols = ["Run", "Q.Value", "Modified.Sequence", "Precursor.Charge", "RT"]
    if a.diann.endswith(".parquet"):
        d = pd.read_parquet(a.diann)
    else:
        d = pd.read_csv(a.diann, sep="\t", usecols=lambda c: c in cols + ["Decoy"])
    d = d[(d.Run == a.run) & (d["Q.Value"] <= a.fdr) & (d.get("Decoy", 0) == 0)]
    refs["DIA-NN"] = (set(zip(d["Modified.Sequence"].map(diann_key), d["Precursor.Charge"])), d.set_index(d["Modified.Sequence"].map(diann_key) + "/" + d["Precursor.Charge"].astype(str))["RT"])
if a.alphadia:
    d = pd.read_parquet(a.alphadia)
    d = d[(d["raw.name"] == a.run) & (d["precursor.qval"] <= a.fdr) & (d["precursor.decoy"] == 0)]
    keys = [alphadia_key(s, m, t) for s, m, t in zip(d["precursor.sequence"], d["precursor.mods"], d["precursor.mod_sites"])]
    refs["alphaDIA"] = (set(zip(keys, d["precursor.charge"])), pd.Series(d["precursor.rt.observed"].values, index=[k + "/" + str(c) for k, c in zip(keys, d["precursor.charge"])]))
for name, (ref, rts) in refs.items():
    reach = ref & scored
    both = reach & mine_keys
    print(f"{name}: {len(ref)} at q <= {a.fdr}; reachable {len(reach)}; massdia finds {len(both)} of them; massdia-only {len(mine_keys - ref)}")
    # retention time agreement on shared identifications (reference RT in minutes for DIA-NN)
    o = mine.set_index(mine.modified_sequence + "/" + mine.charge.astype(str))["rt"]
    shared = [k + "/" + str(c) for k, c in both]
    if shared:
        r = rts[~rts.index.duplicated()]
        diff = (o.loc[shared] - r.loc[shared] * (60.0 if name == "DIA-NN" else 1.0)).abs()
        print(f"  |rt difference| on shared: median {diff.median():.1f} s, 90% {diff.quantile(0.9):.1f} s")
if len(refs) == 2:
    (n1, (r1, _)), (n2, (r2, _)) = refs.items()
    print(f"DIA-NN and alphaDIA share {len(r1 & r2)}; reachable shared {len(r1 & r2 & scored)}; reachable union {len((r1 | r2) & scored)}")
    print(f"massdia targets in neither reference: {len(mine_keys - r1 - r2)} of {len(mine_keys)}")
