"""Where do DIA-NN identifications that massdia scores but does not pass
come from? Splits them by whether massdia's best candidate is at DIA-NN's
retention time, and prints feature medians against shared identifications
and decoys.
usage: miss_analysis.py <massdia.tsv> <run name> <diann report.parquet>"""
import sys, importlib.util, pandas as pd, numpy as np
spec = importlib.util.spec_from_file_location("cr", __file__.replace("miss_analysis.py", "compare_reference.py"))
src = open(spec.origin).read().split("ap = argparse")[0]
ns = {}; exec(src, ns); diann_key = ns["diann_key"]
ours = pd.read_csv(sys.argv[1], sep="\t")
d = pd.read_parquet(sys.argv[3], columns=["Run", "Q.Value", "Modified.Sequence", "Precursor.Charge", "RT"])
d = d[(d.Run == sys.argv[2]) & (d["Q.Value"] <= 0.01)]
ref = pd.Series(d.RT.values * 60, index=d["Modified.Sequence"].map(diann_key) + "/" + d["Precursor.Charge"].astype(str))
ref = ref[~ref.index.duplicated()]
ours["key"] = ours.modified_sequence + "/" + ours.charge.astype(str)
t = ours[ours.decoy == 0].set_index("key")
inref = t.index.isin(ref.index)
t = t[inref].copy(); t["ref_rt"] = ref.loc[t.index].values
t["peak_ok"] = (t.rt - t.ref_rt).abs() < 5
groups = {
    "shared": t[t.q <= 0.01],
    "missed, right peak": t[(t.q > 0.01) & t.peak_ok],
    "missed, wrong peak": t[(t.q > 0.01) & ~t.peak_ok],
    "decoys": ours[ours.decoy == 1],
}
for k, g in groups.items():
    print(f"{k}: {len(g)}")
feats = [c for c in ours.columns[ours.columns.get_loc("quantity") + 1:] if c != "key"]
rows = {k: g[feats].median() for k, g in groups.items()}
print(pd.DataFrame(rows).round(3).to_string())
