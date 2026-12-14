"""Export AlphaPeptDeep generic MS2/RT/CCS models to ONNX, plus the mod
feature table and reference predictions for validating the Rust port.
usage: export_peptdeep.py <pretrained_models_v3.zip> <outdir>"""
import io, json, sys, zipfile
import numpy as np, pandas as pd, torch
from peptdeep.model.ms2 import pDeepModel
from peptdeep.model.rt import AlphaRTModel
from peptdeep.model.ccs import AlphaCCSModel
from peptdeep.model.featurize import get_batch_aa_indices, get_batch_mod_feature, parse_instrument_indices
from peptdeep.settings import MOD_TO_FEATURE, model_const

zpath, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zpath)

def load(iface, name):
    sd = torch.load(io.BytesIO(z.read(name)), map_location="cpu", weights_only=True)
    missing, unexpected = iface.model.load_state_dict(sd, strict=False)
    print(name, "missing", missing, "unexpected", unexpected)
    iface.model.eval()
    return iface

ms2 = load(pDeepModel(mask_modloss=True, device="cpu"), "generic/ms2.pth")
rt = load(AlphaRTModel(device="cpu"), "generic/rt.pth")
ccs = load(AlphaCCSModel(device="cpu"), "generic/ccs.pth")
print("ms2 frag types", ms2.charged_frag_types, type(ms2.model).__name__, type(rt.model).__name__, type(ccs.model).__name__)

class MS2(torch.nn.Module):
    """raw charge and NCE in; factors applied inside"""
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, aa, mod_x, charge, nce, inst):
        return s.m(aa, mod_x, charge * 0.1, nce * 0.01, inst)
class RT(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, aa, mod_x): return s.m(aa, mod_x)
class CCS(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, aa, mod_x, charge): return s.m(aa, mod_x, charge * 0.1)

seqs = ["PEPTIDEKAAAR"] * 2
df = pd.DataFrame({"sequence": seqs, "mods": ["", "Oxidation@M"], "mod_sites": ["", ""], "nAA": [12, 12]})
aa = torch.tensor(get_batch_aa_indices(df.sequence.values.astype("U")), dtype=torch.long)
mx = torch.tensor(get_batch_mod_feature(df.assign(mods=["", ""])), dtype=torch.float32)
ch = torch.tensor([[2.0], [3.0]]); nce = torch.tensor([[25.0], [30.0]]); inst = torch.tensor([0, 0], dtype=torch.long)
dyn = {"aa": {0: "batch", 1: "len"}, "mod_x": {0: "batch", 1: "len"}, "charge": {0: "batch"}, "nce": {0: "batch"}, "inst": {0: "batch"}}
def export(mod, args, names, fname, outdyn):
    torch.onnx.export(mod, args, f"{out}/{fname}", input_names=names, output_names=["out"],
                      dynamic_axes={**{k: v for k, v in dyn.items() if k in names}, "out": outdyn}, opset_version=17, dynamo=False)
export(MS2(ms2.model), (aa, mx, ch, nce, inst), ["aa", "mod_x", "charge", "nce", "inst"], "ms2.onnx", {0: "batch", 1: "len"})
export(RT(rt.model), (aa, mx), ["aa", "mod_x"], "rt.onnx", {0: "batch"})
export(CCS(ccs.model), (aa, mx, ch), ["aa", "mod_x", "charge"], "ccs.onnx", {0: "batch"})

# mod features for the modifications the engine knows
names = ["Carbamidomethyl@C", "Oxidation@M", "Acetyl@Protein_N-term", "Acetyl@Any_N-term", "Phospho@S", "Phospho@T", "Phospho@Y",
         "Deamidated@N", "Deamidated@Q", "Gln->pyro-Glu@Q^Any_N-term", "GlyGly@K", "Carbamyl@Any_N-term"]
feat = {n: [float(x) for x in MOD_TO_FEATURE[n]] for n in names if n in MOD_TO_FEATURE}
json.dump({"mod_feature_size": len(next(iter(feat.values()))), "features": feat,
           "instruments": model_const["instruments"], "max_instrument_num": model_const["max_instrument_num"],
           "ms2_frag_types": ms2.charged_frag_types}, open(f"{out}/peptdeep_features.json", "w"), indent=1)

# reference predictions through the full peptdeep interfaces
ref = pd.DataFrame({
    "sequence": ["PEPTIDEK", "ACDEFGHIKLMNPQR", "SAMPLECKR", "LLLLLLLLLLLLLLLLLLLLK", "MSAMPLER"],
    "mods": ["", "Carbamidomethyl@C;Oxidation@M", "Acetyl@Protein_N-term;Carbamidomethyl@C", "", "Oxidation@M;Oxidation@M"],
    "mod_sites": ["", "2;11", "0;7", "", "1;4"],
    "charge": [2, 3, 2, 4, 1],
})
ref["nAA"] = ref.sequence.str.len(); ref["nce"] = [25.0, 30.0, 27.0, 25.0, 35.0]; ref["instrument"] = ["Lumos", "QE", "timsTOF", "Lumos", "Astral"]
# sorted by length: peptdeep 1.5.1 loses MS2 predictions of unsorted input
ref = ref.sort_values("nAA", kind="stable").reset_index(drop=True)
r = rt.predict(ref.copy()); c = ccs.predict(ref.copy())
mref = ref.copy()
fr = ms2.predict(mref)
res = {"precursors": ref.to_dict(orient="list"), "rt_pred": [float(x) for x in r.rt_pred], "ccs_pred": [float(x) for x in c.ccs_pred],
       "frag_start": [int(x) for x in ms2.predict_df.index[:0]] }
pdf = mref
res["ms2_columns"] = list(fr.columns); res["ms2"] = fr.values.astype(float).tolist()
res["frag_idx"] = pdf[["frag_start_idx", "frag_stop_idx"]].values.tolist() if pdf is not None else None
res["order_seq"] = list(pdf.sequence) if pdf is not None else None
json.dump(res, open(f"{out}/peptdeep_reference.json", "w"), indent=1)
print("instrument indices", dict(zip(["Lumos", "QE", "timsTOF", "Astral"], parse_instrument_indices(["Lumos", "QE", "timsTOF", "Astral"]))))
