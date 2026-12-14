import sys, json, numpy as np, onnxruntime as ort
O = sys.argv[1]
f = json.load(open(f"{O}/peptdeep_features.json")); r = json.load(open(f"{O}/peptdeep_reference.json"))
P = r["precursors"]
def enc(i):
    s = P["sequence"][i]; n = len(s)
    aa = np.array([[0] + [ord(c) - ord("A") + 1 for c in s] + [0]], dtype=np.int64)
    mx = np.zeros((1, n + 2, f["mod_feature_size"]), dtype=np.float32)
    for m, site in zip([x for x in P["mods"][i].split(";") if x], [int(x) for x in P["mod_sites"][i].split(";") if x]):
        mx[0, site] += np.array(f["features"][m], dtype=np.float32)
    return aa, mx
inst_idx = {k.upper(): v for v, k in enumerate(f["instruments"])}
rt = ort.InferenceSession(f"{O}/rt.onnx"); ccs = ort.InferenceSession(f"{O}/ccs.onnx"); ms2 = ort.InferenceSession(f"{O}/ms2.onnx")
for i in range(len(P["sequence"])):
    aa, mx = enc(i); ch = np.array([[P["charge"][i]]], dtype=np.float32)
    a = rt.run(None, {"aa": aa, "mod_x": mx})[0]; b = ccs.run(None, {"aa": aa, "mod_x": mx, "charge": ch})[0]
    inst = np.array([inst_idx.get(P["instrument"][i].upper(), f["max_instrument_num"] - 1)], dtype=np.int64)
    m = ms2.run(None, {"aa": aa, "mod_x": mx, "charge": ch, "nce": np.array([[P["nce"][i]]], dtype=np.float32), "inst": inst})[0][0]
    m = m[:, :4]; m = m / max(m.max(), 1e-30); m[m < 1e-4] = 0
    s0, s1 = r["frag_idx"][i]; ref = np.array(r["ms2"][s0:s1])
    print(P["sequence"][i], float(a.ravel()[0]) - r["rt_pred"][i], float(b.ravel()[0]) - r["ccs_pred"][i], np.abs(m - ref).max(), m.shape, ref.shape)
i = 0; aa, mx = enc(i)
m = ms2.run(None, {"aa": aa, "mod_x": mx, "charge": np.array([[2.0]], dtype=np.float32), "nce": np.array([[25.0]], dtype=np.float32), "inst": np.array([1])})[0][0]
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print(m); print(np.array(r["ms2"][0:7]))
