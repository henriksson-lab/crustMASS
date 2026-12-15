#!/usr/bin/env python3
"""Train and evaluate a spectrum-to-fingerprint model (ROADMAP B5).

An MS2 spectrum is mapped to the probabilities of molecular fingerprint
bits (RDKit Morgan radius 2, 2048 bits, plus the 167 MACCS keys). Candidate
structures of the right formula are then ranked by the log-likelihood of
their fingerprint, sum_j b_j z_j - softplus(z_j) with z the logits; for one
query the softplus term is constant, so the score is b . z.

Inputs come from `examples/export_training.rs` (spectra.tsv,
structures.tsv). Licences: the training spectra are CC0, CC BY and CC BY-SA
records of the curated open library (LIBRARIES.md); RDKit (BSD-3) and
PyTorch (BSD-3) are used as tools. No code from other spectrum-to-structure
tools.

Subcommands:
  fingerprints DATA_DIR            -> DATA_DIR/fp.npy, fp_keys.txt, fp_formula.txt
  featurize DATA_DIR               -> DATA_DIR/feat_*.npy
  train DATA_DIR OUT_DIR [--holdout LISTS_DIR] [--epochs N] [--device cuda]
  export OUT_DIR                   -> OUT_DIR/model.bin (for the Rust side)
  candidates OUT.mscand TSV...     -> candidate structure file (for the Rust side)

Candidate TSVs have a header with at least `smiles`, and optionally `id`,
`name`, `inchikey`, `source`/`sources` columns (structures.tsv of the
training data works too). Structures are deduplicated by the first InChIKey
block (computed by RDKit), first file first.
"""

import argparse
import hashlib
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

N_MORGAN = 2048
N_MACCS = 167
N_BITS = N_MORGAN + N_MACCS
FRAG_BIN = 0.05
FRAG_MAX = 1500.0
LOSS_MAX = 500.0
N_FRAG = int(FRAG_MAX / FRAG_BIN)
N_LOSS = int(LOSS_MAX / FRAG_BIN)
ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M]+", "[M+K]+", "[M-H2O+H]+", "[M+H-H2O]+",
           "[M+FA-H]-", "[M+Cl]-", "[M-H-H2O]-", "[2M+H]+", "[2M-H]-", "[2M+Na]+", "[M+2H]2+", "[M-2H]2-",
           "[M+CH3COO]-", "[M+HCOO]-", "[M]-", "[M+Hac-H]-"]


def instrument_class(s):
    s = s.lower()
    if "orbitrap" in s or "ft" in s or "q exactive" in s or "hcd" in s:
        return 1
    if "tof" in s:
        return 2
    if "it" in s or "trap" in s:
        return 3
    return 0


def _fp_one(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    bits = np.zeros(N_BITS, dtype=np.uint8)
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=N_MORGAN)
    on = list(gen.GetFingerprint(m).GetOnBits())
    bits[on] = 1
    mk = list(MACCSkeys.GenMACCSKeys(m).GetOnBits())
    bits[N_MORGAN + np.array(mk, dtype=int)] = 1 if mk else 0
    return np.packbits(bits), rdMolDescriptors.CalcMolFormula(m)


def cmd_fingerprints(a):
    keys, smiles = [], []
    with open(os.path.join(a.data, "structures.tsv")) as f:
        next(f)
        for line in f:
            w = line.rstrip("\n").split("\t")
            keys.append(w[0])
            smiles.append(w[2])
    t = time.time()
    with Pool(a.procs) as p:
        res = p.map(_fp_one, smiles, chunksize=500)
    ok = [i for i, r in enumerate(res) if r is not None]
    fp = np.stack([res[i][0] for i in ok])
    np.save(os.path.join(a.data, "fp.npy"), fp)
    with open(os.path.join(a.data, "fp_keys.txt"), "w") as f:
        f.write("\n".join(keys[i] for i in ok) + "\n")
    with open(os.path.join(a.data, "fp_formula.txt"), "w") as f:
        f.write("\n".join(res[i][1] for i in ok) + "\n")
    print(f"{len(ok)} of {len(keys)} structures fingerprinted in {time.time() - t:.0f} s", file=sys.stderr)


def _parse_chunk(lines):
    keys, pol, prec, add, inst, offs, idx, wts = [], [], [], [], [], [0], [], []
    amap = {x: i + 1 for i, x in enumerate(ADDUCTS)}
    for line in lines:
        w = line.rstrip("\n").split("\t")
        p = float(w[2])
        keys.append(w[0])
        pol.append(int(w[1]))
        prec.append(p)
        add.append(amap.get(w[3], 0))
        inst.append(instrument_class(w[4]))
        for pk in w[9].split(";"):
            m, i = pk.split(":")
            m = float(m)
            i = float(i)
            if m < FRAG_MAX:
                idx.append(int(m / FRAG_BIN))
                wts.append(i)
            loss = p - m
            if 0 < loss < LOSS_MAX:
                idx.append(N_FRAG + int(loss / FRAG_BIN))
                wts.append(i)
        offs.append(len(idx))
    return keys, pol, prec, add, inst, offs, idx, wts


def cmd_featurize(a):
    t = time.time()
    with open(os.path.join(a.data, "spectra.tsv")) as f:
        next(f)
        lines = f.readlines()
    chunks = [lines[i:i + 20000] for i in range(0, len(lines), 20000)]
    with Pool(a.procs) as p:
        parts = p.map(_parse_chunk, chunks)
    keys, pol, prec, add, inst, offs, idx, wts = [], [], [], [], [], [0], [], []
    for k, po, pr, ad, ins, of, ix, wt in parts:
        base = offs[-1]
        keys += k
        pol += po
        prec += pr
        add += ad
        inst += ins
        offs += [base + o for o in of[1:]]
        idx += ix
        wts += wt
    d = a.data
    np.save(os.path.join(d, "feat_offsets.npy"), np.array(offs, dtype=np.int64))
    np.save(os.path.join(d, "feat_index.npy"), np.array(idx, dtype=np.int32))
    np.save(os.path.join(d, "feat_weight.npy"), np.sqrt(np.array(wts, dtype=np.float32)))
    np.save(os.path.join(d, "feat_meta.npy"), np.stack([np.array(pol), np.array(add), np.array(inst)], 1).astype(np.int16))
    np.save(os.path.join(d, "feat_prec.npy"), np.array(prec, dtype=np.float64))
    with open(os.path.join(d, "feat_keys.txt"), "w") as f:
        f.write("\n".join(keys) + "\n")
    print(f"{len(keys)} spectra, {len(idx)} features in {time.time() - t:.0f} s", file=sys.stderr)


def holdout_keys(lists_dir):
    import csv
    keys = set()
    for fn in os.listdir(lists_dir):
        if not fn.endswith(".csv"):
            continue
        with open(os.path.join(lists_dir, fn), newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                k = (row.get("InChIKey") or "").strip()
                if len(k) >= 14:
                    keys.add(k[:14].upper())
    return keys


def fold_of(key):
    """0: test, 1: validation, else train (by structure)."""
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 20


def build_model(torch, hidden=1024, emb=512, drop=0.2):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.peaks = nn.EmbeddingBag(N_FRAG + N_LOSS, emb, mode="sum")
            self.adduct = nn.Embedding(len(ADDUCTS) + 1, 16)
            self.inst = nn.Embedding(4, 8)
            self.pol = nn.Embedding(2, 8)
            self.mlp = nn.Sequential(
                nn.LayerNorm(emb + 32), nn.Linear(emb + 32, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, N_BITS))

        def forward(self, idx, off, w, meta):
            x = self.peaks(idx, off, per_sample_weights=w)
            pol = (meta[:, 0] > 0).long()
            x = torch.cat([x, self.adduct(meta[:, 1].long()), self.inst(meta[:, 2].long()), self.pol(pol)], 1)
            return self.mlp(x)

    return Net()


def load(a):
    d = a.data
    feat = {k: np.load(os.path.join(d, f"feat_{k}.npy")) for k in ["offsets", "index", "weight", "meta"]}
    skeys = open(os.path.join(d, "feat_keys.txt")).read().split()
    fkeys = open(os.path.join(d, "fp_keys.txt")).read().split()
    formulas = open(os.path.join(d, "fp_formula.txt")).read().split("\n")[:len(fkeys)]
    fp = np.unpackbits(np.load(os.path.join(d, "fp.npy")), axis=1)[:, :N_BITS]
    return feat, skeys, fkeys, formulas, fp


def batch(feat, rows, torch, dev):
    off = feat["offsets"]
    starts, ends = off[rows], off[rows + 1]
    idx = np.concatenate([feat["index"][s:e] for s, e in zip(starts, ends)])
    w = np.concatenate([feat["weight"][s:e] for s, e in zip(starts, ends)])
    o = np.concatenate([[0], np.cumsum(ends - starts)[:-1]])
    return (torch.from_numpy(idx.astype(np.int64)).to(dev), torch.from_numpy(o.astype(np.int64)).to(dev),
            torch.from_numpy(w).to(dev), torch.from_numpy(feat["meta"][rows].astype(np.int64)).to(dev))


def predict(model, feat, rows, torch, dev, bs=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            out.append(model(*batch(feat, rows[i:i + bs], torch, dev)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_BITS), np.float32)


def rank_eval(logits, true_fp_idx, cand_by_formula, formula_of_fp, fp):
    """Rank of the true structure among the structures of its formula."""
    ranks, ncand = [], []
    for z, t in zip(logits, true_fp_idx):
        c = cand_by_formula[formula_of_fp[t]]
        s = fp[c].astype(np.float32) @ z
        st = s[c.index(t)] if isinstance(c, list) else s[np.where(c == t)[0][0]]
        ranks.append(1 + int((s > st).sum()))
        ncand.append(len(c))
    return np.array(ranks), np.array(ncand)


def report(name, ranks, ncand):
    for label, m in [("all", np.ones(len(ranks), bool)), (">= 2 candidates", ncand >= 2), (">= 10 candidates", ncand >= 10)]:
        r, n = ranks[m], ncand[m]
        if len(r) == 0:
            continue
        pct = lambda k: 100.0 * np.mean(r <= k)
        rnd = np.mean(1.0 / n) * 100
        print(f"{name}, {label}: n={len(r)} top-1 {pct(1):.1f}% top-5 {pct(5):.1f}% top-10 {pct(10):.1f}% "
              f"median rank {np.median(r):.0f} of median {np.median(n):.0f} candidates (random top-1 {rnd:.1f}%)")
    sys.stdout.flush()


def cmd_train(a):
    import torch
    torch.manual_seed(0)
    dev = a.device
    feat, skeys, fkeys, formulas, fp = load(a)
    fidx = {k: i for i, k in enumerate(fkeys)}
    hold = holdout_keys(a.holdout) if a.holdout else set()
    target = np.array([fidx.get(k, -1) for k in skeys])
    folds = np.array([fold_of(k) for k in skeys])
    is_hold = np.array([k in hold for k in skeys])
    ok = target >= 0
    train = np.where(ok & ~is_hold & (folds >= 2))[0]
    val = np.where(ok & ~is_hold & (folds == 1))[0]
    test = np.where(ok & ~is_hold & (folds == 0))[0]
    hold_rows = np.where(ok & is_hold)[0]
    print(f"spectra: train {len(train)}, val {len(val)}, test {len(test)}, held-out ENTACT {len(hold_rows)}; "
          f"held-out structures {len(hold)}", file=sys.stderr)
    by_f = {}
    for i, f in enumerate(formulas):
        by_f.setdefault(f, []).append(i)
    by_f = {k: np.array(v) for k, v in by_f.items()}
    fp_t = torch.from_numpy(fp.astype(np.float32))
    model = build_model(torch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    lossf = torch.nn.BCEWithLogitsLoss()
    step = 0
    os.makedirs(a.out, exist_ok=True)
    # one validation subset, one spectrum per structure
    def subset(rows, n):
        seen, out = set(), []
        for r in rng.permutation(rows):
            if skeys[r] not in seen:
                seen.add(skeys[r])
                out.append(r)
            if len(out) >= n:
                break
        return np.array(out)
    val_s = subset(val, 3000)
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(train)
        t = time.time()
        tot = 0.0
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            rows = perm[i:i + a.batch]
            x = batch(feat, rows, torch, dev)
            y = fp_t[target[rows]].to(dev)
            loss = lossf(model(*x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        z = predict(model, feat, val_s, torch, dev)
        r, n = rank_eval(z, target[val_s], by_f, formulas, fp)
        print(f"epoch {ep + 1}: loss {tot / max(1, len(perm) // a.batch):.4f} ({time.time() - t:.0f} s)", file=sys.stderr)
        report(f"  validation (one spectrum per structure)", r, n)
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    for name, rows in [("test", test), ("held-out ENTACT compounds", hold_rows)]:
        s = subset(rows, 100000)
        z = predict(model, feat, s, torch, dev)
        r, n = rank_eval(z, target[s], by_f, formulas, fp)
        report(f"{name} (one spectrum per structure)", r, n)
        np.save(os.path.join(a.out, f"ranks_{name.split()[0]}.npy"), np.stack([r, n], 1))


def cmd_export(a):
    """Weights as little-endian f32 arrays with a text header (model.bin)."""
    import torch
    sd = torch.load(os.path.join(a.out, "model.pt"), map_location="cpu")
    names = list(sd.keys())
    head = [f"structure-model 1", f"n_frag {N_FRAG}", f"n_loss {N_LOSS}", f"frag_bin {FRAG_BIN}",
            f"n_morgan {N_MORGAN}", f"n_maccs {N_MACCS}", "adducts " + " ".join(ADDUCTS)]
    blobs = []
    for n in names:
        t = sd[n].float().numpy()
        head.append(f"tensor {n} {'x'.join(map(str, t.shape))}")
        blobs.append(t.astype("<f4").tobytes())
    h = ("\n".join(head) + "\n").encode()
    with open(os.path.join(a.out, "model.bin"), "wb") as f:
        f.write(b"MSSTRUC1")
        f.write(len(h).to_bytes(8, "little"))
        f.write(h)
        for b in blobs:
            f.write(b)
    print(f"{len(names)} tensors exported", file=sys.stderr)
    if a.data:
        # reference logits for a few spectra, to check the Rust forward pass
        model = build_model(torch)
        model.load_state_dict(sd)
        model.eval()
        lines = []
        with open(os.path.join(a.data, "spectra.tsv")) as f:
            next(f)
            for i, line in enumerate(f):
                if i % 50000 == 0:
                    lines.append(line)
                if len(lines) >= 30:
                    break
        k, po, pr, ad, ins, of, ix, wt = _parse_chunk(lines)
        feat = {"offsets": np.array(of, np.int64), "index": np.array(ix, np.int32),
                "weight": np.sqrt(np.array(wt, np.float32)),
                "meta": np.stack([np.array(po), np.array(ad), np.array(ins)], 1).astype(np.int16)}
        z = predict(model, feat, np.arange(len(lines)), torch, "cpu")
        with open(os.path.join(a.out, "check.tsv"), "w") as f:
            for line, zz, inst in zip(lines, z, ins):
                w = line.rstrip("\n").split("\t")
                f.write("\t".join([w[2], w[3], str(inst), w[1], w[9], ",".join(f"{v:.6g}" for v in zz)]) + "\n")
        print(f"{len(lines)} reference spectra written to check.tsv", file=sys.stderr)


def _cand_one(row):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(row[2])
    if m is None:
        return None
    r = _fp_one(row[2])
    if r is None:
        return None
    ik = Chem.MolToInchiKey(m) or ""
    if len(ik) < 14:
        return None
    return (ik, row[1], row[2], r[1], rdMolDescriptors.CalcExactMolWt(m), r[0], row[3])


def cmd_candidates(a):
    """Binary candidate file: magic MSCAND01, u64 header length, text header
    with `section <name> <offset> <bytes>` lines; sections (64-byte aligned):
    mass (f64, ascending monoisotopic neutral mass), fp (u8, n x fp_bytes,
    packed bits, Morgan then MACCS), offsets (u64, n x 5 + 1) and strings
    (UTF-8: InChIKey, name, SMILES, formula, sources per structure)."""
    import csv
    rows = []
    for fn in a.tsv:
        with open(fn, newline="", encoding="utf-8", errors="replace") as f:
            rd = csv.DictReader(f, delimiter="\t")
            for r in rd:
                smi = (r.get("smiles") or "").strip()
                if not smi:
                    continue
                src = r.get("sources") or r.get("source") or os.path.basename(fn)
                rows.append((r.get("id") or "", (r.get("name") or "").replace("\t", " "), smi, src))
    t = time.time()
    with Pool(a.procs) as p:
        res = p.map(_cand_one, rows, chunksize=2000)
    seen, out = {}, []
    for r in res:
        if r is None:
            continue
        k = r[0][:14]
        if k in seen:
            j = seen[k]
            srcs = set(out[j][6].split(","))
            if r[6] not in srcs:
                out[j] = out[j][:6] + (out[j][6] + "," + r[6],)
            continue
        seen[k] = len(out)
        out.append(r)
    out.sort(key=lambda x: x[4])
    n = len(out)
    fp_bytes = (N_BITS + 7) // 8
    mass = np.array([x[4] for x in out], dtype="<f8")
    fp = np.stack([x[5] for x in out]).astype(np.uint8) if n else np.zeros((0, fp_bytes), np.uint8)
    strings = bytearray()
    offs = [0]
    for x in out:
        for fld in (x[0], x[1], x[2], x[3], x[6]):
            strings += fld.encode("utf-8")
            offs.append(len(strings))
    secs = [("mass", mass.tobytes()), ("fp", fp.tobytes()), ("offsets", np.array(offs, dtype="<u8").tobytes()), ("strings", bytes(strings))]

    def header(shift):
        h = [f"format massmetab-candidates 1", f"n {n}", f"n_bits {N_BITS}", f"fp_bytes {fp_bytes}",
             f"n_morgan {N_MORGAN}", f"n_maccs {N_MACCS}", "fingerprint rdkit-morgan2-2048+maccs"]
        off = 0
        for name, b in secs:
            off = (off + 63) // 64 * 64
            h.append(f"section {name} {off + shift} {len(b)}")
            off += len(b)
        return ("\n".join(h) + "\n").encode()

    shift = (16 + len(header(0)) + 63) // 64 * 64
    while (16 + len(header(shift)) + 63) // 64 * 64 != shift:
        shift = (16 + len(header(shift)) + 63) // 64 * 64
    h = header(shift)
    with open(a.out, "wb") as f:
        f.write(b"MSCAND01")
        f.write(len(h).to_bytes(8, "little"))
        f.write(h)
        f.write(b"\0" * (shift - 16 - len(h)))
        pos = shift
        for name, b in secs:
            pad = (pos - shift + 63) // 64 * 64 + shift - pos
            f.write(b"\0" * pad)
            pos += pad
            f.write(b)
            pos += len(b)
    print(f"{n} candidate structures from {len(rows)} rows written in {time.time() - t:.0f} s", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ["fingerprints", "featurize"]:
        q = sp.add_parser(name)
        q.add_argument("data")
        q.add_argument("--procs", type=int, default=24)
    q = sp.add_parser("train")
    q.add_argument("data")
    q.add_argument("out")
    q.add_argument("--holdout")
    q.add_argument("--epochs", type=int, default=8)
    q.add_argument("--batch", type=int, default=1024)
    q.add_argument("--lr", type=float, default=2e-3)
    q.add_argument("--device", default="cuda")
    q = sp.add_parser("export")
    q.add_argument("out")
    q.add_argument("--data", help="training data directory, for reference logits (check.tsv)")
    q = sp.add_parser("candidates")
    q.add_argument("out")
    q.add_argument("tsv", nargs="+")
    q.add_argument("--procs", type=int, default=24)
    a = p.parse_args()
    {"fingerprints": cmd_fingerprints, "featurize": cmd_featurize, "train": cmd_train, "export": cmd_export,
     "candidates": cmd_candidates}[a.cmd](a)


if __name__ == "__main__":
    main()
