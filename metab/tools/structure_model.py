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
  train DATA_DIR OUT_DIR [--holdout LISTS_DIR] [--epochs N] [--mass] [--per-structure K]
  export OUT_DIR [--data DATA_DIR] -> OUT_DIR/model.bin with ranker.json (for the Rust side)
  candidates OUT.mscand TSV...     -> candidate structure file (for the Rust side)
  evaluate DATA_DIR OUT_DIR CANDIDATES.mscand [--holdout LISTS_DIR]
                                   -> OUT_DIR/ranker.json (score scale, prior weights)

Candidate TSVs (`tools/candidate_sources.py`) have a header with at least
`smiles`, and optionally `id`, `name`, `inchikey`, `source`/`sources`,
`pubmed_count`, `patent_count`, `annotation_count`. Structures are
deduplicated by the first InChIKey block (computed by RDKit), first file
first; sources are merged, counts take the maximum.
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
# elements of the formula inputs, with their lowest valences (RDBE)
FEL = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]
FVAL = [4, 1, 3, 2, 3, 2, 1, 1, 1, 1]
_FORMULA_CACHE = {}


def parse_formula(s):
    """Element counts (int16, FEL order) of a Hill formula; None if empty,
    charged or with an element outside FEL other than Si, Na, K."""
    import re
    if s in _FORMULA_CACHE:
        return _FORMULA_CACHE[s]
    out = None
    if s and not any(ch in s for ch in "+-[]()."):
        c = np.zeros(len(FEL), np.int16)
        ok = True
        for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", s):
            n = int(n) if n else 1
            if el in FEL:
                c[FEL.index(el)] += n
            elif el not in ("Si", "Na", "K"):
                ok = False
        out = c if ok else None
    _FORMULA_CACHE[s] = out
    return out


# per-candidate features of the structure prior (section `prior`, f32)
PRIOR_FEATURES = ["log_pubmed", "log_patent", "annotation_types", "in_pubchemlite", "in_chebi", "in_coconut"]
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
    ions, pk_counts, pk_w, pk_offs = [], [], [], [0]
    none = np.full(len(FEL), -1, np.int16)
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
        ion = parse_formula(w[10]) if len(w) > 11 else None
        ions.append(none if ion is None else ion)
        pf = w[11].split(";") if ion is not None else []
        for k, pk in enumerate(w[9].split(";")):
            c = parse_formula(pf[k]) if k < len(pf) else None
            pk_counts.append(none if c is None else c)
            pk_w.append(float(pk.split(":")[1]))
        pk_offs.append(len(pk_w))
    return keys, pol, prec, add, inst, offs, idx, wts, ions, pk_counts, pk_w, pk_offs


def cmd_featurize(a):
    t = time.time()
    with open(os.path.join(a.data, "spectra.tsv")) as f:
        next(f)
        lines = f.readlines()
    chunks = [lines[i:i + 20000] for i in range(0, len(lines), 20000)]
    with Pool(a.procs) as p:
        parts = p.map(_parse_chunk, chunks)
    keys, pol, prec, add, inst, offs, idx, wts = [], [], [], [], [], [0], [], []
    ions, pk_counts, pk_w, pk_offs = [], [], [], [0]
    for k, po, pr, ad, ins, of, ix, wt, io, pc, pw, po2 in parts:
        pb = pk_offs[-1]
        ions += io
        pk_counts += pc
        pk_w += pw
        pk_offs += [pb + o for o in po2[1:]]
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
    np.save(os.path.join(d, "feat_ion_counts.npy"), np.stack(ions).astype(np.int16))
    np.save(os.path.join(d, "feat_pk_counts.npy"), np.stack(pk_counts).astype(np.int16))
    np.save(os.path.join(d, "feat_pk_weight.npy"), np.sqrt(np.array(pk_w, dtype=np.float32)))
    np.save(os.path.join(d, "feat_pk_offsets.npy"), np.array(pk_offs, dtype=np.int64))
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


MASS_BIN = 10.0
N_MASS = 200


def mass_bins(prec):
    return np.clip((np.asarray(prec) / MASS_BIN).astype(np.int64), 0, N_MASS - 1)


def formula_inputs(torch, c, F):
    """Per-peak formula features: c fragment counts [P, 10] (-1 rows: no
    subformula), F the precursor ion counts of each peak's spectrum [P, 10]
    (-1 rows: no formula). 32 columns: explained, log1p fragment counts,
    log1p loss counts, fragment share of each element, fragment RDBE / 10."""
    val = torch.tensor(FVAL, dtype=torch.float32, device=c.device) - 2
    e = ((c[:, :1] >= 0) & (F[:, :1] >= 0)).float()
    c0, F0 = c.clamp(min=0), F.clamp(min=0)
    loss = (F0 - c0).clamp(min=0)
    frac = c0 / F0.clamp(min=1)
    rdbe = 1 + (c0 * val).sum(1, keepdim=True) / 2
    return torch.cat([e, torch.log1p(c0) * e, torch.log1p(loss) * e, frac * e, rdbe / 10 * e], 1)


def ion_inputs(torch, F):
    """Precursor ion formula features [B, 12]: has formula, log1p counts, RDBE / 10."""
    val = torch.tensor(FVAL, dtype=torch.float32, device=F.device) - 2
    h = (F[:, :1] >= 0).float()
    F0 = F.clamp(min=0)
    rdbe = 1 + (F0 * val).sum(1, keepdim=True) / 2
    return torch.cat([h, torch.log1p(F0) * h, rdbe / 10 * h], 1)


def build_model(torch, hidden=1024, emb=512, drop=0.2, mass=False, formula=False):
    nn = torch.nn
    extra = 32 + (16 if mass else 0) + (256 + 12 if formula else 0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.peaks = nn.EmbeddingBag(N_FRAG + N_LOSS, emb, mode="sum")
            self.adduct = nn.Embedding(len(ADDUCTS) + 1, 16)
            self.inst = nn.Embedding(4, 8)
            self.pol = nn.Embedding(2, 8)
            if mass:
                self.mass = nn.Embedding(N_MASS, 16)
            if formula:
                self.peak = nn.Sequential(nn.Linear(32, 256), nn.GELU(), nn.Linear(256, 256))
            self.mlp = nn.Sequential(
                nn.LayerNorm(emb + extra), nn.Linear(emb + extra, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, N_BITS))

        def forward(self, idx, off, w, meta, pk_c=None, pk_seg=None, pk_w=None, ion=None):
            x = self.peaks(idx, off, per_sample_weights=w)
            pol = (meta[:, 0] > 0).long()
            parts = [x, self.adduct(meta[:, 1].long()), self.inst(meta[:, 2].long()), self.pol(pol)]
            if mass:
                parts.append(self.mass(meta[:, 3].long()))
            if formula:
                h = self.peak(formula_inputs(torch, pk_c, ion[pk_seg])) * pk_w[:, None]
                parts.append(torch.zeros(x.shape[0], h.shape[1], device=x.device, dtype=h.dtype).index_add_(0, pk_seg, h))
                parts.append(ion_inputs(torch, ion))
            return self.mlp(torch.cat(parts, 1))

    return Net()


def load(a):
    d = a.data
    feat = {k: np.load(os.path.join(d, f"feat_{k}.npy")) for k in ["offsets", "index", "weight", "meta"]}
    prec = np.load(os.path.join(d, "feat_prec.npy"))
    for k in ["ion_counts", "pk_counts", "pk_weight", "pk_offsets"]:
        fn = os.path.join(d, f"feat_{k}.npy")
        if os.path.exists(fn):
            feat[k] = np.load(fn)
    feat["meta"] = np.concatenate([feat["meta"].astype(np.int64), mass_bins(prec)[:, None]], 1)
    skeys = open(os.path.join(d, "feat_keys.txt")).read().split()
    fkeys = open(os.path.join(d, "fp_keys.txt")).read().split()
    formulas = open(os.path.join(d, "fp_formula.txt")).read().split("\n")[:len(fkeys)]
    fp = np.unpackbits(np.load(os.path.join(d, "fp.npy")), axis=1)[:, :N_BITS]
    return feat, skeys, fkeys, formulas, fp


def batch(feat, rows, torch, dev, formula=False, drop=0.0, rng=None):
    """Model inputs for spectra `rows`; with `formula`, the per-peak and
    precursor formula inputs too (a fraction `drop` of spectra without)."""
    off = feat["offsets"]
    starts, ends = off[rows], off[rows + 1]
    idx = np.concatenate([feat["index"][s:e] for s, e in zip(starts, ends)])
    w = np.concatenate([feat["weight"][s:e] for s, e in zip(starts, ends)])
    o = np.concatenate([[0], np.cumsum(ends - starts)[:-1]])
    out = (torch.from_numpy(idx.astype(np.int64)).to(dev), torch.from_numpy(o.astype(np.int64)).to(dev),
           torch.from_numpy(w).to(dev), torch.from_numpy(np.ascontiguousarray(feat["meta"][rows]).astype(np.int64)).to(dev))
    if not formula:
        return out
    po = feat["pk_offsets"]
    ps, pe = po[rows], po[rows + 1]
    pk_c = np.concatenate([feat["pk_counts"][s:e] for s, e in zip(ps, pe)])
    pk_w = np.concatenate([feat["pk_weight"][s:e] for s, e in zip(ps, pe)])
    seg = np.repeat(np.arange(len(rows)), pe - ps)
    ion = feat["ion_counts"][rows].copy()
    if drop > 0:
        ion[rng.random(len(rows)) < drop] = -1
    return out + formula_tensors(torch, dev, pk_c, seg, pk_w, ion)


def formula_tensors(torch, dev, pk_c, seg, pk_w, ion):
    return (torch.from_numpy(pk_c.astype(np.float32)).to(dev), torch.from_numpy(seg.astype(np.int64)).to(dev),
            torch.from_numpy(pk_w.astype(np.float32)).to(dev), torch.from_numpy(ion.astype(np.float32)).to(dev))


def predict(model, feat, rows, torch, dev, bs=4096, formula=False):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            out.append(model(*batch(feat, rows[i:i + bs], torch, dev, formula)).float().cpu().numpy())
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
    model = build_model(torch, mass=a.mass, formula=a.formula).to(dev)
    os.makedirs(a.out, exist_ok=True)
    import json
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump({"mass": a.mass, "per_structure": a.per_structure, "formula": a.formula}, f)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

    def epoch_rows():
        """Training spectra of one epoch: all, or at most per_structure per structure."""
        perm = rng.permutation(train)
        if a.per_structure <= 0:
            return perm
        t = target[perm]
        order = np.argsort(t, kind="stable")
        ts = t[order]
        start = np.r_[0, np.flatnonzero(ts[1:] != ts[:-1]) + 1]
        rank = np.arange(len(ts)) - np.repeat(start, np.diff(np.r_[start, len(ts)]))
        keep = perm[order[rank < a.per_structure]]
        return rng.permutation(keep)

    rng = np.random.default_rng(0)
    steps = a.epochs * (len(epoch_rows()) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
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
        perm = epoch_rows()
        t = time.time()
        tot = 0.0
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            rows = perm[i:i + a.batch]
            x = batch(feat, rows, torch, dev, a.formula, a.formula_drop, rng)
            y = fp_t[target[rows]].to(dev)
            loss = lossf(model(*x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        z = predict(model, feat, val_s, torch, dev, formula=a.formula)
        r, n = rank_eval(z, target[val_s], by_f, formulas, fp)
        print(f"epoch {ep + 1}: loss {tot / max(1, len(perm) // a.batch):.4f} ({time.time() - t:.0f} s)", file=sys.stderr)
        report(f"  validation (one spectrum per structure)", r, n)
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    for name, rows in [("test", test), ("held-out ENTACT compounds", hold_rows)]:
        s = subset(rows, 100000)
        z = predict(model, feat, s, torch, dev, formula=a.formula)
        r, n = rank_eval(z, target[s], by_f, formulas, fp)
        report(f"{name} (one spectrum per structure)", r, n)
        np.save(os.path.join(a.out, f"ranks_{name.split()[0]}.npy"), np.stack([r, n], 1))


def cmd_export(a):
    """Weights as little-endian f32 arrays with a text header (model.bin)."""
    import torch
    import json
    model, cfg = load_trained(a.out, torch, "cpu")
    sd = model.state_dict()
    names = list(sd.keys())
    head = [f"structure-model 1", f"n_frag {N_FRAG}", f"n_loss {N_LOSS}", f"frag_bin {FRAG_BIN}",
            f"n_morgan {N_MORGAN}", f"n_maccs {N_MACCS}", "adducts " + " ".join(ADDUCTS)]
    if cfg["mass"]:
        head.append(f"mass_bin {MASS_BIN}")
    rp = os.path.join(a.out, "ranker.json")
    if os.path.exists(rp):
        r = json.load(open(rp))
        head.append(f"score_scale {r['score_scale']:.8g}")
        if "explained_weight" in r:
            head.append(f"explained_weight {r['explained_weight']:.8g}")
        head += [f"prior_weight {k} {v:.8g}" for k, v in r["prior"].items()]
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
        model.eval()
        lines = []
        with open(os.path.join(a.data, "spectra.tsv")) as f:
            next(f)
            for i, line in enumerate(f):
                if i % 50000 == 0:
                    lines.append(line)
                if len(lines) >= 30:
                    break
        k, po, pr, ad, ins, of, ix, wt, io, pc, pw, pko = _parse_chunk(lines)
        feat = {"offsets": np.array(of, np.int64), "index": np.array(ix, np.int32),
                "weight": np.sqrt(np.array(wt, np.float32)),
                "meta": np.stack([np.array(po), np.array(ad), np.array(ins), mass_bins(pr)], 1).astype(np.int64),
                "ion_counts": np.stack(io), "pk_counts": np.stack(pc), "pk_weight": np.sqrt(np.array(pw, np.float32)),
                "pk_offsets": np.array(pko, np.int64)}
        z = predict(model, feat, np.arange(len(lines)), torch, "cpu", formula=cfg["formula"])
        with open(os.path.join(a.out, "check.tsv"), "w") as f:
            for line, zz, inst in zip(lines, z, ins):
                w = line.rstrip("\n").split("\t")
                # the formula columns: ion formula and per-peak subformulas (empty without)
                ion_f = w[10] if len(w) > 11 and parse_formula(w[10]) is not None else ""
                pkf = w[11] if ion_f else ""
                f.write("\t".join([w[2], w[3], str(inst), w[1], w[9], ",".join(f"{v:.6g}" for v in zz), ion_f, pkf]) + "\n")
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
    packed bits, Morgan then MACCS), offsets (u64, n x 5 + 1), strings
    (UTF-8: InChIKey, name, SMILES, formula, sources per structure) and
    prior (f32, n x len(PRIOR_FEATURES): log1p PubMed and patent counts and
    annotation types from PubChemLite, membership of PubChemLite, ChEBI and
    COCONUT). An argument `label=path` names the source of every row of
    that file (e.g. `library=structures.tsv`)."""
    import csv
    rows = []
    def num(r, k):
        try:
            return float(r.get(k) or 0)
        except ValueError:
            return 0.0
    for arg in a.tsv:
        label, fn = arg.split("=", 1) if "=" in arg and not os.path.exists(arg) else (None, arg)
        with open(fn, newline="", encoding="utf-8", errors="replace") as f:
            rd = csv.DictReader(f, delimiter="\t")
            for r in rd:
                smi = (r.get("smiles") or "").strip()
                if not smi:
                    continue
                src = label or r.get("sources") or r.get("source") or os.path.basename(fn)
                rows.append((r.get("id") or "", (r.get("name") or "").replace("\t", " "), smi, src,
                             (num(r, "pubmed_count"), num(r, "patent_count"), num(r, "annotation_count"))))
    t = time.time()
    with Pool(a.procs) as p:
        res = p.map(_cand_one, rows, chunksize=2000)
    seen, out, counts = {}, [], []
    for r, row in zip(res, rows):
        if r is None:
            continue
        k = r[0][:14]
        if k in seen:
            j = seen[k]
            srcs = out[j][6].split(",")
            new = [x for x in r[6].split(",") if x not in srcs]
            if new:
                out[j] = out[j][:6] + (",".join(srcs + new),)
            if not out[j][1] and r[1]:
                out[j] = (out[j][0], r[1]) + out[j][2:]
            counts[j] = tuple(max(x, y) for x, y in zip(counts[j], row[4]))
            continue
        seen[k] = len(out)
        out.append(r)
        counts.append(row[4])
    order = sorted(range(len(out)), key=lambda i: out[i][4])
    out = [out[i] for i in order]
    counts = [counts[i] for i in order]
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
    prior = np.zeros((n, len(PRIOR_FEATURES)), dtype="<f4")
    for i, (x, c) in enumerate(zip(out, counts)):
        srcs = set(x[6].split(","))
        prior[i] = [np.log1p(c[0]), np.log1p(c[1]), c[2],
                    "pubchemlite" in srcs, "chebi" in srcs, "coconut" in srcs]
    secs = [("mass", mass.tobytes()), ("fp", fp.tobytes()), ("offsets", np.array(offs, dtype="<u8").tobytes()),
            ("strings", bytes(strings)), ("prior", prior.tobytes())]

    def header(shift):
        h = [f"format massmetab-candidates 1", f"n {n}", f"n_bits {N_BITS}", f"fp_bytes {fp_bytes}",
             f"n_morgan {N_MORGAN}", f"n_maccs {N_MACCS}", "fingerprint rdkit-morgan2-2048+maccs",
             "prior_features " + " ".join(PRIOR_FEATURES)]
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


def read_mscand(path):
    """The candidate file as numpy arrays (memory-mapped) and its header."""
    with open(path, "rb") as f:
        if f.read(8) != b"MSCAND01":
            sys.exit(f"{path}: not a candidate file")
        hl = int.from_bytes(f.read(8), "little")
        head = f.read(hl).decode()
    kv, sec = {}, {}
    for line in head.splitlines():
        k, _, v = line.partition(" ")
        if k == "section":
            n, o, ln = v.split()
            sec[n] = (int(o), int(ln))
        else:
            kv[k] = v
    n, fpb = int(kv["n"]), int(kv["fp_bytes"])
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    c = {"n": n, "header": kv,
         "mass": mm[sec["mass"][0]:sum(sec["mass"])].view("<f8"),
         "fp": mm[sec["fp"][0]:sum(sec["fp"])].reshape(n, fpb),
         "offsets": mm[sec["offsets"][0]:sum(sec["offsets"])].view("<u8"),
         "strings": mm[sec["strings"][0]:sum(sec["strings"])]}
    if "prior" in sec:
        names = kv["prior_features"].split()
        c["prior"] = mm[sec["prior"][0]:sum(sec["prior"])].view("<f4").reshape(n, len(names))
        c["prior_names"] = names
    return c


def cand_field(c, i, k):
    o = c["offsets"]
    return bytes(c["strings"][o[i * 5 + k]:o[i * 5 + k + 1]]).decode()


def load_trained(out, torch, dev):
    import json
    cfg = {"mass": False, "formula": False}
    p = os.path.join(out, "config.json")
    if os.path.exists(p):
        cfg.update(json.load(open(p)))
    model = build_model(torch, mass=cfg["mass"], formula=cfg["formula"])
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location="cpu"))
    return model.to(dev), cfg


def fit_ranker(queries, n_prior, torch, l2=1e-3):
    """Conditional logit over each query's candidates: total = a * score +
    prior . w; maximises the log-probability of the true candidate."""
    a = torch.tensor([0.1], requires_grad=True)
    w = torch.zeros(n_prior, requires_grad=True)
    nq, mc = len(queries), max(len(q["score"]) for q in queries)
    S = torch.zeros(nq, mc)
    P = torch.zeros(nq, mc, n_prior)
    M = torch.full((nq, mc), float("-inf"))
    for i, q in enumerate(queries):
        k = len(q["score"])
        S[i, :k] = torch.from_numpy(q["score"])
        P[i, :k] = torch.from_numpy(np.ascontiguousarray(q["prior"][:, :n_prior]))
        M[i, :k] = 0
    T = torch.tensor([q["true"] for q in queries])
    opt = torch.optim.LBFGS([a, w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = a * S + P @ w + M
        loss = -torch.log_softmax(z, 1)[torch.arange(nq), T].mean() + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return float(a.detach()), w.detach().numpy().astype(np.float64)


def apply_ranker(q, a, w):
    z = a * q["score"].astype(np.float64) + q["prior"].astype(np.float64) @ w
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    order = np.argsort(-z, kind="stable")
    rank = 1 + int((z > z[q["true"]]).sum())
    return rank, p[order[0]], order[0] == q["true"]


def calibration(rows, name):
    """rows: (p_top1, top1 correct)."""
    p = np.array([r[0] for r in rows])
    c = np.array([r[1] for r in rows], dtype=float)
    print(f"{name}: calibration of P(top-1 correct)")
    print("| P(top-1) | n | mean P | observed |\n|---|---:|---:|---:|")
    for lo, hi in [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]:
        m = (p >= lo) & (p < hi)
        if m.any():
            print(f"| {lo:.2f}-{min(hi, 1):.2f} | {m.sum()} | {p[m].mean():.3f} | {c[m].mean():.3f} |")
    # accepting the most confident first: estimated against observed false fraction
    o = np.argsort(-p)
    est = np.cumsum(1 - p[o]) / np.arange(1, len(p) + 1)
    obs = np.cumsum(1 - c[o]) / np.arange(1, len(p) + 1)
    for t in [0.05, 0.1, 0.2, 0.3]:
        k = int((est <= t).sum())
        if k:
            print(f"  estimated FDR <= {t}: {k} accepted ({100 * k / len(p):.1f}%), observed FDR {obs[k - 1]:.3f}")
    sys.stdout.flush()


def cmd_evaluate(a):
    """Rank validation and test spectra against a candidate file; fit the
    ranker (score scale, prior weights) on validation; report test."""
    import json
    import torch
    dev = a.device
    feat, skeys, fkeys, formulas, fp = load(a)
    c = read_mscand(a.candidates)
    n_prior = len(c.get("prior_names", []))
    key_idx = {}
    for i in range(c["n"]):
        key_idx.setdefault(cand_field(c, i, 0)[:14], i)
    in_db = (c["prior"][:, 3:6].sum(1) > 0) if n_prior else np.ones(c["n"], bool)
    hold = holdout_keys(a.holdout) if a.holdout else set()
    folds = np.array([fold_of(k) for k in skeys])
    model, cfg = load_trained(a.out, torch, dev)
    rng = np.random.default_rng(1)
    res = {}
    for split, fold in [("validation", 1), ("test", 0)]:
        rows, seen = [], set()
        for r in rng.permutation(np.where(folds == fold)[0]):
            k = skeys[r]
            if k in seen or k in hold or k not in key_idx or not in_db[key_idx[k]]:
                continue
            seen.add(k)
            rows.append(r)
            if len(rows) >= a.n:
                break
        rows = np.array(rows)
        z = predict(model, feat, rows, torch, dev, formula=cfg["formula"])
        qs = []
        for r, zz in zip(rows, z):
            t = key_idx[skeys[r]]
            m = c["mass"][t]
            lo, hi = np.searchsorted(c["mass"], [m * (1 - a.ppm * 1e-6), m * (1 + a.ppm * 1e-6)], side="left")
            hi = np.searchsorted(c["mass"], m * (1 + a.ppm * 1e-6), side="right")
            idx = np.arange(lo, hi)[in_db[lo:hi]]
            bits = np.unpackbits(c["fp"][idx], axis=1)[:, :N_BITS].astype(np.float32)
            qs.append({"score": bits @ zz, "true": int(np.where(idx == t)[0][0]),
                       "prior": np.asarray(c["prior"][idx], dtype=np.float32) if n_prior else np.zeros((len(idx), 0), np.float32)})
        res[split] = qs
        print(f"{split}: {len(qs)} queries, median {np.median([len(q['score']) for q in qs]):.0f} candidates", file=sys.stderr)
    sc, _ = fit_ranker(res["validation"], 0, torch)
    a_, w = fit_ranker(res["validation"], n_prior, torch) if n_prior else (sc, np.zeros(0))
    print(f"score scale without prior {sc:.4f}; with prior {a_:.4f}, weights " +
          ", ".join(f"{nm} {v:+.3f}" for nm, v in zip(c.get("prior_names", []), w)))
    for label, (aa, ww) in [("fingerprint only", (sc, np.zeros(n_prior))), ("fingerprint + prior", (a_, w)),
                            ("prior only", (0.0, w))]:
        out = [apply_ranker(q, aa, ww) for q in res["test"]]
        ranks = np.array([o[0] for o in out])
        ncand = np.array([len(q["score"]) for q in res["test"]])
        report(f"test, {label}", ranks, ncand)
        if label != "prior only":
            calibration([(o[1], o[2]) for o in out], f"test, {label}")
    with open(os.path.join(a.out, "ranker.json"), "w") as f:
        json.dump({"score_scale": a_, "prior": dict(zip(c.get("prior_names", []), map(float, w))),
                   "score_scale_no_prior": sc, "candidates": os.path.basename(a.candidates), "ppm": a.ppm}, f, indent=1)


def absent_report(test, sc, w):
    """Queries whose answer is not a candidate, simulated by removing the
    true structure: the top-1 probabilities they get, and the observed FDR
    of a mixture with a fraction `pi` of present answers when the
    probabilities are scaled by `pi` (`massmetab structures
    --present-probability`)."""
    present, absent = [], []
    for q in test:
        r, p1, ok = apply_ranker(q, sc, w)
        present.append((p1, ok))
        keep = np.arange(len(q["score"])) != q["true"]
        if keep.sum() == 0:
            continue
        z = sc * q["score"][keep].astype(np.float64) + q["prior"][keep].astype(np.float64) @ w
        z = np.exp(z - z.max())
        absent.append(z.max() / z.sum())
    absent = np.array(absent)
    print(f"answer absent (true structure removed, {len(absent)} queries): top-1 probability "
          f"median {np.median(absent):.3f}, >= 0.5 for {100 * np.mean(absent >= 0.5):.1f}%, >= 0.9 for {100 * np.mean(absent >= 0.9):.1f}%")
    print("| share present (pi) | scaled | estimated FDR | accepted | observed FDR |\n|---|---|---:|---:|---:|")
    for pi in [1.0, 0.8, 0.5]:
        n_abs = int(round(len(present) * (1 - pi) / pi))
        rows = [(p, ok) for p, ok in present] + [(p, False) for p in absent[:n_abs]]
        for scaled in ([False, True] if pi < 1 else [False]):
            p = np.array([r[0] for r in rows]) * (pi if scaled else 1)
            ok = np.array([r[1] for r in rows], float)
            o = np.argsort(-p)
            est = np.cumsum(1 - p[o]) / np.arange(1, len(p) + 1)
            obs = np.cumsum(1 - ok[o]) / np.arange(1, len(p) + 1)
            for t in [0.05, 0.1, 0.2]:
                k = int((est <= t).sum())
                if k:
                    print(f"| {pi} | {'yes' if scaled else 'no'} | {t} | {k} | {obs[k - 1]:.3f} |")
    sys.stdout.flush()


def cmd_fit(a):
    """Fit the ranker on components computed by the Rust ranking code
    (`examples/structure_eval.rs`): fingerprint log-likelihood under each
    candidate's formula, the share of the spectrum its formula explains,
    and the candidate prior. Validation and test spectra, one per
    structure, of structures in at least one database; candidates in at
    least one database. Writes OUT_DIR/ranker.json."""
    import json
    import subprocess
    import torch
    feat, skeys, fkeys, formulas, fp = load(a)
    c = read_mscand(a.candidates)
    names = c["prior_names"]
    key_idx = {}
    for i in range(c["n"]):
        key_idx.setdefault(cand_field(c, i, 0)[:14], i)
    in_db = c["prior"][:, 3:6].sum(1) > 0
    hold = holdout_keys(a.holdout) if a.holdout else set()
    folds = np.array([fold_of(k) for k in skeys])
    has_ion = feat["ion_counts"][:, 0] >= 0 if "ion_counts" in feat else np.ones(len(skeys), bool)
    rng = np.random.default_rng(1)
    qpath = os.path.join(a.out, "fit_queries.tsv")
    with open(qpath, "w") as f:
        for split, fold in [("validation", 1), ("test", 0)]:
            seen, n = set(), 0
            for r in rng.permutation(np.where((folds == fold) & has_ion)[0]):
                k = skeys[r]
                if k in seen or k in hold or k not in key_idx or not in_db[key_idx[k]]:
                    continue
                seen.add(k)
                f.write(f"{split}\t{r}\t{k}\n")
                n += 1
                if n >= a.n:
                    break
    comp = os.path.join(a.out, "fit_components.tsv")
    t = time.time()
    subprocess.run([a.bin, os.path.join(a.out, "model.bin"), a.candidates, os.path.join(a.data, "spectra.tsv"), qpath,
                    str(a.ppm), comp], check=True)
    print(f"ranked in {time.time() - t:.0f} s", file=sys.stderr)
    rows = {}
    with open(comp) as f:
        next(f)
        for line in f:
            sp, q, ci, tr, fpv, ex = line.split("\t")
            ci = int(ci)
            if not in_db[ci]:
                continue
            rows.setdefault((sp, int(q)), []).append((ci, int(tr), float(fpv), float(ex)))
    res = {"validation": [], "test": []}
    for (sp, q), v in rows.items():
        tr = [i for i, x in enumerate(v) if x[1]]
        if not tr:
            continue
        ci = np.array([x[0] for x in v])
        res[sp].append({"score": np.array([x[2] for x in v], np.float32), "true": tr[0],
                        "prior": np.concatenate([np.array([[x[3]] for x in v], np.float32),
                                                 np.asarray(c["prior"][ci], np.float32)], 1)})
    print(f"queries: validation {len(res['validation'])}, test {len(res['test'])}", file=sys.stderr)
    k = 1 + len(names)
    fits = {}
    for label, n in [("fingerprint", 0), ("fingerprint + explained", 1), ("fingerprint + explained + prior", k)]:
        sc, w = fit_ranker(res["validation"], n, torch)
        fits[label] = (sc, np.concatenate([w, np.zeros(k - n)]))
    # prior only: the fingerprint weight fixed at 0
    q0 = [dict(q, score=np.zeros_like(q["score"])) for q in res["validation"]]
    _, w = fit_ranker(q0, k, torch)
    fits["explained + prior"] = (0.0, w)
    for label, (sc, w) in fits.items():
        out = [apply_ranker(q, sc, w) for q in res["test"]]
        ranks = np.array([o[0] for o in out])
        ncand = np.array([len(q["score"]) for q in res["test"]])
        print(f"weights {label}: scale {sc:.4f}, " + ", ".join(f"{nm} {v:+.3f}" for nm, v in zip(["explained"] + names, w)))
        report(f"test, {label}", ranks, ncand)
        if label == "fingerprint + explained + prior":
            calibration([(o[1], o[2]) for o in out], f"test, {label}")
    sc, w = fits["fingerprint + explained + prior"]
    absent_report(res["test"], sc, w)
    with open(os.path.join(a.out, "ranker.json"), "w") as f:
        json.dump({"score_scale": sc, "explained_weight": float(w[0]), "prior": dict(zip(names, map(float, w[1:]))),
                   "candidates": os.path.basename(a.candidates), "ppm": a.ppm, "log_likelihood": True}, f, indent=1)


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
    q.add_argument("--mass", action="store_true", help="precursor mass embedding as input")
    q.add_argument("--per-structure", type=int, default=0, help="at most this many spectra per structure and epoch")
    q.add_argument("--formula", action="store_true", help="fragment subformulas and the precursor formula as input")
    q.add_argument("--formula-drop", type=float, default=0.1, help="fraction of training spectra without formula input")
    q = sp.add_parser("export")
    q.add_argument("out")
    q.add_argument("--data", help="training data directory, for reference logits (check.tsv)")
    q = sp.add_parser("evaluate")
    q.add_argument("data")
    q.add_argument("out")
    q.add_argument("candidates")
    q.add_argument("--holdout")
    q.add_argument("--ppm", type=float, default=5.0)
    q.add_argument("--n", type=int, default=4000, help="queries per split")
    q.add_argument("--device", default="cuda")
    q = sp.add_parser("fit")
    q.add_argument("data")
    q.add_argument("out")
    q.add_argument("candidates")
    q.add_argument("--bin", required=True, help="the structure_eval example binary")
    q.add_argument("--holdout")
    q.add_argument("--ppm", type=float, default=5.0)
    q.add_argument("--n", type=int, default=4000, help="queries per split")
    q = sp.add_parser("candidates")
    q.add_argument("out")
    q.add_argument("tsv", nargs="+")
    q.add_argument("--procs", type=int, default=24)
    a = p.parse_args()
    {"fingerprints": cmd_fingerprints, "featurize": cmd_featurize, "train": cmd_train, "export": cmd_export,
     "candidates": cmd_candidates, "evaluate": cmd_evaluate, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
