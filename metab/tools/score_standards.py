#!/usr/bin/env python3
"""Score feature tables against known standards (MTBLS733 layout).

Usage: score_standards.py <bench_dir> [--ppm 5] [--rt 15] [--out report.md]

<bench_dir> holds standards.tsv (columns name, mz, rt_s, group, sb_over_sa)
and per-run feature tables for each tool:
  ours/<run>.tsv          massmetab features (area column 'area')
  ref/openms/<run>.tsv    OpenMS FeatureFinderMetabo ('area')
  ref/asari/<run>.tsv     asari, split per run ('intensity' is the area)
optionally ours_align/matrix.tsv (massmetab align; area:<run> columns) and
asari's aligned table (ref/asari/project/Feature_table.tsv).

Runs SA1..SA5 and SB1..SB5. For every standard and run, the feature within
--ppm of the standard's m/z and --rt seconds of its published RT, nearest in
RT, is the hit. Measures per tool:
  - recall: standards hit, per run (mean) and in all runs;
  - RT error: median and 95th percentile |apex - published RT|;
  - m/z error: median ppm;
  - redundancy: features within --ppm and --rt of a standard, per hit;
  - CV of the area over the five replicates of each mixture, for the
    standards at equal concentration (median);
  - fold change: for the standards whose SB:SA ratio is known, the log2 of
    mean(SB) / mean(SA) against the expected log2 ratio: Pearson r, median
    absolute error, and the fraction within 2-fold of truth.
Only the standard library of Python is used.
"""

import argparse
import bisect
import csv
import glob
import math
import os
import statistics as st

RUNS = [f"S{m}{i}" for m in "AB" for i in range(1, 6)]


def rows(path):
    with open(path) as f:
        lines = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def per_run_table(path, area_col):
    out = []
    for r in rows(path):
        out.append((float(r["mz"]), float(r["rt"]), float(r[area_col] or 0)))
    out.sort()
    return out


class Indexed:
    def __init__(self, feats):
        self.feats = feats
        self.mzs = [f[0] for f in feats]

    def match(self, mz, rt, ppm, rt_tol):
        tol = mz * ppm * 1e-6
        i = bisect.bisect_left(self.mzs, mz - tol)
        best, n = None, 0
        while i < len(self.feats) and self.feats[i][0] <= mz + tol:
            d = abs(self.feats[i][1] - rt)
            if d <= rt_tol:
                n += 1
                if best is None or d < abs(best[1] - rt):
                    best = self.feats[i]
            i += 1
        return best, n


def aligned_table(path, mz_col, rt_col, area_cols):
    """Aligned matrix: list of (mz, rt, {run: area})."""
    out = []
    for r in rows(path):
        areas = {}
        for run, col in area_cols.items():
            v = r.get(col, "")
            areas[run] = float(v) if v not in ("", None) else 0.0
        out.append((float(r[mz_col]), float(r[rt_col]), areas))
    out.sort(key=lambda x: x[0])
    return out


def quant_measures(stds, area_of):
    """area_of(std) -> {run: area or None}. CV and fold-change measures."""
    cvs, fc = [], []
    for s in stds:
        a = area_of(s)
        if a is None:
            continue
        sa = [a[r] for r in RUNS[:5] if a.get(r)]
        sb = [a[r] for r in RUNS[5:] if a.get(r)]
        if s["group"] != "differential":
            for g in (sa, sb):
                if len(g) == 5 and st.mean(g) > 0:
                    cvs.append(st.stdev(g) / st.mean(g))
        elif len(sa) >= 3 and len(sb) >= 3 and s["sb_over_sa"]:
            exp = math.log2(float(s["sb_over_sa"]))
            obs = math.log2(st.mean(sb) / st.mean(sa))
            fc.append((exp, obs))
    res = {"cv_median": st.median(cvs) if cvs else float("nan"), "cv_n": len(cvs), "fc_n": len(fc)}
    if len(fc) >= 3:
        xs, ys = [x for x, _ in fc], [y for _, y in fc]
        mx, my = st.mean(xs), st.mean(ys)
        sxy = sum((x - mx) * (y - my) for x, y in fc)
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        res["fc_r"] = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")
        res["fc_mae"] = st.median(abs(y - x) for x, y in fc)
        res["fc_within2"] = sum(abs(y - x) <= 1 for x, y in fc) / len(fc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--ppm", type=float, default=5.0)
    ap.add_argument("--rt", type=float, default=15.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    b = a.bench
    stds = rows(os.path.join(b, "standards.tsv"))
    for s in stds:
        s["mz"] = float(s["mz"])
        s["rt_s"] = float(s["rt_s"])

    tools = {
        "ours": (os.path.join(b, "ours"), "area"),
        "openms": (os.path.join(b, "ref", "openms"), "area"),
        "asari": (os.path.join(b, "ref", "asari"), "intensity"),
    }
    lines = []
    lines.append(f"Standards: {len(stds)}; tolerance {a.ppm} ppm, {a.rt} s of the published RT.\n")
    lines.append("| tool | features/run | recall/run | in all 10 | RT err med / p95 (s) | ppm err med | candidates/hit | CV med (n) | FC r | FC med abs err (log2) | FC within 2x (n) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for tool, (d, area_col) in tools.items():
        tabs = {}
        for run in RUNS:
            p = os.path.join(d, run + ".tsv")
            if os.path.exists(p):
                tabs[run] = Indexed(per_run_table(p, area_col))
        if len(tabs) < len(RUNS):
            lines.append(f"| {tool} | missing runs: {sorted(set(RUNS) - set(tabs))} |")
            continue
        hits = {}
        rt_err, ppm_err, cands = [], [], []
        for k, s in enumerate(stds):
            for run, t in tabs.items():
                f, n = t.match(s["mz"], s["rt_s"], a.ppm, a.rt)
                if f is not None:
                    hits[(k, run)] = f
                    rt_err.append(abs(f[1] - s["rt_s"]))
                    ppm_err.append((f[0] - s["mz"]) / s["mz"] * 1e6)
                    cands.append(n)
        recall_run = st.mean(sum((k, r) in hits for k in range(len(stds))) for r in RUNS) / len(stds)
        all10 = sum(all((k, r) in hits for r in RUNS) for k in range(len(stds)))
        rt_err.sort()
        q = quant_measures(
            [dict(s, _k=k) for k, s in enumerate(stds)],
            lambda s: {r: hits[(s["_k"], r)][2] for r in RUNS if (s["_k"], r) in hits},
        )
        nfeat = st.mean(len(t.feats) for t in tabs.values())
        lines.append(
            f"| {tool} | {nfeat:.0f} | {recall_run:.3f} | {all10} | {st.median(rt_err):.1f} / {rt_err[int(0.95 * len(rt_err))]:.1f} | "
            f"{st.median(ppm_err):.2f} | {st.mean(cands):.2f} | {q['cv_median']:.3f} ({q['cv_n']}) | {q.get('fc_r', float('nan')):.3f} | "
            f"{q.get('fc_mae', float('nan')):.2f} | {q.get('fc_within2', float('nan')):.2f} ({q['fc_n']}) |"
        )

    # aligned tables: one row per consensus, areas per run (gap-filled for ours)
    aligned = []
    m = os.path.join(b, "ours_align", "matrix.tsv")
    if os.path.exists(m):
        hdr = rows(m)[0].keys()
        cols = {r: next(c for c in hdr if c.startswith("area:") and c.endswith(r)) for r in RUNS}
        aligned.append(("ours aligned + gap filled", aligned_table(m, "mz", "rt", cols)))
    asari_tabs = glob.glob(os.path.join(b, "ref", "asari", "project", "Feature_table.tsv"))
    asari_tabs += glob.glob(os.path.join(b, "ref", "asari", "project", "*", "preferred_Feature_table.tsv"))
    for p in asari_tabs:
        hdr = rows(p)[0].keys()
        cols = {}
        for r in RUNS:
            c = [h for h in hdr if h == r or h.startswith(r + ".") or h.startswith(r + "_")]
            if c:
                cols[r] = c[0]
        if len(cols) == len(RUNS):
            aligned.append(("asari aligned", aligned_table(p, "mz", "rtime", cols)))
    if aligned:
        lines.append("\nAligned tables (one consensus per standard: nearest in RT within the tolerances):\n")
        lines.append("| table | consensus rows | standards found | with area in all 10 | CV med (n) | FC r | FC med abs err (log2) | FC within 2x (n) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for name, tab in aligned:
            mzs = [x[0] for x in tab]
            found = {}
            for k, s in enumerate(stds):
                tol = s["mz"] * a.ppm * 1e-6
                i = bisect.bisect_left(mzs, s["mz"] - tol)
                best = None
                while i < len(tab) and tab[i][0] <= s["mz"] + tol:
                    if abs(tab[i][1] - s["rt_s"]) <= a.rt and (best is None or abs(tab[i][1] - s["rt_s"]) < abs(best[1] - s["rt_s"])):
                        best = tab[i]
                    i += 1
                if best is not None:
                    found[k] = best
            full = sum(all(v[2][r] > 0 for r in RUNS) for v in found.values())
            q = quant_measures(
                [dict(s, _k=k) for k, s in enumerate(stds)],
                lambda s: ({r: v for r, v in found[s["_k"]][2].items() if v > 0} if s["_k"] in found else None),
            )
            lines.append(
                f"| {name} | {len(tab)} | {len(found)} | {full} | {q['cv_median']:.3f} ({q['cv_n']}) | {q.get('fc_r', float('nan')):.3f} | "
                f"{q.get('fc_mae', float('nan')):.2f} | {q.get('fc_within2', float('nan')):.2f} ({q['fc_n']}) |"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
