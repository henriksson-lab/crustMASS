"""Quick sanity check: for each standard, is there a feature within PPM of
its expected m/z (any RT, and within RT_TOL seconds when the standard has an
RT), per run and tool. Not the benchmark score, just a smoke test.

usage: python standards_hits.py <bench_dir> [ppm=5] [rt_tol=30]
Reads <bench_dir>/standards.tsv (column mz, rt_s) and the per-run TSVs in
<bench_dir>/ours, ref/asari, ref/openms (column mz, rt; '#' lines skipped).
"""
import bisect
import csv
import glob
import os
import sys


def load(path):
    with open(path) as f:
        rows = csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t")
        pts = sorted((float(r["mz"]), float(r["rt"])) for r in rows)
    return pts


def hits(std, feats, ppm, rt_tol):
    mzs = [p[0] for p in feats]
    any_mz = with_rt = 0
    for mz, rt in std:
        tol = mz * ppm * 1e-6
        lo, hi = bisect.bisect_left(mzs, mz - tol), bisect.bisect_right(mzs, mz + tol)
        if hi > lo:
            any_mz += 1
            if rt is not None and any(abs(feats[k][1] - rt) <= rt_tol for k in range(lo, hi)):
                with_rt += 1
    return any_mz, with_rt


def main():
    b = sys.argv[1]
    ppm = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    rt_tol = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    std = [(float(r["mz"]), float(r["rt_s"]) if r.get("rt_s") else None)
           for r in csv.DictReader(open(os.path.join(b, "standards.tsv")), delimiter="\t")]
    print(f"{len(std)} standards; hits within {ppm} ppm (any RT / within {rt_tol} s of the published RT)")
    print("tool\trun\tfeatures\tany_rt\twith_rt")
    for tool, d in [("ours", "ours"), ("asari", "ref/asari"), ("openms", "ref/openms")]:
        for path in sorted(glob.glob(os.path.join(b, d, "*.tsv"))):
            feats = load(path)
            a, r = hits(std, feats, ppm, rt_tol)
            print(f"{tool}\t{os.path.basename(path)[:-4]}\t{len(feats)}\t{a}\t{r}")


if __name__ == "__main__":
    main()
