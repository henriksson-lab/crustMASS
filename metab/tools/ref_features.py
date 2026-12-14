"""Reference feature tables from OpenMS and asari, for scoring massmetab.

Run with the benchmark venv (uv pip install asari-metabolomics pyopenms):

  python ref_features.py openms <run.mzML> <out.tsv> [--ppm 10] [--noise 1e4] [--fwhm 5]
      OpenMS MassTraceDetection + ElutionPeakDetection + FeatureFindingMetabo
      on one centroided run. Parameters are printed and written as a
      '#'-comment header line.

  python ref_features.py asari <asari_output_dir> <out_dir>
      Split asari's aligned feature table (Feature_table.tsv, or
      export/full_Feature_table.tsv before asari 2) into one TSV per sample: rows where the sample's intensity is > 0, with
      khipu isotope/adduct annotation from Feature_annotation.tsv when present.
      Note asari's rtime is the aligned RT (reference sample's time axis), not
      the per-run apex.

Output columns: id, mz, rt, rt_start, rt_end, intensity, area, charge,
n_isotopes, isotopes (OpenMS: ';'-separated trace m/z), plus tool extras.
Times in seconds.
"""
import csv
import os
import sys


def openms(mzml, out, ppm=10.0, noise=1e4, fwhm=5.0):
    import pyopenms as oms

    exp = oms.MSExperiment()
    oms.MzMLFile().load(mzml, exp)
    exp.sortSpectra(True)
    ms1 = oms.MSExperiment()
    for s in exp:
        if s.getMSLevel() == 1:
            ms1.addSpectrum(s)
    ms1.updateRanges()

    mtd = oms.MassTraceDetection()
    p = mtd.getDefaults()
    p.setValue("mass_error_ppm", float(ppm))
    p.setValue("noise_threshold_int", float(noise))
    p.setValue("chrom_peak_snr", 3.0)
    p.setValue("min_trace_length", 3.0)
    mtd.setParameters(p)
    traces = list(mtd.run(ms1, 0))

    epd = oms.ElutionPeakDetection()
    q = epd.getDefaults()
    q.setValue("chrom_fwhm", float(fwhm))
    q.setValue("chrom_peak_snr", 3.0)
    q.setValue("width_filtering", "fixed")
    q.setValue("min_fwhm", 1.0)
    q.setValue("max_fwhm", 60.0)
    q.setValue("masstrace_snr_filtering", "false")
    epd.setParameters(q)
    split = list(epd.detectPeaks(traces))

    ffm = oms.FeatureFindingMetabo()
    r = ffm.getDefaults()
    r.setValue("isotope_filtering_model", "none")
    r.setValue("mz_scoring_13C", "true")
    r.setValue("remove_single_traces", "false")
    r.setValue("report_convex_hulls", "true")
    r.setValue("charge_lower_bound", 1)
    r.setValue("charge_upper_bound", 3)
    r.setValue("chrom_fwhm", float(fwhm))
    r.setValue("local_rt_range", 10.0)
    r.setValue("local_mz_range", 6.5)
    ffm.setParameters(r)
    fmap = oms.FeatureMap()
    ffm.run(split, fmap)

    def dump(params):
        return ",".join(f"{k.decode() if isinstance(k, bytes) else k}={params.getValue(k)}" for k in params.keys())

    header = (f"# pyopenms {oms.__version__}; input {os.path.basename(mzml)}; "
              f"MassTraceDetection[{dump(p)}]; ElutionPeakDetection[{dump(q)}]; FeatureFindingMetabo[{dump(r)}]")
    print(header, file=sys.stderr)
    print(f"{ms1.size()} MS1 spectra, {len(traces)} traces, {len(split)} elution peaks, {fmap.size()} features",
          file=sys.stderr)
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        f.write(header + "\n")
        w.writerow(["id", "mz", "rt", "rt_start", "rt_end", "intensity", "area", "charge", "n_isotopes",
                    "isotopes", "fwhm", "quality"])
        for i, ft in enumerate(fmap, 1):
            hulls = ft.getConvexHulls()
            rts = [pt[0] for h in hulls[:1] for pt in h.getHullPoints()]
            mzs = ft.getMetaValue("masstrace_centroid_mz") if ft.metaValueExists("masstrace_centroid_mz") else []
            ntr = ft.getMetaValue("num_of_masstraces") if ft.metaValueExists("num_of_masstraces") else len(mzs)
            fw = ft.getMetaValue("FWHM") if ft.metaValueExists("FWHM") else ""
            w.writerow([i, f"{ft.getMZ():.6f}", f"{ft.getRT():.2f}",
                        f"{min(rts):.2f}" if rts else "", f"{max(rts):.2f}" if rts else "",
                        f"{ft.getIntensity():.6g}", f"{ft.getIntensity():.6g}", ft.getCharge(), ntr,
                        ";".join(f"{m:.5f}" for m in mzs), fw, f"{ft.getOverallQuality():.4g}"])


def asari(asari_dir, out_dir):
    ft = os.path.join(asari_dir, "export", "full_Feature_table.tsv")
    if not os.path.exists(ft):  # asari >= 2: one table at the top level
        ft = os.path.join(asari_dir, "Feature_table.tsv")
    rows = list(csv.DictReader(open(ft), delimiter="\t"))
    fixed = ["id_number", "mz", "rtime", "rtime_left_base", "rtime_right_base", "parent_masstrack_id",
             "peak_area", "cSelectivity", "goodness_fitting", "snr", "detection_counts"]
    samples = [c for c in rows[0].keys() if c not in fixed]
    ann = {}
    fa = os.path.join(asari_dir, "Feature_annotation.tsv")
    if os.path.exists(fa):
        for a in csv.DictReader(open(fa), delimiter="\t"):
            fid = a.get("[peak]id_number") or a.get("id_number")
            if fid:
                ann[fid] = (a.get("isotope", ""), a.get("modification", ""), a.get("empCpd", ""))
    os.makedirs(out_dir, exist_ok=True)
    for s in samples:
        name = s[:-5] if s.lower().endswith(".mzml") else s
        path = os.path.join(out_dir, f"{name}.tsv")
        n = 0
        with open(path, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["id", "mz", "rt", "rt_start", "rt_end", "intensity", "area", "charge", "n_isotopes",
                        "isotopes", "snr", "goodness_fitting", "cSelectivity", "detection_counts", "isotope",
                        "modification", "empCpd"])
            for r in rows:
                v = float(r[s] or 0)
                if v <= 0:
                    continue
                iso, mod, cpd = ann.get(r["id_number"], ("", "", ""))
                charge = 1 if iso or mod else ""
                w.writerow([r["id_number"], r["mz"], r["rtime"], r["rtime_left_base"], r["rtime_right_base"],
                            f"{v:.6g}", f"{v:.6g}", charge, "", "", r["snr"], r["goodness_fitting"],
                            r["cSelectivity"], r["detection_counts"], iso, mod, cpd])
                n += 1
        print(f"{name}: {n} features -> {path}", file=sys.stderr)


def main():
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "openms":
        kw = {}
        rest = a[3:]
        for k, v in zip(rest[::2], rest[1::2]):
            kw[k.lstrip("-")] = float(v)
        openms(a[1], a[2], **kw)
    elif len(a) == 3 and a[0] == "asari":
        asari(a[1], a[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
