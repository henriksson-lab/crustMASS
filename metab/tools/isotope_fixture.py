"""Isotope pattern reference values from pyopenms (BSD-3), for the unit
test in src/formula.rs.

Writes tests/data/isotope_fixture.txt: per formula and nominal shift k
(0..4), the probability from CoarseIsotopePatternGenerator and the mean
mass of the FineIsotopePatternGenerator peaks with that nominal shift
(fine pattern computed down to 1e-9 relative abundance).

Usage: python isotope_fixture.py > ../tests/data/isotope_fixture.txt
"""

import pyopenms as oms

FORMULAS = [
    "C6H12O6", "C6H5Cl", "C6H5Br", "CCl4", "C21H26N2S2", "C10H16N5O13P3",
    "C27H31N7OS", "C8H9IO", "C12H36O6Si6", "C17H19ClN2S", "C63H88CoN14O14P",
    "C50H71N13O12", "C2H6OS", "C9H8Br2Cl2O",
]
N = 5

print(f"# pyopenms {oms.__version__}: formula k coarse_probability fine_mean_mass")
for f in FORMULAS:
    if "Co" in f:
        continue
    ef = oms.EmpiricalFormula(f)
    coarse = oms.CoarseIsotopePatternGenerator(N)
    cd = ef.getIsotopeDistribution(coarse).getContainer()
    fine = oms.FineIsotopePatternGenerator(1e-9, False, False)
    fd = ef.getIsotopeDistribution(fine).getContainer()
    mono = ef.getMonoWeight()
    agg = [[0.0, 0.0] for _ in range(N)]
    for p in fd:
        k = round(p.getMZ() - mono)
        if 0 <= k < N:
            agg[k][0] += p.getIntensity()
            agg[k][1] += p.getIntensity() * p.getMZ()
    for k in range(N):
        prob = cd[k].getIntensity() if k < len(cd) else 0.0
        mean = agg[k][1] / agg[k][0] if agg[k][0] > 0 else 0.0
        print(f"{f}\t{k}\t{prob:.10g}\t{mean:.8f}")
