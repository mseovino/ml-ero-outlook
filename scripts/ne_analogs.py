"""Northeast low-rate analogs (informal diagnostic, 2026-10-13; no model change).

Question: on cells that looked like N New England on 2026-10-13 Day 1 (widespread 1-1.5 in, HRRR peak rates well under
FFG, low CAPE), how often did the masked UFVS verify, versus what v2.0 / v1.2 said out-of-sample?
  - observed ~ forecast  -> the truth agrees with the model; a model fix cannot get to 5%
  - observed << forecast -> the inputs separate the regime but the stack under-uses them; fixable (recalibration etc.)
Uses the out-of-sample prediction cache (fit-period leave-one-month-out + held-back) from scripts/early_detect.py.
    python -m scripts.ne_analogs   -> output/ne_analogs.txt
"""
import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts.fit_v12r import group_of

REPORT = C.OUTPUT / "ne_analogs.txt"
V20 = ["p_hrrr", "hrrr_tot", "hrrr_pk1", "r_hrrr_pk1", "r_hrrr_pk3", "r_hrrr_tot", "r_aifs_pk6", "r_ag_pk6", "ffg6"]
ING = ["cape_max", "corfidi", "peak_frac", "pwat_mean", "cl_speed"]


def frame():
    z = np.load(C.PROCESSED / "early_detect_preds.npz")
    df = pd.DataFrame({k: z[k] for k in ("init", "day", "valid", "iy", "ix", "label", "p_v12", "p_v20", "p_v20l")})
    df["k"] = np.arange(len(df))  # row in the prediction cache
    df = df[(df.day <= 3) & np.isfinite(df.p_v20)].reset_index(drop=True)
    A = {k: np.full(len(df), np.nan, np.float32) for k in V20 + ING}
    for init, idx in df.groupby("init").indices.items():
        pv, pi = C.PROCESSED / "v20_inputs_2run" / f"{init}.npz", C.PROCESSED / "ingr_inputs" / f"{init}.npz"
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows = idx[j]
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            for path, names in ((pv, V20), (pi, ING)):
                if not path.exists():
                    continue
                f = np.load(path)
                for k in names:
                    if f"{day}_{k}" in f.files:
                        A[k][rows] = f[f"{day}_{k}"][iy, ix]
    for k, v in A.items():
        df[k] = v
    df["region"] = group_of(grid.LAT2D, grid.LON2D)[df.iy, df.ix]
    df["month"] = (df.valid // 100) % 100
    return df


def summ(q, label):
    if len(q) == 0:
        return f"   {label:58s} n=0"
    return (f"   {label:58s} cells {len(q):6d} days {q.valid.nunique():4d}: v2.0 {q.p_v20.mean():.3f}  "
            f"v1.2 {q.p_v12.mean():.3f}  observed {q.label.mean():.3f}")


def main():
    df = frame()
    lines = ["Northeast low-rate analogs (Day 1 unless noted; out-of-sample v2.0 / v1.2 vs masked UFVS cell labels)."]
    d1 = df[(df.day == 1) & np.isfinite(df.p_hrrr)]
    mid = d1[(d1.p_v20 >= 0.12) & (d1.p_v20 < 0.40)]
    lines.append(f"\nA. Cells where v2.0 said 12-40% (n={len(mid)}), split by HRRR peak 1-h rate / FFG 1-h:")
    for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.0), (1.0, 9)):
        lines.append(summ(mid[(mid.r_hrrr_pk1 >= lo) & (mid.r_hrrr_pk1 < hi)], f"rate/FFG1 {lo:.2f}-{hi:.2f}"))
    lines.append("   ... split by Stage A HRRR probability:")
    for lo, hi in ((0, .05), (.05, .10), (.10, .20), (.20, .40), (.40, 1.01)):
        lines.append(summ(mid[(mid.p_hrrr >= lo) & (mid.p_hrrr < hi)], f"p_hrrr {lo:.2f}-{hi:.2f}"))
    lines.append("   ... split by GEFS max CAPE (J/kg):")
    for lo, hi in ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 1e5)):
        lines.append(summ(mid[(mid.cape_max >= lo) & (mid.cape_max < hi)], f"CAPE {lo:.0f}-{hi:.0f}"))
    like = (d1.p_v20 >= 0.12) & (d1.p_hrrr < 0.10) & (d1.r_hrrr_pk1 < 0.5) & (d1.r_hrrr_pk3 < 0.35) & (d1.cape_max < 500) \
        & (d1.hrrr_tot >= 20)
    an = d1[like]
    lines.append("\nB. Analogs of 2026-10-13 N New England (v2.0 >= 12%, Stage A < 10%, peak 1-h < 0.5 FFG1, peak 3-h"
                 " < 0.35 FFG3, CAPE < 500, HRRR total >= 20 mm):")
    lines.append(summ(an, "all regions"))
    for reg, q in an.groupby("region"):
        lines.append(summ(q, f"region {reg}"))
    lines.append(summ(an[an.month.isin([10, 11, 12, 1, 2, 3, 4])], "Oct-Apr"))
    lines.append(summ(an[an.month.isin([5, 6, 7, 8, 9])], "May-Sep"))
    ne = an[an.region == "NE"]
    if len(ne):
        lines.append("   NE analog days (valid: cells, mean v2.0, observed fraction):")
        for v, q in ne.groupby("valid"):
            lines.append(f"      {v}: {len(q):3d} cells, v2.0 {q.p_v20.mean():.2f}, observed {q.label.mean():.2f}")
    # same box without the rate conditions, to show what the rate conditions buy
    base = d1[(d1.p_v20 >= 0.12) & (d1.hrrr_tot >= 20) & (d1.cape_max < 500)]
    lines.append(summ(base, "same but NO rate conditions (v2.0>=12%, tot>=20mm, CAPE<500)"))
    lines.append(summ(base[~like.loc[base.index]], "   ... of which NOT low-rate"))
    for day in (2, 3):
        dd = df[(df.day == day) & (df.p_v20 >= 0.12) & (df.p_v20 < 0.40)]
        lines.append(f"\nC. Day {day}, v2.0 12-40% (n={len(dd)}): split by AIFS / AIGEFS peak 6-h over FFG 6-h and CAPE")
        for lo, hi in ((0, .25), (.25, .5), (.5, 1.0), (1.0, 9)):
            lines.append(summ(dd[(dd.r_ag_pk6 >= lo) & (dd.r_ag_pk6 < hi)], f"AIGEFS pk6/FFG6 {lo:.2f}-{hi:.2f}"))
        for lo, hi in ((0, .25), (.25, .5), (.5, 1.0), (1.0, 9)):
            lines.append(summ(dd[(dd.r_aifs_pk6 >= lo) & (dd.r_aifs_pk6 < hi)], f"AIFS pk6/FFG6 {lo:.2f}-{hi:.2f}"))
        lo_ = dd[(dd.r_ag_pk6 < 0.5) & (dd.r_aifs_pk6 < 0.5) & (dd.cape_max < 500)]
        lines.append(summ(lo_, "both < 0.5 FFG6 and CAPE < 500"))
        lines.append(summ(lo_[lo_.region == "NE"], "   ... NE"))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
