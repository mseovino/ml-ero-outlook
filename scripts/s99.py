"""Section 99a / 99b (post-hoc discovery after section 98): cool-season regional calibration; Day 1 HRRR multi-inch regime.
    V2A_TAG=2run python -m scripts.s99   -> output/s99.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid
from scripts.s95 import d2b
from scripts.s98b import Boot

REPORT = C.OUTPUT / "s99.txt"


def main():
    from scripts import hfa
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    out = open(REPORT, "w", encoding="utf-8")

    def log(s=""):
        out.write(s + "\n"); out.flush(); print(s, flush=True)
    log("Section 99a / 99b (VALIDATION.md section 99; post-hoc discovery).")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = d2b(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)
    k = fr.k.values
    f, yc = cur[k], yw[k].astype(float)
    lab, _, _ = impact_labels(fr)
    yi = lab.astype(float)
    ok = np.isfinite(f) & (fr.day.to_numpy() <= 3)
    mo = fr.month.to_numpy() % 100
    cool = np.isin(mo, (10, 11, 12, 1, 2, 3, 4, 5))
    grp = group_of(grid.LATS[fr.iy.values], grid.LONS[fr.ix.values])
    B = Boot(fr.valid.to_numpy())

    def row(m, label):
        if m.sum() < 50:
            return None
        oe = B.ratio(m, yc, f)
        yl = yi[m & (yc > 0)].mean() if (m & (yc > 0)).any() else np.nan
        flag = " HOT" if oe[0] < .85 and oe[2] < 1.0 and oe[3] >= 15 else ""
        log(f"  {label:30s} n {m.sum():7d} days {oe[3]:3d} | fcst {f[m].mean():.3f} cov {yc[m].mean():.3f} "
            f"(O/E {oe[0]:.2f} [{oe[1]:.2f}, {oe[2]:.2f}]) imp {yi[m].mean():.3f} yield {yl:.3f}{flag}")
        return oe
    log("\n99a. Oct-May valid days, Days 1-3, by region")
    flagged = []
    for g in sorted(set(grp[ok])):
        for cn, lo, hi in (("SLGT", .15, .40), ("MDT+", .40, 1.01), ("SLGT+", .15, 1.01)):
            oe = row(ok & cool & (grp == g) & (f >= lo) & (f < hi), f"{g} cool {cn}")
            if cn == "SLGT+" and oe is not None and oe[0] < .85 and oe[2] < 1.0 and oe[3] >= 15:
                flagged.append(g)
        for d in (1, 2, 3):
            row(ok & cool & (grp == g) & (f >= .15) & (fr.day.to_numpy() == d), f"{g} cool SLGT+ Day {d}")
    log("\n  for reference, Jun-Sep by region, SLGT+")
    for g in sorted(set(grp[ok])):
        row(ok & ~cool & (grp == g) & (f >= .15), f"{g} warm SLGT+")
    log(f"\nReading 99a: cool-season hot at SLGT+: {flagged if flagged else 'none'}")
    np.save(C.PROCESSED / "s99_flagged.npy", np.array(flagged))

    log("\n99b. Day 1, HRRR 24-h total x HRRR 1-h peak / FFG1")
    d1 = ok & (fr.day.to_numpy() == 1) & np.isfinite(fr.hrrr_tot.to_numpy(float)) & np.isfinite(fr.r_hrrr_pk1.to_numpy(float))
    tot = fr.hrrr_tot.to_numpy(float) / 25.4
    rr = fr.r_hrrr_pk1.to_numpy(float)
    for tn, lo, hi in (("<1in", 0, 1), ("1-2in", 1, 2), ("2-3in", 2, 3), (">=3in", 3, 99)):
        for cn, clo, chi in (("MRGL", .05, .15), ("SLGT", .15, .40), ("MDT+", .40, 1.01)):
            a = row(d1 & (tot >= lo) & (tot < hi) & (rr < .35) & (f >= clo) & (f < chi), f"HRRR {tn} rate<.35 {cn}")
            b = row(d1 & (tot >= lo) & (tot < hi) & (rr >= .35) & (f >= clo) & (f < chi), f"HRRR {tn} rate>=.35 {cn}")
            if a is not None and b is not None:
                ma = d1 & (tot >= lo) & (tot < hi) & (rr < .35) & (f >= clo) & (f < chi)
                mb = d1 & (tot >= lo) & (tot < hi) & (rr >= .35) & (f >= clo) & (f < chi)
                ia, ib = yi[ma].mean(), yi[mb].mean()
                log(f"      -> B2 impact freq low-rate {ia:.3f} vs high-rate {ib:.3f}: {'impact-poor' if ia < .7 * ib else 'not impact-poor'}")
    for cn, clo, chi in (("SLGT+", .15, 1.01),):
        for sn, sm in (("cool", cool), ("warm", ~cool)):
            row(d1 & (tot >= 2) & (rr < .35) & sm & (f >= clo), f"HRRR >=2in rate<.35 {sn} {cn}")
            row(d1 & (tot >= 2) & (rr >= .35) & sm & (f >= clo), f"HRRR >=2in rate>=.35 {sn} {cn}")
    out.close()


if __name__ == "__main__":
    main()
