"""Desk diagnostic (2026-10-23; descriptive, no live decision): where does the cool-season West excess come from?
Days 1-3, out of sample 2025-07-02..2026-10-04. Mean forecast vs observed rate (official masked UFVS, v2w, impact =
FFW + UFVS reports) by region/season and by GEFS CAPE (ingr_inputs <day>_cape_max) and GEFS 5-member mean 24-h QPF
(sev5_inputs <day>_g5_mean24_in) bins, for each layer: v1.0 base (smoothed), v1.2, v2.0 (deployed chain, section 49
"current"). Motivated by the 2026-10-21 Day 1 case (AZ MDT driven by GEFS CAPE; low-CAPE Four Corners rain missed).
    V2A_TAG=2run python -m scripts.west_heat_check   -> output/west_heat_check.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "west_heat_check.txt"


def main():
    from scripts import fit_v12
    from scripts.early_detect import CACHE
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    z = np.load(CACHE)
    cur = np.load(C.PROCESSED / "early_detect_preds_s49_current.npz")["p_v20"].astype(float)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    sel = np.flatnonzero((z["day"] <= 3) & np.isfinite(cur))
    cape = np.full(len(z["day"]), np.nan); qpf = np.full(len(z["day"]), np.nan)
    for init, j in pd.Series(sel).groupby(z["init"][sel]).indices.items():
        rows = sel[j]
        fi, fs = C.PROCESSED / "ingr_inputs" / f"{init}.npz", C.PROCESSED / "sev5_inputs" / f"{init}.npz"
        a = np.load(fi) if fi.exists() else None
        b = np.load(fs) if fs.exists() else None
        for d in (1, 2, 3):
            r = rows[z["day"][rows] == d]
            if a is not None and f"{d}_cape_max" in a.files:
                cape[r] = a[f"{d}_cape_max"][z["iy"][r], z["ix"][r]]
            if b is not None and f"{d}_g5_mean24_in" in b.files:
                qpf[r] = b[f"{d}_g5_mean24_in"][z["iy"][r], z["ix"][r]]
    T = pd.DataFrame({"day": z["day"][sel], "m": (z["valid"][sel] // 100) % 100, "cape": cape[sel], "qpf": qpf[sel],
                      "grp": group_of(grid.LATS[z["iy"][sel]], grid.LONS[z["ix"][sel]]),
                      "base": df.p_base.values[sel], "v12": z["p_v12"][sel], "v20": cur[sel],
                      "off": z["label"][sel] > 0, "v2w": yw[sel] > 0, "imp": imp[sel] > 0})
    T["season"] = np.where(T.m.isin([6, 7, 8, 9]), "warm", "cool")
    T["west"] = np.where(T.grp == "WEST", "WEST", "rest")
    T["cape_bin"] = pd.cut(T.cape, [-1, 100, 300, 700, 1500, 1e6], labels=["<100", "100-300", "300-700", "700-1500", ">=1500"])
    T["qpf_bin"] = pd.cut(T.qpf, [-1, 0.25, 0.5, 1.0, 2.0, 1e6], labels=["<0.25in", "0.25-0.5", "0.5-1", "1-2", ">=2"])
    lines = ["West heat check (descriptive). Mean forecast / observed rate (official, v2w, impact); ratio v2.0 / v2w.",
             f"rows {len(T):,}; CAPE known {T.cape.notna().mean():.0%}, QPF known {T.qpf.notna().mean():.0%}"]

    def block(title, g):
        lines.append(f"\n{title}")
        lines.append(f"  {'bin':22s} {'cells':>9s} {'base':>6s} {'v1.2':>6s} {'v2.0':>6s} | {'off':>6s} {'v2w':>6s} {'imp':>6s} | v2.0/v2w  v2.0>=15%: n, v2w rate")
        for k, s in g:
            if len(s) < 500:
                continue
            hot = s[s.v20 >= 0.15]
            lines.append(f"  {str(k):22s} {len(s):9,d} {s.base.mean():6.3f} {s.v12.mean():6.3f} {s.v20.mean():6.3f} | {s.off.mean():6.3f} "
                         f"{s.v2w.mean():6.3f} {s.imp.mean():6.3f} | {s.v20.mean() / max(s.v2w.mean(), 1e-6):6.2f}   "
                         f"{len(hot):7,d}, {hot.v2w.mean() if len(hot) else float('nan'):.3f} (fc {hot.v20.mean() if len(hot) else float('nan'):.3f})")
    block("Region x season", T.groupby(["west", "season"], observed=True))
    for w in ("WEST", "rest"):
        for s in ("cool", "warm"):
            U = T[(T.west == w) & (T.season == s)]
            block(f"{w} {s}: by GEFS CAPE max (J/kg)", U.groupby("cape_bin", observed=True))
            block(f"{w} {s}: by GEFS 5-member mean 24-h QPF", U.groupby("qpf_bin", observed=True))
    U = T[(T.west == "WEST") & (T.season == "cool")]
    block("WEST cool: QPF x CAPE (QPF 0.5-1 in only)", U[U.qpf_bin == "0.5-1"].groupby("cape_bin", observed=True))
    block("WEST cool: QPF x CAPE (QPF >= 1 in)", U[U.qpf >= 1.0].groupby("cape_bin", observed=True))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
