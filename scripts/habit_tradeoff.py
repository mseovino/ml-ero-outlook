"""Style trade-off table for the WPC-habit trim (informal, 2026-10-14; user decision aid, no adoption).

Same habit model H1 = P(WPC >= MRGL) as section 38 (LOMO). For thresholds X and caps c: cells >= 15% (Days 1-3) with
H1 < X are set to c. Cell-level effects (no event builds): philosophy-gap cells (Day 1 >= 25% where WPC 08Z had no
risk area), SLGT+/MDT+ cells per day vs WPC, demoted cells' verification, plain Brier and fair categorical BSS
(Days 1-3) on truth v2w and official masked UFVS.
    V2A_TAG=2run python -m scripts.habit_tradeoff   -> output/habit_tradeoff.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import lightgbm as lgb
import numpy as np

from ero import config as C

REPORT = C.OUTPUT / "habit_tradeoff.txt"


def main():
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import bss
    from scripts.habit_layer import PARAMS, ROUNDS, context, deployed_base, design
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    z = np.load(CACHE)
    yw_all, _ = truth_labels("ufvs_v2w_masked", z)
    yo_all = z["label"].astype(float)
    fr = frame()
    base_full = deployed_base(fr, z, yw_all)
    b = base_full[fr.k.values]
    nmax, share, n40 = context(fr, b)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    wcat = np.full(len(fr), -1, np.int16)
    for (v, d), idx in fr.groupby(["valid", "day"]).indices.items():
        w = W.get((int(v), int(d)))
        if w is not None:
            wcat[idx] = w[fr.iy.values[idx], fr.ix.values[idx]]
    month_k = (fr.valid // 100).to_numpy()
    H1 = np.full(len(fr), np.nan)
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (b >= 0.05) & (wcat >= 0)
        X = design(day, fr, b, nmax, share, n40, fr.region.values, fr.month.values)
        y = (wcat >= 1).astype(int)
        for mo in np.unique(month_k[dm]):
            tr, te = dm & (month_k != mo), dm & (month_k == mo)
            H1[te] = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), ROUNDS).predict(X[te])
        print(f"day {day} H1 done", flush=True)
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    m3 = (df.day <= 3).to_numpy() & np.isfinite(base_full)
    nd = fr.valid.nunique()
    d1 = (fr.day == 1).to_numpy()
    nowpc = wcat == 0
    yw, yo = yw_all[fr.k.values], yo_all[fr.k.values]
    ref = {}
    lines = ["Style trade-off: cells >= 15% (Days 1-3) where H1 = P(WPC draws >= MRGL) < X are capped at c.",
             f"Valid days {nd} (Jul 2025 - Oct 2026), out of sample. Gap = Day-1 cells >= 25% where WPC 08Z had no risk area.",
             "Brier = plain Brier of the first-guess probability vs truth, Days 1-3 (change vs current, %; + = worse).", ""]
    hdr = (f"{'cap':>4s} {'X':>4s} | {'gap cells':>9s} {'(verif v2w)':>11s} | {'SLGT+/day':>9s} {'MDT+/day':>8s} | "
           f"{'demoted/day':>11s} {'verif v2w':>9s} {'verif off':>9s} | {'Brier v2w':>9s} {'Brier off':>9s} | {'fBSS v2w':>8s} {'fBSS off':>8s}")
    lines.append(hdr)
    for cap in (0.14, 0.05):
        for X in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            arr = base_full.copy()
            dem = (fr.day <= 3).to_numpy() & (b >= 0.15) & np.isfinite(H1) & (H1 < X)
            arr[fr.k.values[dem]] = cap
            a = arr[fr.k.values]
            gap = d1 & nowpc & (a >= 0.25)
            slgt = ((fr.day <= 3).to_numpy() & (a >= 0.15)).sum() / nd / 3
            mdt = ((fr.day <= 3).to_numpy() & (a >= 0.40)).sum() / nd / 3
            bw = np.mean((arr[m3] - yw_all[m3]) ** 2)
            bo = np.mean((arr[m3] - yo_all[m3]) ** 2)
            fw = bss(fit_v20.cat_table(arr, yw_all, df, m3))
            fo = bss(fit_v20.cat_table(arr, yo_all, df, m3))
            if X == 0.0:
                ref = dict(bw=bw, bo=bo)
            lines.append(f"{cap:4.2f} {X:4.1f} | {gap.sum():9d} {yw[gap].mean() if gap.any() else float('nan'):11.2f} | {slgt:9.1f} {mdt:8.1f} | "
                         f"{dem.sum() / nd:11.1f} {yw[dem].mean() if dem.any() else float('nan'):9.3f} {yo[dem].mean() if dem.any() else float('nan'):9.3f} | "
                         f"{100 * (bw / ref['bw'] - 1):+8.2f}% {100 * (bo / ref['bo'] - 1):+8.2f}% | {fw:8.4f} {fo:8.4f}")
        lines.append("")
    wp = lambda lv: ((fr.day <= 3).to_numpy() & (wcat >= lv)).sum() / nd / 3
    lines.append(f"WPC 08Z for reference: SLGT+ {wp(2):.1f} cells/day/lead, MDT+ {wp(3):.1f}.")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
