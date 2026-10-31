"""Section 72: reliability of the model probability (before any low-instability rule) in low-instability / below-FFG
regimes, in the forecaster's priority order (descriptive; rules: VALIDATION.md section 72).
    V2A_TAG=2run python -m scripts.rel72   -> output/rel72.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "rel72.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
BINS = ((0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 1.01))
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def boot(valid, y, n_draw=2000, seed=72):
    """5/95% of the observed frequency, 14-day block bootstrap over valid dates."""
    d = np.array([dt.datetime.strptime(str(int(v)), "%Y%m%d").toordinal() for v in valid]) // 14
    ub, inv = np.unique(d, return_inverse=True)
    ny = np.bincount(inv, weights=y, minlength=len(ub))
    nn = np.bincount(inv, minlength=len(ub)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ub), (n_draw, len(ub)))
    f = ny[pick].sum(1) / np.maximum(nn[pick].sum(1), 1)
    return np.quantile(f, 0.05), np.quantile(f, 0.95)


def verdict(n, nd, fc, lo, hi):
    if n < 30 or nd < 5:
        return "INSUFFICIENT"
    if hi < fc - 0.10:
        return "OVERCONFIDENT"
    if lo > fc + 0.10:
        return "UNDERCONFIDENT"
    if lo >= fc - 0.15 and hi <= fc + 0.15:
        return "CONSISTENT"
    return "INCONCLUSIVE"


def main():
    from scripts.cap71 import fa_rows
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    from scripts import hfa
    from scripts.early_detect import CACHE
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 72: reliability of the model probability before any low-instability rule (VALIDATION.md section 72).")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, _ = load("v10")
    assert (df.init.values == z["init"]).all()
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    k = fr.k.values
    p = pre[k]
    imp, _, _ = impact_labels(fr)
    fa = fa_rows(fr.valid.values, fr.iy.values, fr.ix.values)
    T = {"official UFVS": z["label"].astype(float)[k], "v2w": yw[k].astype(float),
         "impact (FFW+reports)": imp.astype(float), "expanded (+FA.W)": np.maximum(imp, fa).astype(float)}
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    wcat = np.full(len(fr), np.nan)
    for (v, d), idx in fr.groupby(["valid", "day"]).indices.items():
        g = W.get((int(v), int(d)))
        if g is not None:
            wcat[idx] = g[fr.iy.values[idx], fr.ix.values[idx]]
    wcat[wcat < 0] = np.nan

    cape = fr.cape_max.to_numpy(float)
    with np.errstate(invalid="ignore"):
        ratio = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
        R = (cape < 250) & (ratio < 0.5)
        F = (cape >= 500) & (ratio < 0.25)
    lat, lon = grid.LAT2D[fr.iy, fr.ix], grid.LON2D[fr.iy, fr.ix]
    reg = fr.region.to_numpy()
    day = fr.day.to_numpy()
    cool = np.isin(fr.month.to_numpy(), COOL)
    fin = np.isfinite(p)
    log(f"rows Days 1-3 {int(fin.sum())}; valid {fr.valid.min()}..{fr.valid.max()}; cool rows {int((fin & cool).sum())}; "
        f"regime R rows {int((fin & R).sum())} (finite CAPE+ratio {int((fin & np.isfinite(cape) & np.isfinite(ratio)).sum())}), F rows {int((fin & F).sum())}")

    area = {"north-central 40-49N 104-89W": (lat >= 40) & (lat <= 49) & (lon >= -104) & (lon <= -89),
            "CONUS": np.ones(len(fr), bool),
            "California (WEST, W of 117W)": (reg == "WEST") & (lon < -117),
            "interior SW 31-42N 117-102W": (lat >= 31) & (lat <= 42) & (lon >= -117) & (lon <= -102),
            "Florida/Gulf 24.5-31N 88-79.5W": (lat >= 24.5) & (lat <= 31) & (lon >= -88) & (lon <= -79.5)}
    rows = [("1", "Day 3", "north-central 40-49N 104-89W", "R", day == 3),
            ("1", "Days 1-3", "north-central 40-49N 104-89W", "R", day <= 3),
            ("1b", "Day 3", "CONUS", "R", day == 3),
            ("2", "Day 1", "California (WEST, W of 117W)", "R", day == 1),
            ("2", "Days 1-3", "California (WEST, W of 117W)", "R", day <= 3),
            ("3", "Day 1", "interior SW 31-42N 117-102W", "R", day == 1),
            ("3", "Days 1-3", "interior SW 31-42N 117-102W", "R", day <= 3),
            ("4", "Day 2", "Florida/Gulf 24.5-31N 88-79.5W", "F", day == 2),
            ("4", "Days 1-3", "Florida/Gulf 24.5-31N 88-79.5W", "F", day <= 3),
            ("4", "Day 2", "Florida/Gulf 24.5-31N 88-79.5W", "R", day == 2),
            ("5", "Day 2", "CONUS", "all", day == 2)]
    regime = {"R": R, "F": F, "all": np.ones(len(fr), bool), "R CAPE<50": R & (cape < 50), "R CAPE 50-250": R & (cape >= 50)}
    summary = []

    def table(base, label):
        log(f"\n  {label}")
        log(f"    {'bin':9s} {'cells':>6s} {'days':>5s} {'mean fc':>7s} | " + " | ".join(f"{t:>22s}" for t in T) + " | WPC SLGT+ / MDT+ issued")
        for lo, hi in BINS + ((0.40, 1.01),):
            m = base & (p >= lo) & (p < hi)
            n, nd = int(m.sum()), int(fr.valid[m].nunique())
            if n == 0:
                log(f"    {lo:.2f}-{min(hi, 1):.2f} n=0")
                continue
            fc = float(p[m].mean())
            cells = []
            for tn, y in T.items():
                o = float(y[m].mean())
                b5, b95 = boot(fr.valid.values[m], y[m])
                v = verdict(n, nd, fc, b5, b95)
                cells.append(f"{o:.3f} [{b5:.3f},{b95:.3f}] {v[:5]}")
                if (lo, hi) in ((0.40, 1.01), (0.25, 0.40)):
                    summary.append((label, f"{lo:.2f}+" if hi > 1 else f"{lo:.2f}-{hi:.2f}", tn, n, nd, fc, o, b5, b95, v))
            wc = wcat[m]
            ws = f"{np.nanmean(wc >= 2):.2f} / {np.nanmean(wc >= 3):.2f}" if np.isfinite(wc).any() else "n/a"
            tag = "40+ pooled" if (lo, hi) == (0.40, 1.01) else f"{lo:.2f}-{min(hi, 1):.2f}"
            log(f"    {tag:9s} {n:6d} {nd:5d} {fc:7.3f} | " + " | ".join(f"{c:>22s}" for c in cells) + f" | {ws}")

    for pr, lead, an, rg, dm in rows:
        for season, sm in (("cool Oct-May", cool), ("warm Jun-Sep (reported)", ~cool)):
            base = fin & dm & area[an] & regime[rg] & sm
            table(base, f"({pr}) {lead} | {an} | regime {rg} | {season}")
            if rg == "R" and season.startswith("cool"):
                for sub in ("R CAPE<50", "R CAPE 50-250"):
                    table(fin & dm & area[an] & regime[sub] & sm, f"({pr}) {lead} | {an} | regime {sub} | {season}")
    # reference: outside both regimes, cool, Days 1-3, CONUS
    table(fin & (day <= 3) & ~R & ~F & cool, "(ref) Days 1-3 | CONUS | outside R and F | cool Oct-May")

    log("\nVERDICTS (cool season rows; truth named in every row):")
    for s in summary:
        if "cool" in s[0]:
            log(f"  {s[0]:85s} bin {s[1]:9s} {s[2]:21s} n={s[3]:5d} days={s[4]:3d} fc {s[5]:.3f} obs {s[6]:.3f} [{s[7]:.3f},{s[8]:.3f}] -> {s[9]}")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
