"""Is the ML's lead over WPC sound? Two checks, everything drawn as categories (fair format), 2025 + 2026, Days 1-3.

1. Dumb baseline: GEFS 31-member probability of > 1 in (5x5 neighbourhood max) and member-mean QPF, isotonic-calibrated
   per lead with leave-one-month-out CV. If this alone rivals the ML, the ML's lead is "GEFS + calibration", not magic.
2. Report-only truth: flood/flash-flood LSRs + USGS only (no Stage IV anywhere). Our training labels and most of UFVS
   are Stage IV-based; if the ML still beats WPC here, it is predicting floods, not just heavy rain.
"""
import datetime as dt

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.isotonic import IsotonicRegression

from ero import config as C, gefs, grid, ufvs, verify

K = ["init", "day", "iy", "ix"]
THR = np.array([0.05, 0.15, 0.40, 0.70])
rng = np.random.default_rng(0)


def truth(path=None, layers=None):
    if path:
        z = np.load(C.PROCESSED / path)
        return dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    out = {}
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    for v in z["dates"].tolist():
        g = ufvs._rasterize_day(dt.datetime.strptime(str(v), "%Y%m%d").date(), layers)
        out[v] = g if g is not None else np.zeros((grid.NY, grid.NX), bool)
    return out


def gefs_baseline(df):
    p1, mq = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        c = gefs.load_cycle(dt.datetime.strptime(str(init), "%Y%m%d"), ext=False)
        fh = list(c["fhrs"])
        ii = [fh.index(f) for f in C.day_fhrs(int(day))]
        q = np.nan_to_num(c["mem_apcp"][:, ii].astype(np.float32)).sum(1)
        a = ndi.maximum_filter((q > 25.4).mean(0), size=5, mode="nearest")
        b = ndi.maximum_filter(q.mean(0), size=5, mode="nearest")
        p1[idx] = a[df.iy.values[idx], df.ix.values[idx]]
        mq[idx] = b[df.iy.values[idx], df.ix.values[idx]]
    return p1, mq


def lomo_isotonic(x, y, month):
    out = np.zeros(len(x))
    for m in np.unique(month):
        tr = month != m
        out[~tr] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x[tr], y[tr]).predict(x[~tr])
    return out


def cat_best(p, y, day):
    cat = np.searchsorted(THR, p, side="right")
    s = pd.Series(y).groupby([day, cat]).transform("mean").to_numpy()
    return s


def score(df, cols, label):
    y = df.label.to_numpy().astype(float)
    df = df.assign(clim=verify._climatology(df))
    for name, col in cols.items():
        df["e_" + name] = (df[col] - y) ** 2
    df["e_c"] = (df.clim - y) ** 2
    print(f"\n== {label}")
    for day, g in df.groupby("day"):
        per = g.groupby("valid")[[c for c in g if c.startswith("e_")]].sum()
        bss = {n: 1 - per["e_" + n].sum() / per.e_c.sum() for n in cols}
        days = per.index.to_numpy()
        bl = [days[i:i + 14] for i in range(0, len(days), 14)]
        wins = np.mean([(lambda s: s["e_ML"].sum() < s["e_WPC"].sum())(
            per.loc[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])]) for _ in range(1000)])
        print(f"  Day {day}: " + " | ".join(f"{n} {v:.3f}" for n, v in bss.items())
              + f" || ML beats WPC on {np.mean(per.e_ML < per.e_WPC):.0%} of days, P(ML>WPC overall) {wins:.0%}",
              flush=True)


def main():
    a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    b = pd.read_parquet(C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    base = pd.concat([a, b], ignore_index=True)
    base = base[base.wpc_cat >= 0].copy()
    base["p_ml"] = verify.smooth_oof(base)
    base["gefs_p1"], base["gefs_mq"] = gefs_baseline(base)
    for tname, U in (("masked full UFVS", truth("ufvs_v2_masked.npz")),
                     ("REPORTS ONLY (LSR flash + regular, USGS; no Stage IV)", truth(None, ["LSRFLASH", "LSRREG", "USGS"]))):
        df = base[base.valid.isin(list(U))].copy()
        lab = np.empty(len(df), np.int8)
        for v, idx in df.groupby("valid").indices.items():
            lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
        df["label"] = lab
        y = df.label.to_numpy().astype(float)
        day = df.day.to_numpy()
        month = (df.valid // 100).to_numpy()
        # dumb baseline: isotonic on a 1-D GEFS score (P>1in nbhd + small weight on mean QPF to break ties), LOMO
        x = df.gefs_p1.to_numpy() + 0.01 * np.minimum(df.gefs_mq.to_numpy() / 25.4, 5)
        base_p = np.zeros(len(df))
        for d in (1, 2, 3):
            m = day == d
            base_p[m] = lomo_isotonic(x[m], y[m], month[m])
        df["ML"] = cat_best(df.p_ml.to_numpy(), y, day)
        df["WPC"] = pd.Series(y).groupby([day, df.wpc_cat.to_numpy()]).transform("mean").to_numpy()
        df["GEFS_baseline"] = cat_best(base_p, y, day)
        for yr in ("2025", "2026"):
            sel = (df.valid // 10000).astype(str) == yr
            score(df[sel].copy(), {"ML": "ML", "WPC": "WPC", "GEFS_baseline": "GEFS_baseline"}, f"{tname}, {yr} (all as categories, best-case)")


if __name__ == "__main__":
    main()
