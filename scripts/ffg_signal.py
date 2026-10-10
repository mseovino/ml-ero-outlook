"""Does FFG explain where v1.2 is wrong? (diagnostic before any v1.5 work; uses the fit year only)

v1.2 leave-one-month-out calibrated predictions on the fit period (Jul 2025 - Jun 2026; the held-back months are not
touched). Within forecast bins and regions (West / Southeast / Rest; section-22 groups), cells are split into terciles
of (a) 6-h FFG from the init day's 00Z mosaic and (b) AIGEFS mean peak 6-h rain / 6-h FFG. If observed frequency
differs across terciles at the same forecast, FFG carries information v1.2 lacks, and the sign shows which way a
v1.5 would move each region.
    python -m scripts.ffg_signal     -> output/ffg_signal.txt
"""
import datetime as dt

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ero import config as C, ffg, grid
from scripts.fit_v12 import FIT_END, fit, load
from scripts.fit_v12_addons import addon_matrix
from scripts.fit_v12r import group_of

BINS = [(0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 1.01)]


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    fitp = (df.init <= FIT_END).to_numpy()
    month = (df.valid // 100).to_numpy()
    cal = np.full(len(df), np.nan)
    for day in (1, 2, 3, 4, 5):
        fp = (df.day == day).to_numpy() & fitp
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        cal[fp] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp]).predict(oof[fp])
    f6 = np.full(len(df), np.nan)
    peak = np.full(len(df), np.nan)
    for init, idx in df.groupby("init").indices.items():
        d = dt.datetime.strptime(str(init), "%Y%m%d").date()
        z = ffg.load(d)
        iy, ix = df.iy.values[idx], df.ix.values[idx]
        if z is not None:
            f6[idx] = z["ffg6"][iy, ix]
        p = C.PROCESSED / "v14_inputs" / f"{init}.npz"
        if p.exists():
            with np.load(p) as v:
                for day, j in df.iloc[idx].groupby("day").indices.items():
                    peak[idx[j]] = v[f"{int(day)}_ag_peak6"][iy[j], ix[j]] * 25.4
    ratio = peak / f6
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    reg = np.where(grp == "WEST", "West", np.where(grp == "SE", "Southeast", "Rest"))
    use = fitp & np.isfinite(cal) & np.isfinite(f6)
    lines = [f"rows with FFG: {use.sum()} of {fitp.sum()} fit-period rows "
             f"({len(set(df.init.values[use]))} inits)"]
    for name, var in (("6-h FFG", f6), ("AIGEFS peak 6-h / 6-h FFG", ratio)):
        lines.append(f"\n=== split by {name} (terciles within region, among cells forecast >= 5%) ===")
        for r in ("West", "Southeast", "Rest"):
            R = use & (reg == r) & np.isfinite(var)
            base = R & (cal >= 0.05)
            if base.sum() < 100:
                continue
            q1, q2 = np.quantile(var[base], [1 / 3, 2 / 3])
            lines.append(f"{r}: tercile cuts {q1:.2f} / {q2:.2f}" + (" mm" if name == "6-h FFG" else ""))
            for lo, hi in BINS:
                parts = []
                for tn, T in (("low", var < q1), ("mid", (var >= q1) & (var < q2)), ("high", var >= q2)):
                    k = R & T & (cal >= lo) & (cal < hi)
                    parts.append(f"{tn}: fc {cal[k].mean():.2f} obs {y[k].mean():.2f} (n={k.sum()}, "
                                 f"{len(set(df.valid.values[k]))}d)" if k.sum() >= 30 else f"{tn}: n<30")
                lines.append(f"   forecast {int(lo * 100)}-{int(min(hi, 1) * 100)}%: " + " | ".join(parts))
    text = "\n".join(lines)
    print(text)
    (C.OUTPUT / "ffg_signal.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
