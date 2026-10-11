"""How does v1.2 do against WPC on the BIG days? (out of sample; masked full UFVS; Days 1-3)

v1.2 predictions: leave-one-month-out on the fit year (Jul 2025 - Jun 2026) + fit-period model on the held-back
months (Jul - Oct 2026) -> every row out of sample. WPC = 08Z issuance.
Big-day sets per lead: (a) WPC issued MDT+; (b) verified land coverage in the top 10% of days; (c) ML >= 55% somewhere.
Per set: day-paired Brier (ML continuous, WPC nominal and WPC best-case per category), share of days ML better, and
how the high-end areas verified (cells >= 40% / WPC MDT+, coverage and size), plus where verified cells were placed
(category each forecast gave them).
    python -m scripts.big_days
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C
from ero.verify import WPC_NOMINAL
from scripts.fit_v12 import FIT_END, HOLD_START, fit, load
from scripts.fit_v12_addons import addon_matrix

THR = np.array([0.05, 0.15, 0.40, 0.70])


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    fitp = (df.init <= FIT_END).to_numpy()
    hold = (df.init >= HOLD_START).to_numpy()
    month = (df.valid // 100).to_numpy()
    p = np.full(len(df), np.nan)
    for day in (1, 2, 3):
        d = (df.day == day).to_numpy()
        fp = d & fitp
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
        p[fp] = iso.predict(oof[fp])
        hp = d & hold
        p[hp] = iso.predict(fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
    wc = df.wpc_cat.values
    pw = WPC_NOMINAL[wc]
    ml_cat = np.searchsorted(THR, p, side="right")
    lines = []
    for day in (1, 2, 3):
        d = (df.day == day).to_numpy() & np.isfinite(p)
        t = pd.DataFrame({"valid": df.valid.values[d], "y": y[d], "p": p[d], "pw": pw[d], "wc": wc[d], "mc": ml_cat[d]})
        # WPC best case: each category's observed frequency over all days of this lead (generous to WPC)
        t["pwb"] = t.groupby("wc").y.transform("mean")
        g = t.groupby("valid")
        per = pd.DataFrame({"cov": g.y.mean(), "wmax": g.wc.max(), "pmax": g.p.max(),
                            "bs_ml": g.apply(lambda s: np.mean((s.p - s.y) ** 2)),
                            "bs_wn": g.apply(lambda s: np.mean((s.pw - s.y) ** 2)),
                            "bs_wb": g.apply(lambda s: np.mean((s.pwb - s.y) ** 2))})
        sets = {"all days": per.index, "WPC MDT+": per.index[per.wmax >= 3],
                "top-10% verified coverage": per.index[per["cov"] >= per["cov"].quantile(0.9)],
                "ML >= 55% somewhere": per.index[per.pmax >= 0.55]}
        lines.append(f"\n===== Day {day} =====")
        for nm, idx in sets.items():
            s = per.loc[idx]
            tt = t[t.valid.isin(idx)]
            hi_ml, hi_w = tt[tt.p >= 0.40], tt[tt.wc >= 3]
            ver = tt[tt.y == 1]
            lines.append(
                f"{nm:26s} n={len(s):3d} | Brier ML {s.bs_ml.mean():.5f}  WPC nominal {s.bs_wn.mean():.5f}  WPC best-case "
                f"{s.bs_wb.mean():.5f} | ML beats WPC-best on {100 * (s.bs_ml < s.bs_wb).mean():.0f}% of days, "
                f"WPC-nominal on {100 * (s.bs_ml < s.bs_wn).mean():.0f}%")
            lines.append(
                f"   high end: ML >= 40% {len(hi_ml)} cells verified {hi_ml.y.mean() * 100 if len(hi_ml) else float('nan'):.0f}% | "
                f"WPC MDT+ {len(hi_w)} cells verified {hi_w.y.mean() * 100 if len(hi_w) else float('nan'):.0f}% | "
                f"verified cells ({len(ver)}): ML gave >= SLGT {100 * (ver.mc >= 2).mean():.0f}%, >= MDT {100 * (ver.mc >= 3).mean():.0f}%; "
                f"WPC gave >= SLGT {100 * (ver.wc >= 2).mean():.0f}%, >= MDT {100 * (ver.wc >= 3).mean():.0f}%")
            if nm != "all days":
                cats = pd.crosstab(tt.wc, tt.mc, normalize="index").round(2)
                cats.index, cats.columns = [f"WPC {c}" for c in cats.index], [f"ML {c}" for c in cats.columns]
                lines.append("   where WPC said X, the ML said (row shares; 0 none,1 MRGL,2 SLGT,3 MDT,4 HIGH):\n" +
                             "\n".join("     " + r for r in cats.to_string().splitlines()))
    text = "\n".join(lines)
    print(text)
    (C.OUTPUT / "big_days.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
