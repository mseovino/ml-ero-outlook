"""Display aids for the viewer (experimental, view-only; probabilities are not changed):

1. Area-matched categories: per lead, ML probability cut-offs chosen so that each category (MRGL/SLGT/MDT/HIGH)
   covers the same share of land cells as WPC's 08Z outlooks did over 2021-2026 (data/processed/wpc_ero_d15.npz; the
   fit year alone was unusually quiet: MDT share about half the long-run share). The ML distribution is v1.2's
   fit-period (Jul 2025 - Jun 2026) leave-one-month-out predictions.
2. Support: per lead, region group (VALIDATION.md section 22 groups) and probability bin (40-55, 55-70, 70+), the number
   of distinct fit-period days the model issued values in that bin (leave-one-month-out predictions). Cells resting on
   < MIN_DAYS days are hatched as "low support".
    python -m scripts.area_match      -> models/viewer_aux_v12.json
"""
import json

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid
from scripts.fit_v12 import FIT_END, fit, load
from scripts.fit_v12_addons import addon_matrix
from scripts.fit_v12r import GROUPS, group_of

BINS = [(0.40, 0.55), (0.55, 0.70), (0.70, 1.01)]
MIN_DAYS = 10
OUT = C.MODELS / "viewer_aux_v12.json"


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    fitp = (df.init <= FIT_END).to_numpy()
    month = (df.valid // 100).to_numpy()
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    z = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    land = grid.land_mask()
    longrun = {d: [float((z["cat"][z["day"] == d][:, land] >= k).mean()) for k in (1, 2, 3, 4)] for d in (1, 2, 3, 4, 5)}
    aux = {"min_days": MIN_DAYS, "bins": BINS, "groups": GROUPS, "thresholds": {}, "support": {}, "wpc_share": {},
           "note": "WPC shares 2021-2026; ML distribution = fit period Jul 2025 - Jun 2026 leave-one-month-out v1.2; view-only"}
    for day in (1, 2, 3, 4, 5):
        fp = (df.day == day).to_numpy() & fitp
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        cal = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp]).predict(oof[fp])
        th, share = [], []
        for k in (1, 2, 3, 4):
            frac = longrun[day][k - 1]
            share.append(frac)
            th.append(float(np.quantile(cal, 1 - frac)) if frac > 0 else 1.01)
        th = list(np.maximum.accumulate(np.maximum(th, 1e-3)))
        aux["thresholds"][str(day)], aux["wpc_share"][str(day)] = th, share
        sup = {}
        g, v = grp[fp], df.valid.values[fp]
        for gr in sorted(set(GROUPS.values())):
            sup[gr] = [int(len(set(v[(g == gr) & (cal >= lo) & (cal < hi)]))) for lo, hi in BINS]
        aux["support"][str(day)] = sup
        print(f"Day {day}: WPC share MRGL+/SLGT+/MDT+/HIGH {' '.join(f'{s:.4f}' for s in share)} -> ML cut-offs "
              f"{' '.join(f'{t:.3f}' for t in th)} | support days (40/55/70 bins) {sup}", flush=True)
    OUT.write_text(json.dumps(aux, indent=1), encoding="utf-8")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
