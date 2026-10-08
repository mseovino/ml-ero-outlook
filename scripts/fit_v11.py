"""Fit and freeze the v1.1 stacking model (VALIDATION.md section 12).

Data: v1.0 predictions (2025 forward test + 2026), inits 2025-07-02 .. 2026-10-06, Days 1-3, frozen-masked full UFVS.
Also reports the leave-one-month-out estimate with the exact final feature set (for the record; not the test).
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, stack, verify

K = ["init", "day", "iy", "ix"]
START, END = 20250702, 20261006
rng = np.random.default_rng(0)


def fit(X, y):
    neg = np.where(y == 0)[0]
    n_keep = min(len(neg), 600_000)
    keep = np.concatenate([np.where(y == 1)[0], rng.choice(neg, size=n_keep, replace=False)])
    w = np.where(y[keep] == 1, 1.0, len(neg) / n_keep)
    return LogisticRegression(C=1.0, max_iter=1000).fit(X[keep], y[keep], sample_weight=w)


def main():
    a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    b = pd.read_parquet(C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    df = pd.concat([a, b], ignore_index=True)
    df = df[(df.init >= START) & (df.init <= END) & (df.wpc_cat >= 0)].copy()
    df["p_v1"] = verify.smooth_oof(df)
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    df = df[df.valid.isin(list(U))].copy()
    lab = np.empty(len(df), np.int8)
    for v, idx in df.groupby("valid").indices.items():
        lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
    df["label"] = lab
    X = np.zeros((len(df), len(stack.FEATS)))
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        f = stack.ai_fields(dt.datetime.strptime(str(init), "%Y%m%d"), day)
        iy, ix = df.iy.values[idx], df.ix.values[idx]
        X[idx] = stack.design(df.p_v1.values[idx], {k: v[iy, ix] for k, v in f.items()})
    y = df.label.to_numpy()
    df["clim"] = verify._climatology(df)
    model = {"feats": stack.FEATS, "fit_inits": [START, END], "truth": "ufvs_v2_masked", "days": {}}
    for day in (1, 2, 3):
        m = (df.day == day).to_numpy()
        # leave-one-month-out estimate
        month = (df.valid // 100).to_numpy()[m]
        oof = np.zeros(m.sum())
        Xd, yd = X[m], y[m]
        for mo in np.unique(month):
            tr = month != mo
            oof[~tr] = fit(Xd[tr], yd[tr]).predict_proba(Xd[~tr])[:, 1]
        e = lambda p: ((p - yd) ** 2).sum()
        clim_e = e(df.clim.to_numpy()[m])
        print(f"Day {day}: LOMO BSS v1.0 {1 - e(df.p_v1.to_numpy()[m]) / clim_e:.3f} -> v1.1 {1 - e(oof) / clim_e:.3f}",
              flush=True)
        # final calibration: isotonic map learned on the out-of-fold predictions only (fixes tail overconfidence)
        iso = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds="clip").fit(oof, yd)
        cal = iso.predict(oof)
        print(f"        after calibration map (in-sample for the map) {1 - e(cal) / clim_e:.3f}; reliability: " + " | ".join(
            f"{lo:.2f}-{hi:.2f}: fc {cal[(cal >= lo) & (cal < hi)].mean():.2f} obs {yd[(cal >= lo) & (cal < hi)].mean():.2f} "
            f"n={((cal >= lo) & (cal < hi)).sum()}" for lo, hi in ((0.05, 0.15), (0.15, 0.4), (0.4, 0.7), (0.7, 1.01))
            if ((cal >= lo) & (cal < hi)).any()), flush=True)
        lr = fit(Xd, yd)
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                   "calib_x": [float(v) for v in iso.X_thresholds_],
                                   "calib_y": [float(v) for v in iso.y_thresholds_],
                                   "n": int(m.sum()), "events": int(yd.sum())}
    stack.MODEL_PATH.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"saved {stack.MODEL_PATH} sha256 {stack.sha()}")
    for day in ("1", "2", "3"):
        print(day, dict(zip(stack.FEATS, np.round(model["days"][day]["coef"], 3))))


if __name__ == "__main__":
    main()
