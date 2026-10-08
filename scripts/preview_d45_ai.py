"""PREVIEW ONLY (not part of any test): an AI-informed Day 4-5 map for one live run.

Fits v1.1-style stacking (ero/stack.py features: Days 1-5 model probability + AIFS ENS / AIGEFS heavy-rain inputs,
logistic + isotonic on leave-one-month-out predictions) on Jul-Dec 2025 (the only overlap of the Days 1-5 forward test
with AIFS ENS), masked full UFVS, then applies it to the archived Day 4-5 grids of one init.
    python -m scripts.preview_d45_ai YYYYMMDD
Writes output/preview_d45_ai/<init>/day{4,5}_preview.png (+ npz). Never touches the live archive.
"""
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid, plot, stack, verify

K = ["init", "day", "iy", "ix"]
rng = np.random.default_rng(0)


def fit(X, y):
    neg = np.where(y == 0)[0]
    n = min(len(neg), 400_000)
    keep = np.concatenate([np.where(y == 1)[0], rng.choice(neg, size=n, replace=False)])
    w = np.where(y[keep] == 1, 1.0, len(neg) / n)
    return LogisticRegression(C=1.0, max_iter=1000).fit(X[keep], y[keep], sample_weight=w)


def main(init_s):
    df = pd.read_parquet(C.PROCESSED / "v3_d15" / "blend_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    df = df[(df.day >= 4) & (df.init >= 20250702)].copy()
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
        f = stack.ai_fields(dt.datetime.strptime(str(init), "%Y%m%d"), int(day))
        X[idx] = stack.design(df.p_v1.values[idx], {k: v[df.iy.values[idx], df.ix.values[idx]] for k, v in f.items()})
    y = df.label.to_numpy()
    init = dt.datetime.strptime(init_s, "%Y%m%d")
    out = C.OUTPUT / "preview_d45_ai" / init_s
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    land = grid.land_mask()
    for day in (4, 5):
        m = (df.day == day).to_numpy()
        month = (df.valid // 100).to_numpy()[m]
        oof = np.zeros(m.sum())
        for mo in np.unique(month):
            tr = month != mo
            oof[~tr] = fit(X[m][tr], y[m][tr]).predict_proba(X[m][~tr])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof, y[m])
        lr = fit(X[m], y[m])
        base = np.load(C.OUTPUT / "live" / init_s / f"day{day}.npz")["prob"]
        fl = stack.ai_fields(init, day)
        Xl = stack.design(base.ravel(), {k: v.ravel() for k, v in fl.items()})
        p = iso.predict(lr.predict_proba(Xl)[:, 1]).reshape(grid.NY, grid.NX)
        p = np.where(land, p, 0).astype(np.float32)
        np.savez_compressed(out / f"day{day}_preview.npz", prob=p)
        valid = init + dt.timedelta(days=day - 1)
        plot.ero_map(p, f"PREVIEW (untested) GEFS + AI ensembles, Day {day}: 12Z {valid:%a %b %d} - 12Z "
                        f"{valid + dt.timedelta(days=1):%a %b %d %Y}", out / f"day{day}_preview.png")
        info[day] = dict(max_gefs_only=float(base[land].max()), max_preview=float(p[land].max()),
                         ai_missing={k: bool(fl[k][0, 0]) for k in ("aifsens_missing", "aigefs_missing")})
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main(sys.argv[1])
