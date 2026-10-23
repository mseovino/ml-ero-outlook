"""Impact layer (display only, 2026-10-14): chance that an NWS office warns (FFW) or a flash flood report occurs in the
cell, given the first guess and the setup. Section-37 impact model, culture-neutral (region terms at the national
average), Days 1-3, shown only where the first-guess base is >= 15% (the model's training domain). Never changes the
first guess.
    V2A_TAG=2run python -m scripts.impact_layer fit          -> models/impact_layer.json, output/impact_layer.txt
    V2A_TAG=2run python -m scripts.impact_layer YYYY-MM-DD DIR  (live: needs day{N}_v20.npz in DIR)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from ero import config as C, grid, plot

MODEL = C.MODELS / "impact_layer.json"
REPORT = C.OUTPUT / "impact_layer.txt"


def fit():
    from sklearn.linear_model import LogisticRegression
    from scripts.early_detect import CACHE
    from scripts.habit_layer import deployed_base
    from scripts.impact_gate import GROUPS, design, impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    z = np.load(CACHE)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    base = deployed_base(fr, z, yw)[fr.k.values]
    lab, _, _ = impact_labels(fr)
    month = (fr.valid // 100).to_numpy()
    ng = len(GROUPS)
    model, lines = {"groups": list(GROUPS), "days": {}}, ["Impact layer: out-of-sample (leave one month out) reliability, "
                                                         "culture-neutral, cells with first-guess base >= 15%."]
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (base >= 0.15)
        X = design(day, fr, base, fr.region.values)
        y = lab
        oof = np.full(len(fr), np.nan)
        for mo in np.unique(month[dm]):
            tr, te = dm & (month != mo), dm & (month == mo)
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
            Xb = X[te].copy()
            Xb[:, -ng:] = X[tr][:, -ng:].mean(0)
            oof[te] = lr.predict_proba(Xb)[:, 1]
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[dm], y[dm])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                   "region_mean": [float(v) for v in X[dm][:, -ng:].mean(0)]}
        rel = []
        for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .45), (.45, .6), (.6, 1.01)):
            m = dm & (oof >= lo) & (oof < hi)
            if m.sum():
                rel.append(f"{lo:.2f}-{hi:.2f}: n {m.sum()} fc {oof[m].mean():.2f} obs {y[m].mean():.2f}")
        lines.append(f"Day {day} (rows {dm.sum()}, impact rate {y[dm].mean():.3f}): " + " | ".join(rel))
    MODEL.write_text(json.dumps(model, indent=1))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run(init, out):
    """Live: day{1,2,3}_impact.npz + maps in `out` from day{N}_v20.npz there (low-rate maps applied as in the first guess)."""
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import design
    from scripts.live_modelb import lowrate
    from scripts.ne_fix import OUT_DIR as INGR, build_one
    out = Path(out)
    m = json.loads(MODEL.read_text())
    L = grid.land_mask()
    ii = int(f"{init:%Y%m%d}")
    vp = C.PROCESSED / "v20_inputs_live_2run" / f"{ii}.npz"
    if not (INGR / f"{ii}.npz").exists():
        build_one(ii)
    v, ing = np.load(vp), np.load(INGR / f"{ii}.npz")
    region = group_of(grid.LAT2D, grid.LON2D).ravel()
    info = {}
    for day in (1, 2, 3):
        pv = out / f"day{day}_v20.npz"
        if not pv.exists():
            continue
        with np.load(pv) as zv:
            pv_prob, stk = zv["prob"], (str(zv["stack"]) if "stack" in zv.files else None)
        from scripts import hfa
        seas = hfa.seasonal((init + dt.timedelta(days=day - 1)).date())  # section 55b: maps matching the stack used
        base, _ = lowrate(init, day, pv_prob, C.MODELS / seas["lowrate"] if seas is not None and stk == seas["stack"] else None)
        g = {}
        for k in ("ffg6", "p_hrrr", "r_hrrr_pk1", "r_hrrr_pk3", "r_aifs_pk6", "r_ag_pk6"):
            g[k] = v[f"{day}_{k}"].ravel() if f"{day}_{k}" in v.files else None
        for k in ("cape_max", "pwat_mean", "peak_frac", "cl_speed"):
            g[k] = ing[f"{day}_{k}"].ravel() if f"{day}_{k}" in ing.files else None
        X = design(day, g, base.ravel(), region)
        w = m["days"][str(day)]
        X[:, -len(m["groups"]):] = np.array(w["region_mean"])  # culture-neutral
        p = 1 / (1 + np.exp(-(w["intercept"] + X @ np.array(w["coef"]))))
        p = np.where(L & (base >= 0.15), p.reshape(grid.NY, grid.NX), 0).astype(np.float32)
        np.savez_compressed(out / f"day{day}_impact.npz", prob=p)
        vd = init + dt.timedelta(days=day - 1)
        plot.ero_map(p, f"Impact layer Day {day} (display only): chance of an FFW or flash flood report, culture-neutral; "
                        f"12Z {vd:%a %b %d}", out / f"day{day}_impact.png", internal=True, panel_label="Impact layer")
        info[day] = round(float(p.max()), 2)
    print(f"impact layer written to {out}: max {info}")
    return info


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        run(dt.datetime.strptime(sys.argv[1], "%Y-%m-%d"), sys.argv[2])
