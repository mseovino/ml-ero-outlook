"""VALIDATION.md section 105 (audit H1 stage 1): shipped vs scored stack coefficients.
    python -m scripts.s105_ship_gap   -> output/s105_ship_gap.txt
Reads the frozen model files; writes nothing else.
"""
import json
import os

os.environ.setdefault("V2A_TAG", "2run")  # as scripts/hfa (the live stack was fitted on the 2-run inputs)

import numpy as np
import pandas as pd

from ero import config as C
from scripts import fit_v12, fit_v20
from scripts.fit_v12 import FIT_END, HOLD_START, THR, cat_bss

OUT = []


def log(s=""):
    OUT.append(s)
    print(s, flush=True)


def prob(m, X):
    r = 1 / (1 + np.exp(-(m["intercept"] + X @ np.asarray(m["coef"]))))
    return np.interp(r, m["calib_x"], m["calib_y"])


def as_model(lr, mapping):
    return {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], **mapping}


def flips(a, b):
    m = (a >= 0.05) | (b >= 0.05)
    if not m.any():
        return 0.0
    return float((np.searchsorted(THR, a[m], side="right") != np.searchsorted(THR, b[m], side="right")).mean())


def gap(a, b):
    d = np.abs(a - b)
    return float(d.mean()), float(np.quantile(d, 0.99)), flips(a, b)


def report(name, day, X, y, df, d, ship, scored, noise):
    """scored, noise: lists of model dicts. Returns (negligible, machinery ok)."""
    fp, hp = d & (df.init <= FIT_END).to_numpy(), d & (df.init >= HOLD_START).to_numpy()
    res = {}
    for nm, m in (("held-back", hp), ("fit period", fp)):
        ps = prob(ship, X[m])
        g_sc = np.array([gap(ps, prob(s, X[m])) for s in scored]).mean(0)
        g_no = np.array([gap(ps, prob(s, X[m])) for s in noise]).mean(0)
        pn = [prob(s, X[m]) for s in noise]
        spread = np.mean([np.abs(pn[i] - pn[j]).mean() for i in range(len(pn)) for j in range(i + 1, len(pn))])
        res[nm] = (g_sc, g_no, spread)
        log(f"  {name} Day {day} {nm:10s} rows {int(m.sum()):,}: SHIP vs SCORED mean |dp| {g_sc[0]:.5f}, p99 {g_sc[1]:.4f}, "
            f"flips {g_sc[2]:.2%} | SHIP vs NOISE {g_no[0]:.5f}, p99 {g_no[1]:.4f}, flips {g_no[2]:.2%} | NOISE spread {spread:.5f}")
    ps = prob(ship, X[hp])
    yh, cl, vh = y[hp], df.clim.values[hp], df.valid.values[hp]
    for lab, p in (("SHIP (in sample)", ps), *((f"SCORED {i}", prob(s, X[hp])) for i, s in enumerate(scored))):
        log(f"    held-back {lab:16s} Brier {np.mean((p - yh) ** 2):.6f}  fair cat BSS {cat_bss(p, yh, cl, vh)[0]:.4f}")
    g_sc, g_no, _ = res["held-back"]
    neg = (g_sc[2] <= 0.01 or g_sc[2] <= 2 * g_no[2]) and g_sc[0] <= 0.002
    return neg, res


def v20():
    from scripts import hfa
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    ship_all = json.loads(hfa.MODEL_U.read_text())
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    base_fit = lr_fit(1.0)
    rec = []

    def rec_fit(X, y):
        rec.append(base_fit(X, y))
        return rec[-1]
    fit_v20.fit = rec_fit
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A.shape[1]
    X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                        X[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
    assert X.shape[1] == len(ship_all["feats"])
    out = {}
    for day in (1, 2, 3):
        ship = ship_all["days"][str(day)]
        mapping = {k: ship[k] for k in ("calib_x", "calib_y")}
        fit_v12.rng = np.random.default_rng(0)
        _, _, _, mp = fit_v20.preds(X, y, df, day, True)
        scored = as_model(rec[-1], mapping)
        d = (df.day == day).to_numpy()
        rep = as_model(fit_v20.fit(X[d], y[d]), mapping)
        dc = np.max(np.abs(np.array(rep["coef"] + [rep["intercept"]]) - np.array(ship["coef"] + [ship["intercept"]])))
        dm = max(np.max(np.abs(np.asarray(mp["calib_x"]) - ship["calib_x"])), np.max(np.abs(np.asarray(mp["calib_y"]) - ship["calib_y"]))) \
            if len(mp["calib_x"]) == len(ship["calib_x"]) else np.inf
        ok = dc < 1e-6 and dm < 1e-6
        log(f"v2.0 Day {day} machinery: replayed all-rows coefficients vs shipped max |diff| {dc:.2e}, map {dm:.2e} -> {'OK' if ok else 'FAILED'}")
        if not ok:
            out[day] = None
            continue
        noise = []
        for s in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(s)
            noise.append(as_model(fit_v20.fit(X[d], y[d]), mapping))
        out[day] = report("v2.0", day, X, y, df, d, ship, [scored], noise)
    return out


def v12():
    from scripts.fit_v12_addons import addon_matrix
    ship_all = json.loads((C.MODELS / "stack_v12.json").read_text())
    df, Xc = fit_v12.load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    assert X.shape[1] == len(ship_all["feats"]) and ship_all["variant"] == "core+A"
    out = {}
    for day in (1, 2, 3, 4, 5):
        ship = ship_all["days"][str(day)]
        mapping = {k: ship[k] for k in ("calib_x", "calib_y")}
        d = (df.day == day).to_numpy()
        fp = d & (df.init <= FIT_END).to_numpy()
        scored, noise = [], []
        for s in (0, 1, 2):
            fit_v12.rng = np.random.default_rng(s)
            scored.append(as_model(fit_v12.fit(X[fp], y[fp]), mapping))
        for s in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(s)
            noise.append(as_model(fit_v12.fit(X[d], y[d]), mapping))
        neg, res = report("v1.2", day, X, y, df, d, ship, scored, noise)
        g_no, spread = res["held-back"][1][0], res["held-back"][2]
        ok = g_no <= 2 * spread
        log(f"v1.2 Day {day} machinery: SHIP vs NOISE mean |dp| {g_no:.5f} vs NOISE spread {spread:.5f} -> {'OK' if ok else 'FAILED'}")
        out[day] = (neg, res) if ok else None
    return out


def main():
    r20, r12 = v20(), v12()
    log("\n### Section 105.5 rule")
    allneg, allok = True, True
    for name, r in (("v2.0", r20), ("v1.2", r12)):
        for day, v in r.items():
            if v is None:
                allok = False
                log(f"  {name} Day {day}: machinery FAILED, not read")
                continue
            allneg &= v[0]
            log(f"  {name} Day {day}: {'negligible' if v[0] else 'MATERIAL'}")
    log("VERDICT: " + ("machinery failed; no verdict" if not allok else
                       "gap negligible -> H1 closed for the current files" if allneg else "gap material -> stage 2 needed"))
    (C.OUTPUT / "s105_ship_gap.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
