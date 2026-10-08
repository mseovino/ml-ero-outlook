"""Fit and test v1.4 = v1.2 + rainfall-rate / local-extremity inputs (VALIDATION.md section 19).

    python -m scripts.fit_v14
Candidate saved to models/stack_v14.json only if all section-19 checks pass (not switched live).
"""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, stack
from scripts.build_v14_inputs import FEATS, NMAX
from scripts.fit_v12 import FIT_END, HOLD_START, cat_bss, fit, load
from scripts.fit_v12_addons import addon_matrix, bss, lomo_cat, p_worse

NAMES = FEATS + [k + "_nmax" for k in NMAX]
PROB = {k for k in NAMES if "_p6" in k or "_pari" in k}


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def v14_matrix(df):
    M = np.zeros((len(df), len(NAMES)))
    for init, idx in df.groupby("init").indices.items():
        f = np.load(C.PROCESSED / "v14_inputs" / f"{init}.npz")
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows = idx[j]
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            for c, k in enumerate(NAMES):
                v = np.nan_to_num(f[f"{int(day)}_{k}"][iy, ix], nan=0.0 if k in PROB or k.endswith("conc") else 0.0)
                M[rows, c] = logit(v) if k in PROB else v
    return M


def high_bin(p, y):
    s = p >= 0.55
    return (float(p[s].mean() - y[s].mean()) if s.sum() >= 20 else None), int(s.sum())


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, tc = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    X14 = np.hstack([X12, v14_matrix(df)])
    fitp = (df.init <= FIT_END).to_numpy()
    res = {}
    for name, X in (("v1.2", X12), ("v1.4", X14)):
        res[name] = pd.concat([lomo_cat(X, y, df, fitp & (df.day == d).to_numpy()) for d in (1, 2, 3, 4, 5)])
        print(f"{name}: fit-period LOMO categorical BSS Days 1-5 {bss(res[name]):.4f}", flush=True)
    d13 = lambda t: t[t.index.get_level_values("day") <= 3]
    p13 = 1 - p_worse(d13(res["v1.4"]), d13(res["v1.2"]))
    c1 = bss(d13(res["v1.4"])) > bss(d13(res["v1.2"])) and p13 >= 0.9
    worse = [d for d in (1, 2, 3, 4, 5)
             if bss(res["v1.2"].xs(d, level="day")) - bss(res["v1.4"].xs(d, level="day")) > 0.001
             and p_worse(res["v1.4"].xs(d, level="day", drop_level=False), res["v1.2"].xs(d, level="day", drop_level=False)) >= 0.8]
    c2 = not worse
    lines = [f"Days 1-3 fit-period LOMO: v1.2 {bss(d13(res['v1.2'])):.4f} -> v1.4 {bss(d13(res['v1.4'])):.4f}, "
             f"P(better) {p13:.0%} [{'pass' if c1 else 'FAIL'}]; leads worse: {worse or 'none'} [{'pass' if c2 else 'FAIL'}]"]
    for d in (1, 2, 3, 4, 5):
        lines.append(f"  Day {d}: v1.2 {bss(res['v1.2'].xs(d, level='day')):.4f} -> v1.4 {bss(res['v1.4'].xs(d, level='day')):.4f}")
    tcset = set(zip(df.day.values[tc], df.valid.values[tc]))
    on_tc = lambda t: t[[k in tcset for k in t.index]]
    lines.append(f"  TC-affected days (reported only): v1.2 {bss(on_tc(res['v1.2'])):.4f} -> v1.4 {bss(on_tc(res['v1.4'])):.4f}")
    model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + NAMES, "base": "v10",
             "variant": "v1.2 + rate/extremity", "days": {}}
    held, rels, rel_ok, hb_ok = {}, {}, True, True
    for day in (1, 2, 3, 4, 5):
        dd = (df.day == day).to_numpy()
        fp, hp = dd & fitp, dd & (df.init >= HOLD_START).to_numpy()
        month = (df.valid // 100).to_numpy()
        held[day], hb = {}, {}
        for name, X in (("v1.2", X12), ("v1.4", X14)):
            oof = np.zeros(len(df))
            for mo in np.unique(month[fp]):
                tr, te = fp & (month != mo), fp & (month == mo)
                oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
            ph = iso.predict(fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
            held[day][name] = cat_bss(ph, y[hp], df.clim.values[hp], df.valid.values[hp])[0]
            hb[name] = high_bin(ph, y[hp])
            if name == "v1.4":
                cal = iso.predict(oof[fp])
                r = {}
                for lo, hi_, nm in ((0.05, 0.15, "MRGL"), (0.15, 0.40, "SLGT"), (0.40, 0.70, "MDT")):
                    s = (cal >= lo) & (cal < hi_)
                    r[nm] = round(float(y[fp][s].mean()), 3) if s.sum() >= 30 else None
                rels[day] = r
                rel_ok &= (r["MRGL"] is None or 0.05 <= r["MRGL"] <= 0.15) and \
                    (r["SLGT"] is None or 0.15 <= r["SLGT"] <= 0.40) and (r["MDT"] is None or r["MDT"] >= 0.35)
                lr = fit(X[dd], y[dd])
                model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                           "calib_x": [float(v) for v in iso.X_thresholds_],
                                           "calib_y": [float(v) for v in iso.y_thresholds_]}
        o12, o14 = hb["v1.2"][0], hb["v1.4"][0]
        if o12 is not None and o14 is not None and o14 > o12 + 0.02:
            hb_ok = False
        lines.append(f"  Day {day} held-back 55%+ bin overconfidence (fc-obs): v1.2 {o12} (n={hb['v1.2'][1]}), "
                     f"v1.4 {o14} (n={hb['v1.4'][1]})")
    m12, m14 = np.mean([held[d]["v1.2"] for d in held]), np.mean([held[d]["v1.4"] for d in held])
    c3 = m14 >= m12
    lines.append("held-back Jul-Oct 2026 (v1.2 -> v1.4): " + ", ".join(
        f"D{d} {held[d]['v1.2']:.4f}->{held[d]['v1.4']:.4f}" for d in held) + f"; mean {m12:.4f} -> {m14:.4f} "
        f"[{'pass' if c3 else 'FAIL'}]; reliability {rels} [{'pass' if rel_ok else 'FAIL'}]; 55%+ bin "
        f"[{'pass' if hb_ok else 'FAIL'}]")
    ok = c1 and c2 and c3 and rel_ok and hb_ok
    lines.append("VERDICT: " + ("v1.4 passes -> candidate saved (not live)" if ok else "v1.4 does NOT pass; v1.2 stays"))
    text = "\n".join(lines)
    print(text, flush=True)
    (C.OUTPUT / "v14_checks.txt").write_text(text + "\n", encoding="utf-8")
    if ok:
        p = C.MODELS / "stack_v14.json"
        p.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"saved candidate {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
