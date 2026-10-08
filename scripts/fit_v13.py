"""Fit and test v1.3 = v1.2 + disagreement-aware AI weighting (VALIDATION.md section 18).

    python -m scripts.fit_v13
Base: current models ('v10'); v1.2 design = core + add-on A. Compared with v1.2 on the same split; candidate saved to
models/stack_v13.json only if all section-18 checks pass (not switched live).
"""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid, stack
from scripts.fit_v12 import FIT_END, HOLD_START, THR, cat_bss, fit, load
from scripts.fit_v12_addons import addon_matrix, bss, lomo_cat, p_worse

rng = np.random.default_rng(2)
LAND = grid.land_mask()


def disagreement(init, day):
    f = np.load(C.PROCESSED / "v12_inputs" / f"{init}.npz")
    g = np.nan_to_num(f[f"{day}_gefs_agree_nmax"].astype(np.float32)[LAND])
    a = np.nan_to_num(f[f"{day}_aigefs_p25_nmax"].astype(np.float32)[LAND])
    m = (g > 0.1) | (a > 0.1)
    if m.sum() < 20:
        return 0.0
    r = np.corrcoef(g[m], a[m])[0, 1]
    return float(1 - r) if np.isfinite(r) else 0.0


def v13_extra(df, Xc):
    F = stack.V12_FEATS
    base, e25, a25, amean = (Xc[:, F.index(k)] for k in ("base", "aifsens_ep_p25_nmax", "aigefs_p25_nmax",
                                                            "aigefs_mean_nmax"))
    D = np.zeros(len(df))
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        D[idx] = disagreement(init, int(day))
    W = (df.valid // 100 % 100).isin([5, 6, 7, 8, 9]).to_numpy().astype(float)
    cols = [D, D * base, D * e25, D * a25, D * amean, W, W * D, W * D * e25, W * D * a25]
    names = ["D", "D_base", "D_aifs25n", "D_aig25n", "D_aigmeann", "W", "W_D", "W_D_aifs25n", "W_D_aig25n"]
    return np.column_stack(cols), names, D


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    E, enames, D = v13_extra(df, Xc)
    X13 = np.hstack([X12, E])
    fitp = (df.init <= FIT_END).to_numpy()
    res = {}
    for name, X in (("v1.2", X12), ("v1.3", X13)):
        res[name] = pd.concat([lomo_cat(X, y, df, fitp & (df.day == d).to_numpy()) for d in (1, 2, 3, 4, 5)])
        print(f"{name}: fit-period LOMO categorical BSS Days 1-5 {bss(res[name]):.4f}", flush=True)
    d13 = lambda t: t[t.index.get_level_values("day") <= 3]
    p13 = 1 - p_worse(d13(res["v1.3"]), d13(res["v1.2"]))
    c1 = bss(d13(res["v1.3"])) > bss(d13(res["v1.2"])) and p13 >= 0.9
    worse = []
    for d in (1, 2, 3, 4, 5):
        n, o = res["v1.3"].xs(d, level="day", drop_level=False), res["v1.2"].xs(d, level="day", drop_level=False)
        if bss(o) - bss(n) > 0.001 and p_worse(n, o) >= 0.8:
            worse.append(d)
    c2 = not worse
    lines = [f"Days 1-3 fit-period LOMO: v1.2 {bss(d13(res['v1.2'])):.4f} -> v1.3 {bss(d13(res['v1.3'])):.4f}, "
             f"P(better) {p13:.0%} [{'pass' if c1 else 'FAIL'}]; leads worse: {worse or 'none'} [{'pass' if c2 else 'FAIL'}]"]
    for d in (1, 2, 3, 4, 5):
        lines.append(f"  Day {d}: v1.2 {bss(res['v1.2'].xs(d, level='day')):.4f} -> v1.3 {bss(res['v1.3'].xs(d, level='day')):.4f}")
    # disagreement-day breakdown (Days 1-3, upper half of D)
    key = df.groupby(["day", "valid"]).apply(lambda t: D[t.index].mean())
    hi = key[key >= key.median()].index
    sel = lambda t: t[[k in set(hi) for k in t.index]]
    lines.append(f"  upper-half disagreement days: v1.2 {bss(sel(d13(res['v1.2']))):.4f} -> v1.3 {bss(sel(d13(res['v1.3']))):.4f}")
    # held-back check and final fit
    model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + enames, "base": "v10",
             "variant": "v1.2 + disagreement x season", "days": {}}
    held, rel_ok, rels = {}, True, {}
    for day in (1, 2, 3, 4, 5):
        dd = (df.day == day).to_numpy()
        fp, hp = dd & fitp, dd & (df.init >= HOLD_START).to_numpy()
        month = (df.valid // 100).to_numpy()
        out = {}
        for name, X in (("v1.2", X12), ("v1.3", X13)):
            oof = np.zeros(len(df))
            for mo in np.unique(month[fp]):
                tr, te = fp & (month != mo), fp & (month == mo)
                oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
            ph = iso.predict(fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
            out[name] = cat_bss(ph, y[hp], df.clim.values[hp], df.valid.values[hp])[0]
            if name == "v1.3":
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
        held[day] = out
    m12 = np.mean([held[d]["v1.2"] for d in held])
    m13 = np.mean([held[d]["v1.3"] for d in held])
    c3 = m13 >= m12
    lines.append("held-back Jul-Oct 2026 (v1.2 -> v1.3): " + ", ".join(
        f"D{d} {held[d]['v1.2']:.4f}->{held[d]['v1.3']:.4f}" for d in held) + f"; mean {m12:.4f} -> {m13:.4f} "
        f"[{'pass' if c3 else 'FAIL'}]; reliability {rels} [{'pass' if rel_ok else 'FAIL'}]")
    ok = c1 and c2 and c3 and rel_ok
    lines.append("VERDICT: " + ("v1.3 passes -> candidate saved (not live)" if ok else "v1.3 does NOT pass; v1.2 stays"))
    text = "\n".join(lines)
    print(text, flush=True)
    (C.OUTPUT / "v13_checks.txt").write_text(text + "\n", encoding="utf-8")
    if ok:
        p = C.MODELS / "stack_v13.json"
        p.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"saved candidate {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
