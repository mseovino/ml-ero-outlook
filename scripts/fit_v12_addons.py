"""Test the v1.2 add-ons (A: precip type / freezing level, B: NHC OFCL track) against the core, then build final v1.2.

    python -m scripts.fit_v12_addons {v10|v10m}
Rules: VALIDATION.md section 17 amendment. All scores in the fair categorical format (each category given its observed
frequency), leave-one-month-out on the fit period (inits .. 2026-06-30); held-back 2026-07-01 .. 2026-10-06 untouched
until the final check. If the final model passes checks 2-3 of section 17 it is frozen to models/stack_v12.json.
"""
import datetime as dt
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, stack
from scripts.fit_v12 import FIT_END, HOLD_START, THR, cat_bss, fit, load

rng = np.random.default_rng(1)


def addon_matrix(df):
    """Columns: A = [t2w/10, frozen, fzl_km]; B = [exp(-d/300 km), vmax/100, shield/100]."""
    A = np.zeros((len(df), 3))
    B = np.zeros((len(df), 3))
    tc = np.zeros(len(df), bool)
    for init, idx in df.groupby("init").indices.items():
        f = np.load(C.PROCESSED / "v12_addons" / f"{init}.npz")
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows = idx[j]
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            g = lambda k: f[f"{int(day)}_{k}"][iy, ix]
            A[rows] = np.column_stack([np.nan_to_num(g("ptype_t2w"), nan=10.0) / 10, np.nan_to_num(g("ptype_frozen")),
                                       np.nan_to_num(g("ptype_fzl_agl_km"), nan=3.0)])
            d = g("nhc_dist_km")
            B[rows] = np.column_stack([np.exp(-d / 300.0), g("nhc_vmax_kt") / 100, g("nhc_shield") / 100])
            tc[rows] = (f[f"{int(day)}_nhc_dist_km"] < 500).any()  # TC within 500 km of any cell that day
    return A, B, tc


def lomo_cat(X, y, df, mask):
    """Leave-one-month-out + isotonic; returns per-valid-day (e, ec) error sums for rows in mask (categorical)."""
    month = (df.valid // 100).to_numpy()
    oof = np.zeros(len(df))
    for mo in np.unique(month[mask]):
        tr, te = mask & (month != mo), mask & (month == mo)
        oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    cal = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[mask], y[mask]).predict(oof[mask])
    cat = np.searchsorted(THR, cal, side="right")
    best = pd.Series(y[mask]).groupby(cat).transform("mean").to_numpy()
    out = pd.DataFrame({"e": (best - y[mask]) ** 2, "ec": (df.clim.values[mask] - y[mask]) ** 2,
                        "valid": df.valid.values[mask], "day": df.day.values[mask]})
    return out.groupby(["day", "valid"])[["e", "ec"]].sum()


def bss(t):
    return 1 - t.e.sum() / t.ec.sum()


def p_worse(new, old):
    j = new.join(old, lsuffix="_n", rsuffix="_o")
    days = j.index.get_level_values("valid").unique().to_numpy()
    bl = [days[i:i + 14] for i in range(0, len(days), 14)]
    v = j.index.get_level_values("valid")
    res = []
    for _ in range(1000):
        pick = np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
        s = j[v.isin(pick)]
        res.append(s.e_n.sum() / s.ec_n.sum() > s.e_o.sum() / s.ec_o.sum())
    return float(np.mean(res))


def main(tag):
    df, Xc = load(tag)
    y = df.label.to_numpy()
    A, B, tc = addon_matrix(df)
    fitp = (df.init <= FIT_END).to_numpy()
    variants = {"core": Xc, "core+A": np.hstack([Xc, A]), "core+B": np.hstack([Xc, B]), "core+A+B": np.hstack([Xc, A, B])}
    res = {}
    for name, X in variants.items():
        per = [lomo_cat(X, y, df, fitp & (df.day == d).to_numpy()) for d in (1, 2, 3, 4, 5)]
        res[name] = pd.concat(per)
        print(f"{name}: fit-period LOMO categorical BSS Days1-5 combined {bss(res[name]):.4f}", flush=True)
    lines = []
    cool = lambda t: t[(t.index.get_level_values("valid") // 100 % 100).isin([10, 11, 12, 1, 2, 3, 4])]
    tcset = set(zip(df.day.values[tc], df.valid.values[tc]))
    on_tc = lambda t: t[[k in tcset for k in t.index]]
    off_tc = lambda t: t[[k not in tcset for k in t.index]]

    def lead_ok(new, old, sub=lambda t: t):
        bad = []
        for d in (1, 2, 3, 4, 5):
            n, o = sub(new.xs(d, level="day", drop_level=False)), sub(old.xs(d, level="day", drop_level=False))
            if len(n) and (bss(o) - bss(n)) > 0.001 and p_worse(n, o) >= 0.8:
                bad.append(d)
        return bad

    a1 = bss(cool(res["core+A"])) > bss(cool(res["core"]))
    a2 = lead_ok(res["core+A"], res["core"])
    keepA = a1 and not a2
    lines.append(f"A (precip type): cool-season BSS core {bss(cool(res['core'])):.4f} -> +A {bss(cool(res['core+A'])):.4f} "
                 f"[{'pass' if a1 else 'FAIL'}]; leads worse: {a2 or 'none'} -> {'KEEP' if keepA else 'DROP'}")
    ref = "core+A" if keepA else "core"
    withB = "core+A+B" if keepA else "core+B"
    b1 = bss(on_tc(res[withB])) > bss(on_tc(res[ref]))
    b2 = lead_ok(res[withB], res[ref], off_tc)
    keepB = b1 and not b2
    n_tc = len({v for d, v in tcset})
    lines.append(f"B (NHC track): TC-affected days ({n_tc} valid days) BSS {ref} {bss(on_tc(res[ref])):.4f} -> {withB} "
                 f"{bss(on_tc(res[withB])):.4f} [{'pass' if b1 else 'FAIL'}]; non-TC leads worse: {b2 or 'none'} "
                 f"-> {'KEEP' if keepB else 'DROP'} (sample holds ~1.5 hurricane seasons: 'promising', not proven)")
    print("\n".join(lines), flush=True)
    final = "core" + ("+A" if keepA else "") + ("+B" if keepB else "")
    X = variants.get(final, variants["core+A+B"] if (keepA and keepB) else Xc)
    feats = stack.V12_FEATS + (["A_t2w", "A_frozen", "A_fzl_km"] if keepA else []) + \
        (["B_prox300", "B_vmax", "B_shield"] if keepB else [])
    # final: held-back check (section 17, check 2) + reliability (check 3), then refit on all and freeze
    model = {"feats": feats, "variant": final, "base": tag, "addons": {"A": bool(keepA), "B": bool(keepB)}, "days": {}}
    hold_gain, ok, rel_all = {}, True, {}
    for day in (1, 2, 3, 4, 5):
        d = (df.day == day).to_numpy()
        fp, hp = d & fitp, d & (df.init >= HOLD_START).to_numpy()
        month = (df.valid // 100).to_numpy()
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
        cal = iso.predict(oof[fp])
        rel = {}
        for lo, hi, nm in ((0.05, 0.15, "MRGL"), (0.15, 0.40, "SLGT"), (0.40, 0.70, "MDT")):
            s = (cal >= lo) & (cal < hi)
            rel[nm] = round(float(y[fp][s].mean()), 3) if s.sum() >= 30 else None
        ok &= (rel["MRGL"] is None or 0.05 <= rel["MRGL"] <= 0.15) and (rel["SLGT"] is None or 0.15 <= rel["SLGT"] <= 0.40) \
            and (rel["MDT"] is None or rel["MDT"] >= 0.35)
        rel_all[day] = rel
        ph = iso.predict(fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
        hn, _ = cat_bss(ph, y[hp], df.clim.values[hp], df.valid.values[hp])
        ho, _ = cat_bss(df.p_base.values[hp], y[hp], df.clim.values[hp], df.valid.values[hp])
        hold_gain[day] = (ho, hn)
        lr = fit(X[d], y[d])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                   "calib_x": [float(v) for v in iso.X_thresholds_],
                                   "calib_y": [float(v) for v in iso.y_thresholds_]}
    g13 = np.mean([hold_gain[d][1] - hold_gain[d][0] for d in (1, 2, 3)])
    g45 = np.mean([hold_gain[d][1] - hold_gain[d][0] for d in (4, 5)])
    ok &= g13 > 0 and g45 > 0
    lines.append(f"final variant {final}: held-back Jul-Oct 2026 (base -> v1.2): " +
                 ", ".join(f"D{d} {o:.4f}->{n:.4f}" for d, (o, n) in hold_gain.items()) +
                 f"; mean gain D1-3 {g13:+.4f}, D4-5 {g45:+.4f}; reliability {rel_all}")
    lines.append("VERDICT: " + (f"FREEZE v1.2 = {final}" if ok else f"do NOT freeze ({final} fails a check)"))
    print("\n".join(lines[-2:]), flush=True)
    (C.OUTPUT / f"v12_addons_{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if ok:
        path = C.MODELS / "stack_v12.json"
        path.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"frozen {path} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main(sys.argv[1])
