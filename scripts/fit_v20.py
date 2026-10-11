"""Fit and test v2.0 Stage B against v1.2 (VALIDATION.md section 25). Days 1-3.

    python -m scripts.fit_v20     -> output/v20_checks.txt; models/stack_v20.json only if every check passes
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid, stack
from scripts.cap_calibration import capped_map
from scripts.fit_v12 import FIT_END, HOLD_START, fit, load
from scripts.fit_v12_addons import addon_matrix, bss, p_worse
from scripts.fit_v12r import group_of

THR = np.array([0.05, 0.15, 0.40, 0.70])
TAG = os.environ.get("V2A_TAG", "")
SFX = f"_{TAG}" if TAG else ""
SHADOW = os.environ.get("V20_SHADOW") == "1"  # section 26: save the shadow model regardless of the section-25 verdict
NAMES = ["lp_hrrr", "lp_hrrr_n5", "l_hrrr_tot", "l_hrrr_pk1", "l_hrrr_pk3", "r_hrrr_pk1", "r_hrrr_pk3", "r_hrrr_tot",
         "l_aifs_tot", "l_aifs_pk6", "r_aifs_pk6", "r_ag_pk6", "l_ffg6", "miss_hrrr", "miss_aifs", "miss_ffg"]


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def columns(g, day, n):
    """The Stage B extra columns from a getter g(name) -> array of n values (backtest rows or a flattened live grid).
    Shared by the backtest (v20_matrix) and live (scripts/live_v20.py) so both use identical transforms."""
    nan = np.full(n, np.nan, np.float32)
    get = lambda k: g(k) if g(k) is not None else nan
    col = {"l_aifs_tot": np.log1p(get("aifs_tot") / 25.4), "l_aifs_pk6": np.log1p(get("aifs_pk6") / 25.4),
           "r_aifs_pk6": np.clip(get("r_aifs_pk6"), 0, 5), "r_ag_pk6": np.clip(get("r_ag_pk6"), 0, 5),
           "l_ffg6": np.log1p(get("ffg6") / 25.4)}
    if day == 1:
        col.update({"lp_hrrr": _logit(get("p_hrrr")), "lp_hrrr_n5": _logit(get("p_hrrr_n5")),
                    "l_hrrr_tot": np.log1p(get("hrrr_tot") / 25.4), "l_hrrr_pk1": np.log1p(get("hrrr_pk1") / 25.4),
                    "l_hrrr_pk3": np.log1p(get("hrrr_pk3") / 25.4), "r_hrrr_pk1": np.clip(get("r_hrrr_pk1"), 0, 5),
                    "r_hrrr_pk3": np.clip(get("r_hrrr_pk3"), 0, 5), "r_hrrr_tot": np.clip(get("r_hrrr_tot"), 0, 5)})
    M = np.zeros((n, len(NAMES)), np.float32)
    if day == 1:
        M[:, NAMES.index("miss_hrrr")] = ~np.isfinite(get("p_hrrr"))
    M[:, NAMES.index("miss_aifs")] = ~np.isfinite(get("aifs_tot"))
    M[:, NAMES.index("miss_ffg")] = ~np.isfinite(get("ffg6"))
    for k, v in col.items():
        M[:, NAMES.index(k)] = np.nan_to_num(v, nan=0.0, posinf=5.0, neginf=0.0)
    return M


def v20_matrix(df):
    M = np.zeros((len(df), len(NAMES)), np.float32)
    for init, idx in df.groupby("init").indices.items():
        p = C.PROCESSED / f"v20_inputs{SFX}" / f"{init}.npz"
        if not p.exists():
            M[idx, NAMES.index("miss_hrrr")] = M[idx, NAMES.index("miss_aifs")] = M[idx, NAMES.index("miss_ffg")] = 1
            continue
        f = np.load(p)
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows, day = idx[j], int(day)
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            g = lambda k: f[f"{day}_{k}"][iy, ix] if f"{day}_{k}" in f.files else None
            M[rows] = columns(g, day, len(rows))
    return M


def preds(X, y, df, day, capped):
    """Out-of-sample calibrated predictions: leave-one-month-out on the fit period, fit-period model on held-back."""
    d = (df.day == day).to_numpy()
    fp, hp = d & (df.init <= FIT_END).to_numpy(), d & (df.init >= HOLD_START).to_numpy()
    month = (df.valid // 100).to_numpy()
    oof = np.zeros(len(df))
    for mo in np.unique(month[fp]):
        tr, te = fp & (month != mo), fp & (month == mo)
        oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    if capped:
        _, (cx, cy) = capped_map(oof[fp], y[fp], df.valid.values[fp])
        cal = lambda r: np.interp(r, cx, cy)
        mapping = dict(calib_x=cx, calib_y=cy)
    else:
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
        cal = iso.predict
        mapping = dict(calib_x=[float(v) for v in iso.X_thresholds_], calib_y=[float(v) for v in iso.y_thresholds_])
    p = np.full(len(df), np.nan)
    p[fp] = cal(oof[fp])
    p[hp] = cal(fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
    return p, fp, hp, mapping


def cat_table(p, y, df, m):
    cat = np.searchsorted(THR, p[m], side="right")
    best = pd.Series(y[m]).groupby(cat).transform("mean").to_numpy()
    t = pd.DataFrame({"e": (best - y[m]) ** 2, "ec": (df.clim.values[m] - y[m]) ** 2,
                      "valid": df.valid.values[m], "day": df.day.values[m]})
    return t.groupby(["day", "valid"])[["e", "ec"]].sum()


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    X20 = np.hstack([X12, v20_matrix(df)])
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    wc = df.wpc_cat.values
    lines, ok, maps = [], True, {}
    P = {"v1.2": np.full(len(df), np.nan), "v2.0": np.full(len(df), np.nan)}
    FP, HP = np.zeros(len(df), bool), np.zeros(len(df), bool)
    for day in (1, 2, 3):
        P["v1.2"][(df.day == day).to_numpy()] = preds(X12, y, df, day, False)[0][(df.day == day).to_numpy()]
        p20, fp, hp, maps[str(day)] = preds(X20, y, df, day, True)
        P["v2.0"][(df.day == day).to_numpy()] = p20[(df.day == day).to_numpy()]
        FP |= fp
        HP |= hp
        print(f"Day {day} predictions done", flush=True)
    # 1. fit-period categorical BSS
    T = {k: cat_table(v, y, df, FP) for k, v in P.items()}
    d13 = lambda t: t[t.index.get_level_values("day") <= 3]
    pb = 1 - p_worse(T["v2.0"], T["v1.2"])
    c1 = bss(T["v2.0"]) > bss(T["v1.2"]) and pb >= 0.9
    worse = [d for d in (1, 2, 3) if bss(T["v1.2"].xs(d, level="day")) - bss(T["v2.0"].xs(d, level="day")) > 0.001
             and p_worse(T["v2.0"].xs(d, level="day", drop_level=False), T["v1.2"].xs(d, level="day", drop_level=False)) >= 0.8]
    ok &= c1 and not worse
    lines.append(f"1. fit-period LOMO fair BSS Days 1-3: v1.2 {bss(T['v1.2']):.4f} -> v2.0 {bss(T['v2.0']):.4f}, "
                 f"P(better) {pb:.0%} [{'pass' if c1 else 'FAIL'}]; leads worse: {worse or 'none'}")
    for d in (1, 2, 3):
        lines.append(f"   Day {d}: {bss(T['v1.2'].xs(d, level='day')):.4f} -> {bss(T['v2.0'].xs(d, level='day')):.4f}")
    # 2. held-back (reused)
    H = {k: cat_table(v, y, df, HP) for k, v in P.items()}
    hb = {k: np.mean([bss(t.xs(d, level="day")) for d in (1, 2, 3)]) for k, t in H.items()}
    c2 = hb["v2.0"] >= hb["v1.2"]
    ok &= c2
    lines.append(f"2. held-back (reused) mean BSS: v1.2 {hb['v1.2']:.4f} -> v2.0 {hb['v2.0']:.4f} [{'pass' if c2 else 'FAIL'}]; " +
                 ", ".join(f"D{d} {bss(H['v1.2'].xs(d, level='day')):.4f}->{bss(H['v2.0'].xs(d, level='day')):.4f}" for d in (1, 2, 3)))
    # 3. not overboard
    lines.append("3. overconfidence / area (fit LOMO + held-back combined):")
    allm = FP | HP
    for day in (1, 2, 3):
        dm = allm & (df.day == day).to_numpy()
        for reg, R in (("CONUS", np.ones(len(df), bool)), ("WEST", grp == "WEST"), ("SE", grp == "SE")):
            for lo in (0.40, 0.55):
                k12, k20 = dm & R & (P["v1.2"] >= lo), dm & R & (P["v2.0"] >= lo)
                if k12.sum() >= 20 and k20.sum() >= 20:
                    e12 = abs(P["v1.2"][k12].mean() - y[k12].mean())
                    e20 = abs(P["v2.0"][k20].mean() - y[k20].mean())
                    bad = e20 > e12
                    ok &= not bad
                    lines.append(f"   Day {day} {reg:5s} {int(lo * 100)}%+: v1.2 fc {P['v1.2'][k12].mean():.2f} obs {y[k12].mean():.2f} "
                                 f"(n={k12.sum()}) | v2.0 fc {P['v2.0'][k20].mean():.2f} obs {y[k20].mean():.2f} (n={k20.sum()})"
                                 f"{' [FAIL]' if bad else ''}")
        a12 = pd.Series(P["v1.2"][dm] >= 0.4).groupby(df.valid.values[dm]).sum().mean()
        a20 = pd.Series(P["v2.0"][dm] >= 0.4).groupby(df.valid.values[dm]).sum().mean()
        k12, k20 = dm & (P["v1.2"] >= 0.4), dm & (P["v2.0"] >= 0.4)
        bad = a20 > 1.25 * a12 and y[k20].mean() < y[k12].mean()
        ok &= not bad
        lines.append(f"   Day {day} mean daily cells >= 40%: v1.2 {a12:.1f}, v2.0 {a20:.1f} (verified {y[k12].mean():.2f} vs "
                     f"{y[k20].mean():.2f}){' [FAIL]' if bad else ''}")
    # 4. early high end
    lines.append("4. early high end (ML >= 40%, WPC <= SLGT), fit LOMO + held-back:")
    for day in (1, 2, 3):
        dm = allm & (df.day == day).to_numpy() & (wc <= 2)
        h12, f12 = int((dm & (P["v1.2"] >= .4) & (y == 1)).sum()), int((dm & (P["v1.2"] >= .4) & (y == 0)).sum())
        h20, f20 = int((dm & (P["v2.0"] >= .4) & (y == 1)).sum()), int((dm & (P["v2.0"] >= .4) & (y == 0)).sum())
        bad = h12 and (h12 - h20) / h12 > 0.10 and not (f12 and (f12 - f20) / f12 > (h12 - h20) / h12)
        ok &= not bad
        lines.append(f"   Day {day}: hits {h12} -> {h20}, false alarms {f12} -> {f20}{' [FAIL]' if bad else ''}")
    # 5. big days
    lines.append("5. big days (mean daily Brier, continuous):")
    for day in (1, 2, 3):
        dm = allm & (df.day == day).to_numpy()
        t = pd.DataFrame({"v": df.valid.values[dm], "y": y[dm], "a": P["v1.2"][dm], "b": P["v2.0"][dm], "w": wc[dm]})
        g = t.groupby("v")
        per = pd.DataFrame({"cov": g.y.mean(), "wmax": g.w.max(), "a": g.apply(lambda s: np.mean((s.a - s.y) ** 2)),
                            "b": g.apply(lambda s: np.mean((s.b - s.y) ** 2))})
        for nm, s in (("WPC MDT+", per[per.wmax >= 3]), ("top-10% coverage", per[per["cov"] >= per["cov"].quantile(0.9)])):
            bad = s.b.mean() > s.a.mean()
            ok &= not bad
            lines.append(f"   Day {day} {nm:16s} n={len(s):3d}: v1.2 {s.a.mean():.5f} v2.0 {s.b.mean():.5f}, v2.0 better on "
                         f"{100 * (s.b < s.a).mean():.0f}% of days{' [FAIL]' if bad else ''}")
    lines.append("VERDICT: " + ("v2.0 passes -> candidate saved for shadow running (not live)" if ok else "v2.0 does NOT pass; v1.2 stays"))
    text = "\n".join(lines)
    print(text, flush=True)
    (C.OUTPUT / f"v20_checks{SFX}.txt").write_text(text + "\n", encoding="utf-8")
    if ok or SHADOW:
        model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + NAMES, "base": "v10",
                 "variant": "v2.0: v1.2 + Stage A HRRR + FFG ratios + AIFS Single", "days": {}}
        for day in (1, 2, 3):
            dd = (df.day == day).to_numpy()
            lr = fit(X20[dd], y[dd])
            model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                       **maps[str(day)]}
        p = C.MODELS / (f"stack_v20{SFX}.json" if ok else f"stack_v20_shadow{SFX}.json")
        p.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"saved {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
