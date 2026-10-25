"""Fit, check and (if the checks pass) freeze v1.2 — VALIDATION.md section 17.

    python -m scripts.fit_v12 {v10|v10m}
Sample: 00Z inits 2025-07-02 .. 2026-10-06, Days 1-5. Fit period .. 2026-06-30; HELD BACK 2026-07-01 .. 2026-10-06.
Base: forward-model predictions (2025 forward-test files + data/processed/base_2026_<tag>.parquet).
Truth: frozen-masked full UFVS with recovered days. All scoring in the fair categorical format.
"""
import datetime as dt
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, stack, verify

K = ["init", "day", "iy", "ix"]
THR = np.array([0.05, 0.15, 0.40, 0.70])
FIT_END, HOLD_START = 20260630, 20260701
rng = np.random.default_rng(0)


def base_2025(tag):
    cols = K + ["valid", "wpc_cat", "prob"]
    if tag == "v10m":
        a = pd.read_parquet(C.PROCESSED / "v3" / "v2_forward_d15m_pred.parquet", columns=K + ["prob"])
        b = pd.read_parquet(C.PROCESSED / "v3_d15m" / "test_pred.parquet", columns=cols)
        m = b.merge(a, on=K, suffixes=("_3", "_2"))
        m["prob"] = 0.5 * m.prob_2 + 0.5 * m.prob_3
        return m[cols]
    a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=cols)
    b = pd.read_parquet(C.PROCESSED / "v3_d15" / "blend_pred.parquet", columns=cols)
    return pd.concat([a[a.day <= 3], b[b.day >= 4]], ignore_index=True)


def load(tag):
    if tag.startswith("abl_"):  # section 57 ablation config: v10 rows with its own Days 1-3 base (scripts.ablation57)
        d = C.PROCESSED / "ablation" / tag[4:]
        parts = [pd.read_parquet(d / "base_2025.parquet"), pd.read_parquet(d / "base_2026.parquet")]
    else:
        parts = [base_2025(tag), pd.read_parquet(C.PROCESSED / f"base_2026_{tag}.parquet")]
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.init >= 20250702) & (df.init <= 20261006) & (df.wpc_cat >= 0)].copy()
    df["p_base"] = verify.smooth_oof(df)
    z = np.load(C.PROCESSED / f"{C.TRUTH}.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    df = df[df.valid.isin(list(U))].copy()
    lab = np.empty(len(df), np.int8)
    for v, idx in df.groupby("valid").indices.items():
        lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
    df["label"] = lab
    X = np.zeros((len(df), len(stack.V12_FEATS)))
    for init, idx in df.groupby("init").indices.items():
        f = np.load(C.PROCESSED / "v12_inputs" / f"{init}.npz")
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows = idx[j]
            fields = {k: f[f"{int(day)}_{k}"].astype(np.float32)[df.iy.values[rows], df.ix.values[rows]]
                      for k in stack.V12_FEATS if k != "base"}
            X[rows] = stack.v12_design(df.p_base.values[rows], fields)
    df["clim"] = verify._climatology(df)
    return df.reset_index(drop=True), X


def fit(X, y):
    neg = np.where(y == 0)[0]
    n = min(len(neg), 500_000)
    keep = np.concatenate([np.where(y == 1)[0], rng.choice(neg, size=n, replace=False)])
    w = np.where(y[keep] == 1, 1.0, len(neg) / n)
    return LogisticRegression(C=1.0, max_iter=1000).fit(X[keep], y[keep], sample_weight=w)


def cat_bss(p, y, clim, groups):
    cat = np.searchsorted(THR, p, side="right")
    best = pd.Series(y).groupby(cat).transform("mean").to_numpy()
    e, ec = (best - y) ** 2, (clim - y) ** 2
    per = pd.DataFrame({"e": e, "ec": ec, "g": groups}).groupby("g").sum()
    return 1 - per.e.sum() / per.ec.sum(), per


def boot_better(per_new, per_old):
    j = per_new.join(per_old, lsuffix="_n", rsuffix="_o")
    days = j.index.to_numpy()
    bl = [days[i:i + 14] for i in range(0, len(days), 14)]
    return np.mean([(lambda s: s.e_n.sum() / s.ec_n.sum() < s.e_o.sum() / s.ec_o.sum())(
        j.loc[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])]) for _ in range(1000)])


def main(tag):
    df, X = load(tag)
    y = df.label.to_numpy()
    print(f"{len(df):,} rows; fit-period days {df[df.init <= FIT_END].valid.nunique()}, "
          f"held-back days {df[df.init >= HOLD_START].valid.nunique()}", flush=True)
    model = {"feats": stack.V12_FEATS, "base": tag, "fit_inits": [20250702, 20261006], "days": {}}
    report, ok = [], True
    held = {"new": {}, "base": {}}
    for day in (1, 2, 3, 4, 5):
        d = (df.day == day).to_numpy()
        fitp = d & (df.init <= FIT_END).to_numpy()
        hold = d & (df.init >= HOLD_START).to_numpy()
        month = (df.valid // 100).to_numpy()
        oof = np.zeros(len(df))
        for mo in np.unique(month[fitp]):
            tr, te = fitp & (month != mo), fitp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fitp], y[fitp])
        cal = iso.predict(oof[fitp])
        b_new, per_new = cat_bss(cal, y[fitp], df.clim.values[fitp], df.valid.values[fitp])
        b_old, per_old = cat_bss(df.p_base.values[fitp], y[fitp], df.clim.values[fitp], df.valid.values[fitp])
        p = boot_better(per_new, per_old)
        c1 = p >= 0.9
        # reliability (check 3) on the calibrated out-of-fold predictions
        rel = {}
        for lo, hi, nm in ((0.05, 0.15, "MRGL"), (0.15, 0.40, "SLGT"), (0.40, 0.70, "MDT")):
            s = (cal >= lo) & (cal < hi)
            rel[nm] = (float(y[fitp][s].mean()) if s.sum() >= 30 else None, int(s.sum()))
        c3 = (rel["MRGL"][0] is None or 0.05 <= rel["MRGL"][0] <= 0.15) and \
             (rel["SLGT"][0] is None or 0.15 <= rel["SLGT"][0] <= 0.40) and (rel["MDT"][0] is None or rel["MDT"][0] >= 0.35)
        # held-back check (check 2): model fitted on the whole fit period, applied untouched
        lr_fit = fit(X[fitp], y[fitp])
        ph = iso.predict(lr_fit.predict_proba(X[hold])[:, 1])
        h_new, _ = cat_bss(ph, y[hold], df.clim.values[hold], df.valid.values[hold])
        h_old, _ = cat_bss(df.p_base.values[hold], y[hold], df.clim.values[hold], df.valid.values[hold])
        held["new"][day], held["base"][day] = h_new, h_old
        ok &= c1 and c3
        report.append(f"Day {day}: fit-period LOMO (categorical) base {b_old:.4f} -> v1.2 {b_new:.4f}, P(better) {p:.0%}"
                      f" [{'pass' if c1 else 'FAIL'}] | reliability {rel} [{'pass' if c3 else 'FAIL'}] | "
                      f"held-back Jul-Oct 2026: base {h_old:.4f} -> v1.2 {h_new:.4f}")
        print(report[-1], flush=True)
        # final model: refit on everything (fit + held-back), isotonic from the fit-period out-of-fold map
        lr = fit(X[d], y[d])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                   "calib_x": [float(v) for v in iso.X_thresholds_],
                                   "calib_y": [float(v) for v in iso.y_thresholds_]}
    g13 = np.mean([held["new"][d] - held["base"][d] for d in (1, 2, 3)])
    g45 = np.mean([held["new"][d] - held["base"][d] for d in (4, 5)])
    c2 = g13 > 0 and g45 > 0
    ok &= c2
    report.append(f"held-back mean gain: Days 1-3 {g13:+.4f}, Days 4-5 {g45:+.4f} [{'pass' if c2 else 'FAIL'}]")
    report.append("VERDICT: " + ("core passes checks 1-3 -> candidate saved (add-on tests next)" if ok else "core does NOT pass; investigate"))
    print("\n".join(report[-2:]), flush=True)
    (C.OUTPUT / f"v12_checks_{tag}.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    if ok:  # amendment: save as the core candidate; freezing waits for the add-on tests (VALIDATION.md section 17)
        path = C.MODELS / "stack_v12_core.json"
        if path.exists():
            path.rename(path.with_name(f"stack_v12_prev_{dt.datetime.now():%Y%m%d%H%M}.json"))
        path.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"saved candidate {path} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main(sys.argv[1])
