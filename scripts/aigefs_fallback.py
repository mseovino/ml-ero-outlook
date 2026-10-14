"""Section 39: AIGEFS-missing fallback test (rules: VALIDATION.md section 39).

Held-back Jul-Oct 2026, Days 1-3; v2.0 stack (logistic, lr_fit(1.0) as the prediction cache) fitted on the fit period,
capped calibration map from its fit-period out-of-sample predictions. Inputs: TRUE / MISSING (simulated outage) /
FALLBACK (previous init's AIGEFS for lead day+1, same valid day). Official masked UFVS.
    V2A_TAG=2run python -m scripts.aigefs_fallback   -> output/aigefs_fallback.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt

import numpy as np

from ero import config as C, stack

REPORT = C.OUTPUT / "aigefs_fallback.txt"
AIG = ["aigefs_p25", "aigefs_p50", "aigefs_mean", "aigefs_std", "aigefs_p25_nmax", "aigefs_p50_nmax", "aigefs_mean_nmax",
       "aigefs_std_nmax"]


def col(f, x):
    x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0)
    return x if f in stack.V12_LINEAR else stack.logit(x)


def main():
    from scripts import fit_v12, fit_v20
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.stack_alternatives import lr_fit
    lines = ["Section 39: AIGEFS-missing fallback (held-back Jul-Oct 2026, Days 1-3, official masked UFVS)."]
    df, Xc = fit_v12.load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    V = fit_v20.v20_matrix(df)
    X = np.hstack([Xc, A, V]).astype(np.float64)
    nc = Xc.shape[1] + A.shape[1]
    jf = {f: stack.V12_FEATS.index(f) for f in AIG + ["aigefs_missing"]}
    jr = nc + fit_v20.NAMES.index("r_ag_pk6")
    XM, XF = X.copy(), X.copy()
    elig = np.zeros(len(df), bool)
    hold = (df.init >= fit_v12.HOLD_START).to_numpy() & (df.day <= 3).to_numpy()
    for (init, day), idx in df[hold].groupby(["init", "day"]).indices.items():
        rows = np.where(hold)[0][idx]
        prev = (dt.datetime.strptime(str(init), "%Y%m%d") - dt.timedelta(days=1)).strftime("%Y%m%d")
        pc, pp = C.PROCESSED / "v12_inputs" / f"{init}.npz", C.PROCESSED / "v12_inputs" / f"{prev}.npz"
        vp = C.PROCESSED / "v20_inputs_2run" / f"{prev}.npz"
        if not (pc.exists() and pp.exists() and vp.exists()):
            continue
        cur, old, vold = np.load(pc), np.load(pp), np.load(vp)
        d2 = int(day) + 1
        if f"{d2}_aigefs_mean" not in old.files:
            continue
        has_r = f"{d2}_r_ag_pk6" in vold.files  # v2.0 inputs stop at Day 3: Day 3 falls back on the v1.2 fields only
        iy, ix = df.iy.values[rows], df.ix.values[rows]
        ok = (cur[f"{day}_aigefs_missing"][iy, ix] == 0) & (old[f"{d2}_aigefs_missing"][iy, ix] == 0)
        rows, iy, ix = rows[ok], iy[ok], ix[ok]
        if not len(rows):
            continue
        elig[rows] = True
        for f in AIG:
            XM[rows, jf[f]] = col(f, np.full(len(rows), np.nan))
            XF[rows, jf[f]] = col(f, old[f"{d2}_{f}"][iy, ix])
        XM[rows, jf["aigefs_missing"]] = col("aigefs_missing", np.ones(len(rows)))
        XF[rows, jf["aigefs_missing"]] = col("aigefs_missing", np.zeros(len(rows)))
        XM[rows, jr] = 0.0  # columns(): clip(NaN) -> nan_to_num 0
        XF[rows, jr] = np.clip(np.nan_to_num(vold[f"{d2}_r_ag_pk6"][iy, ix], nan=0.0), 0, 5) if has_r else 0.0
    lines.append(f"eligible held-back rows {elig.sum()} on {df[elig].valid.nunique()} valid days")
    P = {k: np.full(len(df), np.nan) for k in ("TRUE", "MISSING", "FALLBACK")}
    fit_v20.fit = lr_fit(1.0)
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        _, fp, hp, mapping = fit_v20.preds(X, y, df, day, True)
        fit_v12.rng = np.random.default_rng(1)
        m = fit_v20.fit(X[fp], y[fp])
        sel = hp & elig
        for k, XX in (("TRUE", X), ("MISSING", XM), ("FALLBACK", XF)):
            P[k][sel] = np.interp(m.predict_proba(XX[sel])[:, 1], mapping["calib_x"], mapping["calib_y"])
        print(f"day {day} done", flush=True)
    m = elig & np.isfinite(P["TRUE"])
    B = {k: np.mean((P[k][m] - y[m]) ** 2) for k in P}
    T = {k: fit_v20.cat_table(P[k], y, df, m) for k in P}
    vals = df.valid.values[m]
    days = np.unique(vals)
    blocks = [days[i:i + 14] for i in range(0, len(days), 14)]
    se = {k: (P[k][m] - y[m]) ** 2 for k in P}
    rng = np.random.default_rng(0)
    diffs = []
    bidx = [np.isin(vals, b) for b in blocks]
    for _ in range(2000):
        pick = rng.integers(0, len(blocks), len(blocks))
        mm = np.concatenate([np.where(bidx[i])[0] for i in pick])
        diffs.append(se["FALLBACK"][mm].mean() - se["MISSING"][mm].mean())
    pw = float(np.mean(np.array(diffs) >= 0))
    nd = len(days)
    for k in P:
        lines.append(f"{k:8s}: Brier {B[k]:.6f}; fair BSS {bss(T[k]):.4f}; cells >= 40% per day {np.sum(P[k][m] >= 0.4) / nd:.2f}; "
                     f"mean |p - p_TRUE| {np.mean(np.abs(P[k][m] - P['TRUE'][m])):.4f}")
    gap = (B["MISSING"] - B["FALLBACK"]) / max(B["MISSING"] - B["TRUE"], 1e-12)
    lines.append(f"share of the MISSING-vs-TRUE Brier gap closed by FALLBACK: {gap:.0%}; P(FALLBACK worse than MISSING) {pw:.0%}")
    for d in (1, 2, 3):
        md = m & (df.day == d).to_numpy()
        lines.append(f"   Day {d}: Brier TRUE {np.mean((P['TRUE'][md] - y[md]) ** 2):.6f} MISSING {np.mean((P['MISSING'][md] - y[md]) ** 2):.6f} "
                     f"FALLBACK {np.mean((P['FALLBACK'][md] - y[md]) ** 2):.6f}; cells >= 40%/day TRUE {np.sum(P['TRUE'][md] >= .4) / nd:.1f} "
                     f"MISSING {np.sum(P['MISSING'][md] >= .4) / nd:.1f} FALLBACK {np.sum(P['FALLBACK'][md] >= .4) / nd:.1f}")
    r1 = B["FALLBACK"] < B["MISSING"] and pw < 0.20
    r2 = bss(T["FALLBACK"]) >= bss(T["MISSING"]) - 0.001
    lines.append(f"(1) Brier better than MISSING with P(worse) < 20%: {r1}; (2) fair BSS not worse: {r2}")
    lines.append(f"\nVERDICT: {'adopt the fallback (section 39)' if r1 and r2 else 'fallback not adopted (section 39)'}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
