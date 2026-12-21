"""Section 188: Days 4-5 less dependent on the GEFS (VALIDATION.md 188).
    V2A_TAG=2run python -m scripts.s188_d45_gefs   -> output/s188_d45_gefs.txt, data/processed/s188_preds.npz"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import json
import warnings

import numpy as np

from ero import config as C, grid
from ero.stack import logit

warnings.filterwarnings("ignore")
OUTF, CACHE_OUT = C.OUTPUT / "s188_d45_gefs.txt", C.PROCESSED / "s188_preds.npz"
ARMS = ("E2", "NB", "MIX", "LOW")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
GEFS_COLS = ("base", "gefs_agree", "gefs_agree_nmax", "gefs_missing")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def build():
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    z = np.load(CACHE)
    yo = z["label"].astype(float)
    df, Xc = fit_v12.load("v10")
    Aon, _, _ = addon_matrix(df)
    X = np.hstack([Xc, Aon, eps_rows(df, True)])
    feats = json.loads((C.MODELS / "stack_e2.json").read_text())["feats"]
    assert X.shape[1] == len(feats)
    keep = [i for i, f in enumerate(feats) if f not in GEFS_COLS]

    def refit(Xa):
        fit_v20.fit = lr_fit(1.0)
        p = np.full(len(df), np.nan)
        for day in (4, 5):
            fit_v12.rng = np.random.default_rng(0)
            pp = fit_v20.preds(Xa, yo, df, day, False)[0]
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        return p
    P = {"E2": refit(X), "NB": refit(X[:, keep])}
    m = np.isin(z["day"], (4, 5)) & np.isfinite(P["E2"]) & np.isfinite(P["NB"])
    q = np.load(C.PROCESSED / "early_detect_preds_s66_E2.npz")
    k = m & np.isfinite(q["p_v12"]) & ~((q["p_v12"] <= 0.1401) & (P["E2"] > 0.14))
    log(f"rows {m.sum():,}; E2 refit vs stored E2 after W / G on East-like uncapped rows: median |diff| {np.median(np.abs(P['E2'] - q['p_v12'])[k]):.5f}")
    np.savez_compressed(CACHE_OUT, v=z["valid"][m], d=z["day"][m], cell=z["iy"][m].astype(int) * grid.NX + z["ix"][m], yo=yo[m],
                        E2=P["E2"][m].astype(np.float32), NB=P["NB"][m].astype(np.float32))


def main():
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from scripts import s114_scorecard as S
    from scripts.s124_pp import pp_backtest
    if not CACHE_OUT.exists():
        build()
    z = np.load(CACHE_OUT)
    dates, T, _ = S.load_truth()
    di = {int(v): i for i, v in enumerate(dates)}
    ok = np.array([int(v) in di for v in np.unique(z["v"])])
    v, d, cell = z["v"], z["d"], z["cell"]
    m = np.isin(v, np.unique(v)[ok])
    v, d, cell = v[m], d[m], cell[m]
    P = {"E2": z["E2"][m].astype(float), "NB": z["NB"][m].astype(float)}
    lg = {a: logit(P[a]) for a in P}
    lg["MIX"] = 0.5 * lg["E2"] + 0.5 * lg["NB"]
    lg["LOW"] = np.minimum(lg["E2"], lg["MIX"])
    I = T["I"].reshape(len(dates), -1)
    y = I[[di[int(x)] for x in v], cell].astype(float)
    reg = S.regions().ravel()[cell].astype(str)
    cool = np.isin(v // 100 % 100, COOL)
    mon = v // 100
    st = np.char.add(np.char.add(reg, "|"), np.where(cool, "c", "w"))
    us = np.unique(st)
    oh = (st[:, None] == us[None]).astype(float)
    F = {a: np.full(len(v), np.nan) for a in ARMS}
    for a in ARMS:                                   # same recalibration to the impact truth for every arm, leave-one-month-out
        for day in (4, 5):
            k = d == day
            X = np.column_stack([lg[a], oh])[k]
            yy, mm, o = y[k], mon[k], np.full(k.sum(), np.nan)
            for q in np.unique(mm):
                tr = mm != q
                f = LogisticRegression(C=1.0, max_iter=100, solver="newton-cholesky").fit(X[tr], yy[tr])
                iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(f.predict_proba(X[tr])[:, 1], yy[tr])
                o[~tr] = iso.predict(f.predict_proba(X[~tr])[:, 1])
            F[a][k] = o
    east = ~np.isin(reg, ("Pacific", "WEST other", ""))
    land = reg != ""
    strata = {"ALL": land, "East cool": land & east & cool, "East warm": land & east & ~cool, "West cool": land & ~east & cool, "West warm": land & ~east & ~cool}
    days = np.unique(v)
    ix = np.searchsorted(days, v)
    blk = [np.arange(i, min(i + 7, len(days))) for i in range(0, len(days), 7)]
    res = {}
    log(f"valid days {len(days)} ({days[0]}..{days[-1]}), rows {len(v):,}\n\nBrier skill vs the impact truth (Days 4-5, leave-one-month-out), and chance the arm beats E2 (7-day blocks, seeds 0-2):")
    for n, k in strata.items():
        ref = np.bincount(ix[k], (y[k].mean() - y[k]) ** 2, len(days))
        se = {a: np.bincount(ix[k], (F[a][k] - y[k]) ** 2, len(days)) for a in ARMS}
        row = []
        for a in ARMS:
            pb = []
            for seed in range(3):
                rng = np.random.default_rng(seed)
                w = [np.concatenate([blk[i] for i in rng.integers(0, len(blk), len(blk))]) for _ in range(1000)]
                pb.append(np.mean([se[a][x].sum() < se["E2"][x].sum() for x in w]))
            res[(n, a)] = (1 - se[a].sum() / ref.sum(), pb)
            row.append(f"{a} {res[(n, a)][0]:.4f}" + ("" if a == "E2" else f" ({min(pb):.0%}-{max(pb):.0%})"))
        log(f"  {n:10s} " + " | ".join(row))
    log("\nRules (188): East cool gain with P >= 80% at every seed; ALL not lower; no other stratum with P(better) < 10%")
    for a in ARMS[1:]:
        c1 = res[("East cool", a)][0] > res[("East cool", "E2")][0] and min(res[("East cool", a)][1]) >= .8
        c2 = res[("ALL", a)][0] >= res[("ALL", "E2")][0]
        c3 = all(max(res[(n, a)][1]) >= .10 for n in ("East warm", "West cool", "West warm"))
        log(f"  {a}: {c1} {c2} {c3} => {'SUPPORTED' if c1 and c2 and c3 else 'not supported'}")
    log("\nDiagnostic: East cells with recalibrated E2 >= .15, by how far E2 is above the model without the GEFS (logit difference):")
    PP = pp_backtest({int(x) for x in days if 20250702 <= x <= 20260930})
    pp = np.array([PP[int(a)].ravel()[c] if int(a) in PP else 255 for a, c in zip(v, cell)])
    df_ = lg["E2"] - lg["NB"]
    for nm, s in (("cool", cool), ("warm", ~cool)):
        for lo, hi in ((-9, -.5), (-.5, .0), (0, .5), (.5, 1), (1, 9)):
            k = land & east & s & (F["E2"] >= .15) & (df_ >= lo) & (df_ < hi) & (pp < 255)
            if k.any():
                log(f"  {nm} {lo:+.1f}..{hi:+.1f}: {k.sum():5d} cells, {len(np.unique(v[k])):3d} days | forecast " + " ".join(f"{a} {F[a][k].mean():.2f}" for a in ARMS)
                    + f" | observed impact {y[k].mean():.2f}, PP SLGT+ {np.mean(pp[k] >= 2):.2f}, MDT+ {np.mean(pp[k] >= 3):.2f}")
    log("\nEast cells at >= .15 / .25 / .40 (cells, days, share PP SLGT+, share PP MDT+):")
    for nm, s in (("cool", cool), ("warm", ~cool)):
        for t in (.15, .25, .40):
            log(f"  {nm} {t:.2f}: " + " | ".join(f"{a} {k.sum()}, {len(np.unique(v[k]))}, {np.mean(pp[k] >= 2):.2f}, {np.mean(pp[k] >= 3):.2f}" if k.any() else f"{a} 0"
                                               for a in ARMS for k in [land & east & s & (F[a] >= t) & (pp < 255)]))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
