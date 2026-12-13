"""Section 168: AR / IVT / duration / terrain inputs for the high end - phase 0 signal test (VALIDATION.md 168).
    python -m scripts.s168_ivt build   -> data/processed/research/s168_ivt.npz (IVT features aligned with the s164 table)
    python -m scripts.s168_ivt run     -> output/s168_ivt.txt
"""
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s142_highmodel import LGB_PARAMS, LGB_ROUNDS
from scripts.s159_clean_truth import auc_boot
from scripts.s160_ingredients import ING
from scripts.s164_two_tier import TABLE as T164, init_of

OUT = C.PROCESSED / "research" / "s168_ivt.npz"
OUTF = C.OUTPUT / "s168_ivt.txt"
INAMES = ["ivt_max", "ivt_nb3", "ivt_dur", "upslope_max", "relief_log", "slope_p90"]
G0 = 9.80665
DP = {"850": 22500.0, "700": 17500.0, "500": 20000.0}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def _terrain():
    z = np.load(C.PROCESSED / "terrain_hyps.npz")["q"][10].astype(float)
    dy = 0.5 * 111.0e3
    dx = dy * np.cos(np.deg2rad(grid.LAT2D))
    dzdn = -np.gradient(z, axis=0) / dy          # rows run north -> south
    dzde = np.gradient(z, axis=1) / dx
    s = np.load(C.PROCESSED / "s132_terrain.npz")
    return dzde, dzdn, s["relief_log"].astype(float), s["slope_p90"].astype(float)


TER = None


def ivt_feats(init, d):
    """{name: grid} for lead d, or None."""
    global TER
    if TER is None:
        TER = _terrain()
    dzde, dzdn, relief, slope = TER
    p = ING / (f"refi_{init}.npz" if init < 20200101 else f"opi_{init}.npz")
    if not p.exists():
        return None
    with np.load(p) as zf:
        F, names = zf["fields"].astype(np.float32), [str(n) for n in zf["names"]]
    g = lambda n: np.nan_to_num(F[names.index(n)].astype(float))
    iu = sum(g(f"q{l}") * g(f"u{l}") * dp for l, dp in DP.items()) / G0
    iv = sum(g(f"q{l}") * g(f"v{l}") * dp for l, dp in DP.items()) / G0
    mag = np.hypot(iu, iv)                                    # (10, NY, NX)
    up = np.maximum(iu * dzde + iv * dzdn, 0.0) * 1000.0      # per km of rise
    t0, t1 = 2 * (d - 1), 2 * (d - 1) + 1
    win = [t for t in (t0 - 1, t0, t1, t1 + 1) if 0 <= t < mag.shape[0]]
    nb = np.stack([ndi.maximum_filter(mag[t], 3) for t in win])
    return {"ivt_max": mag[[t0, t1]].max(0), "ivt_nb3": ndi.maximum_filter(mag[[t0, t1]].max(0), 3),
            "ivt_dur": (nb >= 250).sum(0).astype(float), "upslope_max": up[[t0, t1]].max(0),
            "relief_log": relief, "slope_p90": slope}


def build():
    Z = np.load(T164)
    out = {}
    for d in (1, 2, 3):
        v, idx = Z[f"{d}_v"], Z[f"{d}_i"]
        X = np.full((len(v), len(INAMES)), np.nan, np.float32)
        days = np.unique(v)
        for j, day in enumerate(days):
            s = np.flatnonzero(v == day)
            G = ivt_feats(init_of(int(day), d), d)
            if G is not None:
                X[s] = np.column_stack([G[n].ravel()[idx[s]] for n in INAMES])
            if j % 1000 == 0:
                print(f"Day {d}: {j}/{len(days)}", flush=True)
        out[f"{d}_Xv"] = X
        print(f"Day {d}: rows {len(v)}, missing IVT {int(np.isnan(X[:, 0]).sum())}", flush=True)
    np.savez_compressed(OUT, **out)


def run():
    import lightgbm as lgb
    from scripts import s114_scorecard as S
    REG = S.regions()
    Z, V = np.load(T164), np.load(OUT)
    log("Section 168: AUC(B = A + IVT) - AUC(A = 164 RIO); fit 2008-2019, test 2021-09 .. 2026-09; seeds 168, 2")
    gate, res = [], {}
    for d in (1, 2, 3):
        v, i = Z[f"{d}_v"], Z[f"{d}_i"]
        A = np.column_stack([Z[f"{d}_X"], Z[f"{d}_Xi"], Z[f"{d}_Xo"]])
        B = np.column_stack([A, V[f"{d}_Xv"]])
        reg = REG.ravel()[i]
        west = np.isin(reg, ["Pacific", "WEST other"])
        dev = v <= 20191231
        te = (v >= 20210901) & (v <= 20260930)
        for tg in ("yM", "yH"):
            y = Z[f"{d}_{tg}"].astype(float)
            pa = lgb.train(LGB_PARAMS, lgb.Dataset(A[dev], y[dev]), LGB_ROUNDS).predict(A[te])
            pb = lgb.train(LGB_PARAMS, lgb.Dataset(B[dev], y[dev]), LGB_ROUNDS).predict(B[te])
            for nm, sub in (("West", west[te]), ("CONUS", np.ones(te.sum(), bool))):
                yy = y[te][sub]
                if yy.sum() < 5:
                    log(f"  Day {d} {tg} {nm}: {int(yy.sum())} positives - not scored"); continue
                dd = v[te][sub]
                u, di = np.unique(dd, return_inverse=True)
                pt, ci = auc_boot(pb[sub], pa[sub], yy, di, len(u), seeds=(168, 2), n=1000)
                lo = min(ci[s][0] for s in ci)
                res[(d, tg, nm)] = lo
                log(f"  Day {d} {tg} {nm:5s}: rows {int(sub.sum())}, pos {int(yy.sum())} (dev pos {int(y[dev][west[dev] if nm == 'West' else slice(None)].sum())}) | "
                    f"AUC A {pt[2]:.3f} B {pt[1]:.3f} diff {pt[0]:+.3f} CI lo {lo:+.3f}")
            if tg == "yH" and d == 1:
                imp = lgb.train(LGB_PARAMS, lgb.Dataset(B[dev], y[dev]), LGB_ROUNDS).feature_importance("gain")
                n0 = A.shape[1]
                log("    Day 1 HIGH gain share of IVT features: " + ", ".join(
                    f"{n} {imp[n0 + j] / imp.sum():.3f}" for j, n in enumerate(INAMES)))
    passH = any(res.get((d, "yH", "West"), -1) > 0 for d in (1, 2))
    passM = sum(res.get((d, "yM", "West"), -1) > 0 for d in (1, 2, 3)) >= 2
    log(f"\nGate: West HIGH Day 1 or 2 CI > 0: {passH}; West MDT+ CI > 0 at >= 2 days: {passM}")
    log("=> PASS: signal exists, proceed to phase 1" if (passH or passM) else "=> FAIL: no AR/IVT signal beyond 164 features")
    # descriptive cases
    log("\n=== Descriptive: IVT features in the cases (max over land cells of the region) ===")
    from scripts.s124_pp import L
    for lab, init, d, regs in (("12/01 CA Day 3", 20261129, 3, ["Pacific", "WEST other"]), ("12/01 CA Day 2", 20261130, 2, ["Pacific", "WEST other"]),
                               ("12/01 CA Day 1", 20261201, 1, ["Pacific", "WEST other"]), ("12/14 FL Day 2", 20261213, 2, ["SE"])):
        G = ivt_feats(init, d)
        if G is None:
            log(f"  {lab}: no ingredient file"); continue
        m = L & np.isin(REG, regs)
        log(f"  {lab}: " + ", ".join(f"{n} {np.nanmax(G[n][m]):.1f}" for n in INAMES[:4]))
    for d in (1, 2):
        v, i = Z[f"{d}_v"], Z[f"{d}_i"]
        reg = REG.ravel()[i]
        for nm, rr in (("West", ["Pacific", "WEST other"]), ("SE", ["SE"])):
            s = np.isin(reg, rr)
            yH, X = Z[f"{d}_yH"][s], V[f"{d}_Xv"][s]
            log(f"  history Day {d} {nm}: PP HIGH rows {int(yH.sum())} / {int(s.sum())}; median ivt_max HIGH {np.nanmedian(X[yH, 0]):.0f} vs other "
                f"{np.nanmedian(X[~yH, 0]):.0f}; p90 {np.nanpercentile(X[yH, 0], 90):.0f} vs {np.nanpercentile(X[~yH, 0], 90):.0f}; "
                f"median upslope HIGH {np.nanmedian(X[yH, 3]):.1f} vs {np.nanmedian(X[~yH, 3]):.1f}; median dur {np.nanmedian(X[yH, 2]):.1f} vs {np.nanmedian(X[~yH, 2]):.1f}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]]()
