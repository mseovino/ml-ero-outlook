"""Section 228: the fixed added-last step for overnight Day 3 (RRFS), the Day 1 update (12Z REFS) and REFS + RRFS mixes (VALIDATION.md 228, pre-registered).
    V2A_TAG=2run python -m scripts.s228_rest o3 | u1 | d1 | o2 | m2 | m3"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C
from scripts.s226_hrrr_last import IX, IY, L, PR, ratio, sea, step, vd
from scripts.s227_smooth import B23, days, smooth


def grid_(x):
    g = np.zeros(L.shape)
    g[IY, IX] = x
    return g


def warm_chain(raw, d):
    """Raw first guess {valid: land cells} -> finished outlook with today's chain (Jun-Sep days)."""
    from scripts import impact_overlay as IO
    from scripts.build_dryness import OUT, Dryness
    from scripts.early_detect_smallarea import small_rule
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s178_refit_below_mdt import chain, regime
    model, dry, SV, o = json.loads(IO.MODEL.read_text()), Dryness(), sev_grids(), {}
    model["rules"].pop("guard_R", None)
    AI = aifs_grids([(v, d) for v in raw])
    for v, x in raw.items():
        g, si = small_rule(grid_(x).astype(np.float32)), vd(v, 1 - d)
        f = OUT / f"{si}.npz"
        d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(str(si), "%Y%m%d"))["d30"]
        o[v] = np.nan_to_num(chain(IO.calibrate(g, d, v, d30, model), g, AI.get((v, d)), SV.get((v, d)), d, model, regime(si, d, L)))[IY, IX].astype(float)
    return o


def rrfs(d, midday):
    """RRFS signal {valid: land cells} for one lead."""
    from scripts.s200_rrfs_d2 import rain
    o = {}
    for p in sorted((PR / ("rrfs_12z" if midday else "rrfs_hourly")).glob("rrfs_2*.npz")):
        s, q = int(p.stem[-8:]), PR / "ffg" / f"ffg_{p.stem[-8:]}.npz"
        with np.load(p) as z:
            if "partial" in p.name or not q.exists() or f"d{d}_mean" not in z.files:
                continue
            r = rain(z[f"d{d}_mean"], z[f"d{d}_max"])
        if r is not None:
            with np.load(q) as f:
                o[vd(s, d - 1)] = ratio(r["pk1"], r["pk3"], f["ffg1"], f["ffg3"])[IY, IX]
    return o


def onto(X, V, ref, RV):
    """Signal by rank onto the distribution of ref (days RV), per season."""
    o, a, b = np.zeros_like(X), np.array([sea(v) for v in V]), np.array([sea(v) for v in RV])
    for h in np.unique(a):
        r, t = np.sort(X[a == h].ravel()), np.sort(ref[b == h].ravel())
        o[a == h] = np.interp(np.searchsorted(r, X[a == h]) / len(r), np.linspace(0, 1, len(t)), t)
    return o


def data(case):
    """(finished live maps, signals {name: days x cells}, days, truths) of one run; the first signal is the run's own."""
    from scripts import s212_seats as S
    from scripts.s200_score import REP, truth
    from scripts.s201_score import base
    from scripts.s206_unseen_fall import F as FALL
    if case in ("d1", "o2", "m2", "m3"):
        p, F, V, P, UR, W = days(case)
        R = rrfs(int(case[1]), case[0] == "m")
        k = np.array([v in R for v in V])
        V, p, F0, F = [v for v, t in zip(V, k) if t], p[k], F, F[k]
        X = onto(np.stack([R[v] for v in V]).astype(float), V, F, V)
        arms = {"REFS alone": F, "RRFS alone": X, "REFS + RRFS": (F + X) / 2}
    else:
        _, UR, W = truth()
        z = np.load(PR / "s215" / "refs.npz")
        if case == "u1":
            f, a = np.load(PR / "s221" / "fields.npz"), np.load(PR / "s217" / "finished.npz")
            B = warm_chain({v: f[f"U_{v}"] for v in (int(k[2:]) for k in f.files if k.startswith("U_")) if v <= 20260930}, 1)
            B.update({int(k.split("_")[1]): a[k][IY, IX].astype(float) for k in a.files if k.startswith("16z_")})
            X = {v: f[f"F12_{v}"] for v in B if f"F12_{v}" in f.files}
        else:
            X, r, y = rrfs(3, False), base(3), np.load(FALL)
            B = warm_chain({v: r[v] for v in X if v <= 20260930 and v in r}, 3)
            for q in REP.iterdir():
                if q.name >= "20261014" and (q / "day3_impactov.npz").exists():
                    B[vd(int(q.name), 2)] = np.nan_to_num(np.load(q / "day3_impactov.npz")["prob"])[IY, IX].astype(float)
            B.update({vd(int(k.split("_")[2]), 2): np.nan_to_num(y[k])[IY, IX].astype(float) for k in y.files if k.startswith("LIVE_impactov_") and k.endswith("_3")})
        P = S.pp(sorted(v for v in B if v <= 20261219))
        V = sorted(v for v in B if v in X and v in P and v in UR and v in W and v <= 20261219)
        p, F = np.stack([B[v] for v in V]), np.stack([X[v] for v in V]).astype(float)
        if case == "o3":
            K = [int(k[3:]) for k in z.files if k.startswith("F2_")]
            F = onto(F, V, np.stack([z[f"F2_{v}"] for v in K]).astype(float), K)
        arms = {"RRFS" if case == "o3" else "12Z REFS": F}
    return p, arms, V, P, UR, W


def main(case):
    from scripts.s225_scorecard import card
    p, arms, V, P, UR, W = data(case)
    out = []
    a = {v: grid_(x) for v, x in zip(V, p)}
    for nm, G in arms.items():
        b = {v: grid_(x) for v, x in zip(V, step(p, smooth(G, V, 2), V, B23)[0])}
        for h, k in (("all", "wc"), ("warm", "w"), ("cool", "c")):
            card(f"{case} {nm}, {h}", {v: a[v] for v in V if sea(v) in k}, b, P, UR, W, out)
    (C.OUTPUT / f"s228_{case}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
