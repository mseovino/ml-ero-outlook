"""Section 251, final candidate W: West Coast by area, Oct-May, Days 1-3 (VALIDATION.md 251).
    V2A_TAG=2run python -m scripts.s251_package fit      -> scripts/west_area.npz (coefficients and bars for the live step) and the left-out-month maps
    V2A_TAG=2run python -m scripts.s251_package score    -> output/s251_package.txt"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import impact_overlay as IO, s251_west_coast as W, west_cool as WC

FULL = W.RAIN + W.INGR
VERS = (FULL, [c for c in FULL if not c.startswith("wet")])
KEEP = .8
AR = np.load(W.D / "area.npy").ravel()
CORE = np.load(C.PROCESSED / "s251" / "area.npy").ravel() > 0 if W.D.name == "s251d" else AR > 0
MODEL = json.loads(IO.MODEL.read_text())


def rows(d):
    """Rows of lead d: v, cell, area, X, PP category in the cell, PP Moderate or higher in the cell or next to it."""
    t, (_, PF) = np.load(W.D / "truth.npz"), W._falls()
    P = {**{int(v): c for v, c in zip(t["dates"], t["cat"]) if v < 20261014}, **PF}
    v, i, a, X = W.loadx(d)
    u = np.unique(v)
    ok = np.array([int(x) in P for x in u])[np.searchsorted(u, v)]
    v, i, a, X = v[ok], i[ok], a[ok], X[ok]
    n = {int(x): ndi.maximum_filter(P[int(x)] >= 3, 3).ravel() for x in np.unique(v)}
    c, y = np.array([P[int(x)].flat[j] for x, j in zip(v, i)]), np.array([n[int(x)][j] for x, j in zip(v, i)])
    return v, i, a, X, c, y, P


def fit():
    WC.K_DRY, WC.K_WET = .35, 1.               # Days 1-3 setting (191b)
    q = np.load(WC.SOIL_Q70)
    q70, box = q["q70"].astype(float), q["box"]
    from scripts.s191_pnw_scale import soils
    soil, maps = soils()[2], {**W._bases(), **W._falls()[0]}
    par, M = {}, {}
    for d in (1, 2, 3):
        v, i, a, X, c, y, P = rows(d)
        core = CORE[i]                                 # 251d: models and bars from the boxes with a state only, used on the coast boxes as well
        tr = (v < 20250601) & core
        L = {l: np.zeros(len(v)) for l in (1, 2, 3)}
        for l, t in ((3, y), (2, c >= 2), (1, c >= 1)):
            for k in range(1, 8):
                m = a == k
                r = m if len(np.unique(v[m & tr & t])) >= 8 else ((a >= 6) if k == 7 else (a > 0))
                for h, cols in enumerate(VERS):
                    Z = W.design(X, a, cols, False)
                    f = W.Logit().fit(Z[r & tr], t[r & tr])
                    L[l][m] += f.lin(Z[m]) / 2
                    par[f"{d}_{l}_{k}_{h}"] = np.concatenate([f.m, f.s, f.f.coef_[0], f.f.intercept_])
        G = {x: (g[1], g[2], g[0]) for (x, dd), g in maps.items() if dd == d}
        cal, fin = np.full(len(v), np.nan), np.full(len(v), np.nan)
        for x in np.unique(v[v >= 20251001]):
            if int(x) in G:
                r = np.flatnonzero(v == x)
                cal[r], fin[r] = W.lgt(G[int(x)][0].ravel()[i[r]]), G[int(x)][1].ravel()[i[r]]
        win = (v >= 20251001) & (v <= 20260531) & np.isfinite(cal) & core
        for mm in [0] + sorted({x // 100 for x in G if x <= 20260531}):
            B = np.full((3, 7, 5), np.nan)       # level, area: mean and SD of ours, mean and SD of the long record, bar
            for l in (1, 2, 3):
                for k in range(1, 8):
                    b = win & (a == k) & (v // 100 != mm)
                    st = [cal[b].mean(), cal[b].std() + 1e-6, L[l][b].mean(), L[l][b].std() + 1e-6]
                    s = ((cal - st[0]) / st[1] + (L[l] - st[2]) / st[3]) / 2
                    n = int(round(KEEP * (fin[b] >= .40 - 1e-6).sum())) if l == 3 else int((c[b] >= l).sum())
                    pool = np.sort(s[b & (fin >= .15 - 1e-6)] if l == 3 else s[b])[::-1]
                    B[l - 1, k - 1] = st + [pool[min(n, len(pool)) - 1] if n and len(pool) else np.inf]
            par[f"bars_{d}_{mm}"] = B
        from scripts import west_area as WA
        ar2 = AR.reshape(53, 119)
        for x, (cg, f0, raw) in G.items():
            r = v == x
            Lg = np.full((3, AR.size), np.nan)
            for l in (1, 2, 3):
                Lg[l - 1, i[r]] = L[l][r]
            S = WA.scores(f0, cg, Lg, par[f"bars_{d}_{x // 100 if x <= 20260531 else 0}"], ar2)
            s, was = soil.get((x, d)), (f0 >= .40 - 1e-6) & (ar2 > 0)
            cut = None if s is None else WC.pnw(f0, cg, raw, s, q70, box, d, MODEL)
            m1 = WA.moderates(f0, S, ar2, d, MODEL, W.aifs_in(x, d))
            m2 = WA.soil_step(m1, cut)
            for n, g in (("live", f0), ("M", m1), ("MH", WA.la_high(m1, Lg[2], ar2)), ("MS", m2), ("MSC", WA.california(m2, was, S, ar2, Lg[0].reshape(f0.shape)))):
                M[n, x, d] = g
    keep = {k: x for k, x in par.items() if not k.startswith("bars_") or k.endswith("_0")}
    from scripts.s137_highsep import MCLIM, QL
    from scripts.s168_ivt import _terrain
    w = AR > 0                                 # climate quantiles (areas and the 9x9 box around them) and terrain slopes: the live step needs no other file
    near = ndi.maximum_filter(AR.reshape(53, 119) > 0, 9).ravel()
    with np.load(MCLIM) as z:
        clim = {f"clim_{d}": z[f"{d}_g5_mean24_in"].reshape(len(z["centres"]), len(QL), -1)[:, :, near].astype(np.float32) for d in (1, 2, 3)}
        clim.update(centres=z["centres"], ql=np.asarray(QL))
    e, n = _terrain()[:2]
    np.savez_compressed((C.ROOT / "scripts" if W.D.name == "s251" else W.D) / "west_area.npz", area=AR.reshape(53, 119), near=near, dzde=e.ravel()[w], dzdn=n.ravel()[w], **clim, **keep)
    np.savez_compressed(W.D / "package.npz", **{f"{n}_{x}_{d}": g for (n, x, d), g in M.items()})
    print("saved", len(M) // 5, "maps x 5")


def score():
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    out, z = [], np.load(W.D / "package.npz")
    say = lambda s="": (print(s, flush=True), out.append(s))
    t, (_, PF) = np.load(W.D / "truth.npz"), W._falls()
    P = {**{int(v): c for v, c in zip(t["dates"], t["cat"]) if v < 20261014}, **PF}
    M = {n: {tuple(int(q) for q in k.split("_")[1:]): z[k].astype(float) for k in z.files if k.split("_")[0] == n} for n in ("live", "M", "MH", "MS", "MSC")}
    csi = lambda q: q[0] / max(q[1] + q[2] - q[0], 1)
    for lab, lo, hi in (("LAST WINTER (Oct 2025 - May 2026)", 20251001, 20260531), ("THIS FALL (10/14 - 12/19/2026)", 20261014, 20261219)):
        sub = {n: {k: x for k, x in m.items() if lo <= k[0] <= hi} for n, m in M.items()}
        EV, r = W.compare(sub, P, say, lab + ", Days 1-3")
        for h, e in enumerate(EV):
            say(f"     {e[0]}-{e[-1]}: " + " | ".join(f"{n} {' '.join(f'{str(x)[4:]}D{d}' for x, d in r[n]['evd'][h]) or 'none'}" for n in sub))
        for gn, gm in [("West Coast", AR > 0), ("California", (AR >= 1) & (AR <= 5)), ("Oregon / Washington", AR >= 6)] + [("  " + W.AREAS[k], AR == k) for k in range(1, 8)]:
            o = []
            for l, th, nm in ((2, .15, "Slight+"), (1, .05, "Marginal+")):
                q = {n: np.zeros(3) for n in sub}
                for n, m in sub.items():
                    for k, x in m.items():
                        f, p = (x.ravel() >= th - 1e-6) & gm, (P[k[0]].ravel() >= l) & gm
                        q[n] += [(f & p).sum(), f.sum(), p.sum()]
                o.append(f"{nm} PP {q['live'][2]:.0f}; drawn/false/CSI " + ", ".join(f"{n} {a[1]:.0f}/{a[1] - a[0]:.0f}/{csi(a):.3f}" for n, a in q.items()))
            say(f"  {gn:30s} " + " | ".join(o))
    la = AR.reshape(53, 119) == 1             # High boxes in the Los Angeles / San Diego area (exploratory, 251)
    for lab, lo, hi in (("last winter", 20251001, 20260531), ("this fall", 20261014, 20261219)):
        for n in ("live", "MH"):
            for d in (1, 2, 3):
                f = [(k[0], (x >= .70 - 1e-6) & la, P[k[0]]) for k, x in sorted(M[n].items()) if k[1] == d and lo <= k[0] <= hi]
                q = [(v, g.sum(), (p[g] >= 4).sum(), (p[g] >= 3).sum(), (ndi.maximum_filter(p >= 4, 3)[g]).sum()) for v, g, p in f if g.any()]
                tot = sum(((p >= 4) & la).sum() for _, _, p in f)
                say(f"  High, LA / San Diego, {lab}, {n} Day {d}: " + (", ".join(f"{v}: {a} boxes, PP High {b}, High within a box {e}, Moderate or High {c}" for v, a, b, c, e in q) or "none") + f" (PP High boxes in the area: {tot})")
    U, UR, FW = truth()
    for n in ("M", "MH", "MS", "MSC"):
        o2 = []
        card(f"{n}: last winter, whole country, Days 1-3", *({k: x for k, x in M[q].items() if k[0] <= 20260531} for q in ("live", n)), P, UR, FW, o2)
        for s in o2:
            say(s)
    (C.OUTPUT / f"{W.D.name}_package.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"fit": fit, "score": score}[sys.argv[1]]()
