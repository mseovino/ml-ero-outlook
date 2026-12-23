"""Section 241: how easily each place floods for the same rain, from 2007-2025 warnings and Stage IV rain (VALIDATION.md 241, pre-registered).
    V2A_TAG=2run python -m scripts.s241_local_index build | steps A|B|P u|i | score Au|Ai|..   (u = 241, i = 241b)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s239_sofar import apply, table

PR = C.PROCESSED
D = PR / "s241"
D.mkdir(exist_ok=True)
L = grid.land_mask()
WARM = (6, 7, 8, 9)
sea = lambda v: "w" if v // 100 % 100 in WARM else "c"


def offices():
    """CWA of every land cell, as scripts/office_scale.py."""
    from shapely import STRtree, points
    from scripts.office_scale import cwas
    K = cwas()
    o = np.full(L.shape, "", object)
    h = STRtree([g for _, g in K]).query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    o.flat[h[0]] = [K[k][0] for k in h[1]]
    o[~L] = ""
    no = o == ""                                             # coastal cells centred over water: the nearest office
    i = ndi.distance_transform_edt(no, return_distances=False, return_indices=True)
    return np.where(L, o[tuple(i)], "")


def build():
    from scripts import s114_scorecard as G7
    q, q2 = np.load(PR / "st4_cell_daily.npz"), np.load(PR / "st4_q2_filled.npz")["q2"][L]
    row = {int(v): i for i, v in enumerate(q["dates"])}
    R = q["q"][:, L.ravel()]
    X, Y, V = [], [], []
    for f in ("ffw_truth_hist.npz", "ffw_truth.npz"):
        z = np.load(PR / f)
        k = [i for i, v in enumerate(z["dates"]) if int(v) < 20250701 and int(v) in row]
        V += [int(z["dates"][i]) for i in k]
        X.append(R[[row[int(z["dates"][i])] for i in k]])
        Y.append(z["obs"][k][:, L].astype(bool))
    X, Y, V = np.concatenate(X), np.concatenate(Y), np.array(V)
    print(len(V), "days", V.min(), V.max(), "| units check: median 2-yr rain", round(float(np.median(q2)), 1), ", 99.9% of daily rain", round(float(np.nanquantile(X[::20], .999)), 1), flush=True)
    r, ok, ss = X / q2, np.isfinite(X) & (X >= 5), (V // 100 % 100 % 12) // 3
    ed = np.quantile(r[ok][::50], np.linspace(0, 1, 16)[1:-1])
    b, E = np.searchsorted(ed, np.where(ok, r, 0)), np.zeros(X.shape, np.float32)
    for s in range(4):
        d = ss == s
        n, h = np.bincount(b[d][ok[d]], minlength=15), np.bincount(b[d][ok[d]], weights=Y[d][ok[d]], minlength=15)
        p = h / np.maximum(n, 1)
        E[d] = np.where(ok[d], p[b[d]], 0)
        print(("DJF", "MAM", "JJA", "SON")[s], "warned share from light to heavy rain:", np.round(100 * p, 1).tolist(), flush=True)
    O = (Y & ok).sum(0).astype(float)
    E = E.sum(0).astype(float)

    def sm(x):
        g = np.zeros(L.shape)
        g[L] = x
        return ndi.gaussian_filter(g, 1, mode="constant") / np.maximum(ndi.gaussian_filter(L.astype(float), 1, mode="constant"), 1e-6)
    A = np.where(L, np.log((sm(O) + 5) / (sm(E) + 5)), np.nan)
    of, B = offices(), A.copy()
    for c in set(of[L]):
        m = (of == c) & L
        B[m] = A[m] - A[m].mean()
    rg, P, rng = G7.regions().astype(str), B.copy(), np.random.default_rng(0)
    for g in np.unique(rg[L]):
        i = np.flatnonzero((L & (rg == g)).ravel())
        P.flat[i] = B.flat[rng.permutation(i)]
    np.savez_compressed(D / "index.npz", A=A, B=B, P=P, O=sm(O), E=sm(E), office=of.astype(str))
    print("expected and observed warned days per cell, total", round(E.sum()), round(O.sum()), "| index spread (sd) A", round(float(np.nanstd(A)), 2), "B", round(float(np.nanstd(B[L])), 2))
    for n, y, x in (("Dothan AL", 31.2, -85.4), ("Enterprise AL", 31.3, -85.85), ("Fort Walton Beach FL", 30.45, -86.6), ("Crestview FL", 30.75, -86.6), ("Marianna FL", 30.8, -85.2), ("Panama City FL", 30.2, -85.6), ("Tallahassee FL", 30.45, -84.3),
                    ("Albany GA", 31.6, -84.2), ("Bainbridge GA", 30.9, -84.6), ("Valdosta GA", 30.8, -83.3), ("Mobile AL", 30.7, -88.05), ("Pensacola FL", 30.45, -87.2), ("Montgomery AL", 32.4, -86.3)):
        i = np.unravel_index(np.argmin(np.where(L, (grid.LAT2D - y) ** 2 + (grid.LON2D - x) ** 2, 99)), L.shape)
        print(f"  {n:22s} {of[i]}  floods {np.exp(A[i]):.2f} x as often as the same rain does nationally; {np.exp(B[i]):.2f} x its own office's average  ({sm(O)[i]:.0f} warned days, {sm(E)[i]:.0f} expected)")


def steps(arm, truth_="u"):
    """Finished maps of 238 (arm T) with the index as a last step; every month with tables from the other months of its season."""
    from scripts.s200_score import truth
    ix, z, (_, UR, W) = np.load(D / "index.npz")[arm][L], np.load(PR / "s238" / "maps_T_s0.npz"), truth()
    if truth_ == "i":                                        # 241b: warnings or flash flood reports
        FL = {int(k): g for k, g in np.load(PR / "s200" / "flash.npz").items()}
        UR = {v: W[v].astype(bool) | FL.get(v, np.zeros_like(L)) for v in UR if v in W}
    out, st = {}, {}
    for d in range(1, 6):
        V = sorted(int(k[:-2]) for k in z.files if k.endswith(f"_{d}") and int(k[:-2]) in UR)
        p, y = np.stack([z[f"{v}_{d}"][L] for v in V]).astype(float), np.stack([UR[v][L] for v in V]).astype(float)
        X, mo, se = np.broadcast_to(ix, p.shape)[None], np.array([v // 100 for v in V]), np.array([sea(v) for v in V])
        for m in np.unique(mo):
            own = mo == m
            tr = (mo != m) & (se == se[own][0])
            t = table(p[tr], X[:, tr], y[tr])
            st.setdefault(f"D{d}{se[own][0]}", []).append(round(float(t[1][0]), 2))
            q = apply(p[own], X[:, own], t)
            for v, x in zip(np.array(V)[own], q):
                g = np.zeros(L.shape, np.float32)
                g[L] = x
                out[f"{v}_{d}"] = g
    np.savez_compressed(D / f"maps_{arm}{truth_}.npz", **out)
    print(arm, truth_, len(out), "maps; strengths by left-out month", st, flush=True)


def score(arm):
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    a, b, (_, UR, W) = np.load(PR / "s238" / "maps_T_s0.npz"), np.load(D / f"maps_{arm}.npz"), truth()
    FL = {int(k): g for k, g in np.load(PR / "s200" / "flash.npz").items()}
    ks = sorted(tuple(map(int, k.split("_"))) for k in b.files)
    P, out = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in ks})).items()}, []
    ks = [k for k in ks if k[0] in P and k[0] in UR and k[0] in W]
    A, B = ({k: z[f"{k[0]}_{k[1]}"] for k in ks} for z in (a, b))
    for nm, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        for h in ("all", "w", "c"):
            K = [k for k in ks if k[1] in days and h in ("all", sea(k[0]))]
            card(f"{arm} {nm}, {dict(all='all', w='warm', c='cool')[h]}", {k: A[k] for k in K}, B, P, UR, W, out)
            r = [sum((((np.nan_to_num(G[k]) - FL.get(k[0], np.zeros_like(L))) ** 2)[L & (A[k] < .40)]).sum() for k in K) for G in (A, B)]
            out.append(f"   reports alone: Brier change {r[1] / r[0] - 1:+.2%}")
    print("\n".join(out), flush=True)
    (C.OUTPUT / f"s241_{arm}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "steps": lambda: steps(*sys.argv[2:4]), "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
