"""Section 259: summer errors that repeat by place, on top of the June 2027 summer version (VALIDATION.md 259, pre-registered).
    V2A_TAG=2run python -m scripts.s259_summer_places maps 1 | 2 | 3   -> data/processed/s259/maps{d}.npz
    V2A_TAG=2run python -m scripts.s259_summer_places score            -> output/s259.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import json
import warnings

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

warnings.filterwarnings("ignore")
D, L, SH = C.PROCESSED / "s259", grid.land_mask(), (grid.NY, grid.NX)
LINE = {1: .4138, 2: .3858, 3: .3067}          # 204b, NEW6
WARM, K0, SIG, LIM, AREA = (6, 7, 8, 9), 10., 1.5, 1., 28.
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def offsets():
    """{summer the offset is learned from: grid}"""
    T = {y: np.zeros((2, L.size)) for y in (2025, 2026)}
    for d in (1, 2, 3):
        z = np.load(C.PROCESSED / "s204" / f"d{d}.npz")
        v, c, p, y = z["v"], z["cell"], z["NEW6_p"].astype(float), z["clean_y"].astype(float)
        for s in T:
            m = (v // 10000 == s) & np.isin(v // 100 % 100, WARM) & np.isfinite(p)
            T[s][0] += np.bincount(c[m], y[m], L.size) / 3
            T[s][1] += np.bincount(c[m], p[m], L.size) / 3
    w = ndi.gaussian_filter(L.astype(float), SIG)
    f = lambda g: np.where(L, ndi.gaussian_filter(np.where(L, g.reshape(SH), 0.), SIG) / np.maximum(w, 1e-6), 0) * AREA
    return {s: np.where(L, np.clip(np.log((f(o) + K0) / (f(e) + K0)), -LIM, LIM), 0.) for s, (o, e) in T.items()}


def shuffled(b):
    from scripts import impact_overlay as IO
    reg = np.array(json.loads(IO.MODEL.read_text())["cell_region"], object).reshape(SH).astype(str)
    B = (((50 - grid.LAT2D) / 2.5).astype(int) * 100 + ((grid.LON2D + 125) / 2.5).astype(int))
    rng, o = np.random.default_rng(0), np.zeros(SH)
    for r in np.unique(reg[L]):
        m = L & (reg == r)
        u = np.unique(B[m])
        val = np.array([b[m & (B == x)].mean() for x in u])
        o[m] = rng.permutation(val)[np.searchsorted(u, B[m])]
    return o


def maps(d):
    from scripts import impact_overlay as IO, s114_scorecard as S
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    D.mkdir(exist_ok=True)
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    b = offsets()
    x = {s: shuffled(g) for s, g in b.items()}
    np.savez_compressed(D / "offsets.npz", **{f"P_{s}": g for s, g in b.items()}, **{f"X_{s}": g for s, g in x.items()})
    z = np.load(C.PROCESSED / "s204" / f"d{d}.npz")
    v = z["v"]
    m = np.isin(v // 100 % 100, WARM) & np.isfinite(z["NEW6_p"]) & (v >= 20250702) & (v <= 20260930)
    v, c, p = v[m], z["cell"][m], z["NEW6_p"][m].astype(float)
    G = {a: {} for a in "NPX"}
    for i in np.split(np.argsort(v, kind="stable"), np.flatnonzero(np.diff(np.sort(v))) + 1):
        a, other = int(v[i[0]]), 2025 if v[i[0]] // 10000 == 2026 else 2026
        for n in G:
            g = np.full(L.size, np.nan)
            g[c[i]] = p[i] if n == "N" else 1 / (1 + np.exp(-(lg(p[i]) + {"P": b, "X": x}[n][other].ravel()[c[i]])))
            G[n][a] = g.reshape(SH)
    srt = lambda n: np.sort(np.concatenate([np.nan_to_num(g[L]) for g in G[n].values()]))[::-1]
    n0, t = int((srt("N") >= LINE[d]).sum()), {"N": LINE[d]}
    for n in "PX":
        q = srt(n)
        t[n] = float((q[n0 - 1] + q[n0]) / 2)
    ML, out = {k: g for k, g in S.ml_grids().items() if k[1] == d}, {}
    ks = [(a, d) for a in G["N"] if (a, d) in ML]
    AI, SV = aifs_grids(ks), sev_grids()
    for n in G:
        mo = json.loads(json.dumps(model))
        mo["rules"].setdefault("mdt_t", {})[str(d)] = t[n]
        for k in ks:
            out[f"{n}_{k[0]}"] = np.nan_to_num(chain(G[n][k[0]], ML[k], AI.get(k), SV.get(k), d, mo, regime(init_of(*k), d, L))).astype(np.float32)
    np.savez_compressed(D / f"maps{d}.npz", **out)
    print(f"Day {d}: {len(ks)} maps, Moderate line", {n: round(q, 4) for n, q in t.items()}, flush=True)


def score():
    from scripts.s198_flash_refit import flash_grids
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    from scripts.s253_ne_moderates import full_truth
    _, UR, W = truth()
    P, F, M = full_truth(), flash_grids(), {n: {} for n in "NPX"}
    for d in (1, 2, 3):
        z = np.load(D / f"maps{d}.npz")
        for k in z.files:
            M[k[0]][int(k[2:]), d] = z[k].astype(float)
    ks = [k for k in M["N"] if k[0] in P and k[0] in UR and k[0] in W]
    out, V = [], {}
    for n, nm in (("P", "P own error by place"), ("X", "X shuffled places")):
        for lab, f in (("both directions", lambda k: True), ("learned 2025, judged 2026", lambda k: k[0] // 10000 == 2026), ("learned 2026, judged 2025", lambda k: k[0] // 10000 == 2025)):
            V[n, lab] = card(f"{nm}, {lab}", {k: M["N"][k] for k in ks if f(k)}, {k: M[n][k] for k in ks if f(k)}, P, UR, W, out)

    def csi(n, f, t, T):
        h = a = o = 0
        for k in ks:
            if f(k):
                x, y = (M[n][k] >= t - 1e-6) & L, T(k[0]) & L
                h, a, o = h + (x & y).sum(), a + x.sum(), o + y.sum()
        return h / (a + o - h)
    r, ys = {}, {"2025": lambda k: k[0] // 10000 == 2025, "2026": lambda k: k[0] // 10000 == 2026, "both": lambda k: True}
    for n in "NPX":
        for y, f in ys.items():
            r[n, y] = csi(n, f, .15, lambda v: P[v] >= 2), csi(n, f, .05, lambda v: P[v] >= 1), csi(n, f, .15, lambda v: W[v] > 0), csi(n, f, .40, lambda v: P[v] >= 3)
            out.append(f"{n} judged on {y}: PP SLGT+ {r[n, y][0]:.4f} MRGL+ {r[n, y][1]:.4f} | warnings SLGT+ {r[n, y][2]:.4f} | PP MDT+ {r[n, y][3]:.4f}")
    bs = {n: sum(((np.minimum(M[n][k], .69) - (F[k[0]] if k[0] in F else np.zeros(SH))) ** 2)[L].sum() for k in ks) for n in "NPX"}
    out.append("Brier vs flash flood reports alone, change: " + ", ".join(f"{n} {bs[n] / bs['N'] - 1:+.2%}" for n in "PX"))
    g = lambda n, i: r[n, "both"][i] - r["N", "both"][i]
    ok = {1: V["P", "both directions"] == "BETTER", 2: all(r["P", y][0] > r["N", y][0] and r["P", y][1] > r["N", y][1] and r["P", y][2] >= r["N", y][2] for y in ("2025", "2026")),
          3: bs["P"] < bs["N"], 4: g("P", 0) > g("X", 0) and g("P", 2) > g("X", 2)}
    out.append(f"Marks: {({k: bool(q) for k, q in ok.items()})} => {'PASS' if all(ok.values()) else 'FAIL'}")
    b, la, lo = np.load(D / "offsets.npz"), grid.LAT2D, grid.LON2D
    for nm, m in {"Arizona W of 110W": (la >= 31.5) & (la <= 37) & (lo >= -114.5) & (lo <= -110), "New Mexico": (la >= 31.5) & (la <= 37) & (lo >= -109) & (lo <= -103), "Florida peninsula": (la <= 30) & (lo >= -83),
                  "Dakotas / E Montana": (la >= 44) & (lo >= -107) & (lo <= -97), "KY / WV / SW VA": (la >= 36.5) & (la <= 39.5) & (lo >= -86) & (lo <= -79.5)}.items():
        q = {(n, y): [sum(((M[n][k] >= t - 1e-6) & m & L).sum() for k in ks if k[0] // 10000 == y and k[1] == 2) for t in (.05, .15)] for n in "NP" for y in (2025, 2026)}
        o = {y: [sum(((P[k[0]] >= l) & m & L).sum() for k in ks if k[0] // 10000 == y and k[1] == 2) for l in (1, 2)] for y in (2025, 2026)}
        out.append(f"{nm}: offset learned 2025 {b['P_2025'][m & L].mean():+.2f}, 2026 {b['P_2026'][m & L].mean():+.2f} | Day 2 boxes Marginal, Slight: "
                   + "; ".join(f"{y} base {q['N', y]} -> {q['P', y]}, PP {o[y]}" for y in (2025, 2026)))
    print("\n".join(out))
    (C.OUTPUT / "s259.txt").write_text("\n".join(map(str, out)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    score() if sys.argv[1] == "score" else maps(int(sys.argv[2]))
