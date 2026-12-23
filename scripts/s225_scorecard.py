"""Section 225: the fixed scorecard for "better" (VALIDATION.md 225).  card(name, A, B, P, UR, W): A live, B candidate, {key: grid}, key = valid or (valid, day).
    V2A_TAG=2run python -m scripts.s225_scorecard"""
import datetime as dt

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as G7

L = grid.land_mask()
_r = G7.regions().astype(str)
REG = {"SE": _r == "SE", "NE": _r == "NE", "PLAINS": _r == "PLAINS", "MDWST": _r == "MDWST", "WEST": np.isin(_r, ["Pacific", "WEST other"])}
csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
tri = lambda a, b: ((a & b).sum(), a.sum(), b.sum())


def card(name, A, B, P, UR, W, out):
    val = lambda k: k[0] if isinstance(k, tuple) else k
    ks = sorted(k for k in A if k in B and val(k) in P and val(k) in UR and val(k) in W)
    od = np.array([dt.datetime.strptime(str(val(k)), "%Y%m%d").toordinal() for k in ks])
    n = len(ks)
    T, E, X, R = np.zeros((n, 2, 4, 3)), np.zeros((n, 2)), np.zeros((n, 6)), np.zeros((n, len(REG), 2, 2, 3))
    for i, k in enumerate(ks):
        p, u, w = P[val(k)], UR[val(k)].astype(bool) & L, W[val(k)].astype(bool) & L
        fs = [np.nan_to_num(np.asarray(g[k], float)) for g in (A, B)]
        lo = L & (fs[0] < .40) & (fs[1] < .40)
        for j, f in enumerate(fs):
            s, m = (f >= .15) & L, (f >= .40) & L
            T[i, j] = tri((f >= .05) & L, (p >= 1) & L), tri(s, (p >= 2) & L), tri(m, (p >= 3) & L), tri(s, w)
            E[i, j] = ((f - u)[lo] ** 2).sum()
            X[i, 2 + j], X[i, 4 + j] = (m & (p < 2)).sum(), (m & w).sum()
            for r, g in enumerate(REG.values()):
                R[i, r, j] = tri(s & g, (p >= 2) & g & L), tri(s & g, u & g)
        new = (fs[1] >= .15) & (fs[0] < .15) & L
        X[i, :2] = new.sum(), (new & u).sum()
    g = np.unique(od // 7, return_inverse=True)[1]
    c = lambda a: np.stack([a[g == j].sum(0) for j in range(g.max() + 1)])
    pick = np.random.default_rng(0).integers(0, g.max() + 1, (4000, g.max() + 1))
    Y, Z, t, x = csi(c(T)[pick].sum(1)), c(E)[pick].sum(1), csi(T.sum(0)), X.sum(0)
    ev = {0: [0, 0], 1: [0, 0]}
    for r in range(len(REG)):
        act = np.unique(od[(R[:, r, :, 0, 1].sum(1) > 0) | (R[:, r, 0, 0, 2] > 0)])
        for e in np.split(act, np.flatnonzero(np.diff(act) > 1) + 1) if len(act) else []:
            q = csi(R[np.isin(od, e), r].sum(0))
            for h in (0, 1):
                a = round(q[1, h] - q[0, h], 4)
                ev[h][0] += a > 0
                ev[h][1] += a < 0
    pb, pw, bw = (Y[:, 1, 1] > Y[:, 0, 1]).mean(), (Y[:, 1, 3] < Y[:, 0, 3]).mean(), (Z[:, 1] > Z[:, 0]).mean()
    e = E.sum(0)
    ok = {"UFVS probability": bw < .5 and x[1] >= .15 * x[0], "PP size/placement": t[1, 1] > t[0, 1] and pb >= .9 and t[1, 0] >= t[0, 0] - .002, "warnings": pw < .5,
          "Moderates": t[1, 2] >= t[0, 2] - .010 and x[3] <= 1.1 * x[2], "storms": all(b > w for b, w in ev.values())}
    v = "BETTER" if all(ok.values()) else "TRADE-OFF" if ok["PP size/placement"] and ok["Moderates"] else "NOT BETTER"
    out += [f"{name} ({n} maps): {v}  { {k: bool(b) for k, b in ok.items()} }",
            f"   UFVS+reports Brier change {(e[1] / e[0] - 1):+.2%} (P(worse) {bw:.0%}); added Slight cells {x[0]:.0f}, flood {x[1] / max(x[0], 1):.0%}",
            f"   PP SLGT+ {t[0, 1]:.3f} -> {t[1, 1]:.3f} (P {pb:.0%}), MRGL+ {t[0, 0]:.3f} -> {t[1, 0]:.3f} | warnings SLGT+ {t[0, 3]:.3f} -> {t[1, 3]:.3f} (P(worse) {pw:.0%})",
            f"   MDT+ {t[0, 2]:.3f} -> {t[1, 2]:.3f}, false {x[2]:.0f} -> {x[3]:.0f}, warned cells inside {x[4]:.0f} -> {x[5]:.0f} | storms better/worse: PP {ev[0][0]}/{ev[0][1]}, UFVS+reports {ev[1][0]}/{ev[1][1]}"]
    return v


def main():
    from scripts import s224_midday_last as M
    from scripts import s212_seats as S
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import REP, truth
    from scripts.s201_score import day
    from scripts.s206_unseen_fall import F, pps
    from scripts.s215_prob import adjust
    from scripts.s222_last import IX, IY, full, remap
    from scripts.s223_small_slights import K, last_season, wide
    _, UR, W = truth()
    last, y, fa, out = {k: x[0] for k, x in last_season().items()}, np.load(F), {}, []
    for q in sorted(REP.iterdir()):
        for d in K:
            f = q / f"day{d}_impactov.npz"
            if f.exists() and q.name >= "20261014":
                fa[day(q.name, d - 1), d] = np.nan_to_num(np.load(f)["prob"])
    for m in y.files:
        if m.startswith("LIVE_impactov_") and m[-1] in "123":
            i, d = m.split("_")[2:]
            fa[day(i, int(d) - 1), int(d)] = np.nan_to_num(y[m])
    fa = {k: g for k, g in fa.items() if k[0] <= 20261219}
    PB = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest(sorted({k[0] for k in last})).items()}
    for nm, G, P in (("223 W, last season", last, PB), ("223 W, this fall", fa, pps())):
        card(nm, G, {k: wide(g, k[1]) for k, g in G.items()}, P, UR, W, out)
    for d, G in M.GS.items():
        V = sorted(G)
        p, Fq = np.stack([G[v][IY, IX] for v in V]).astype(float), np.stack([M.R[f"F{d}_{v}"] for v in V]).astype(float)
        e = np.where(p < .40, adjust(S.lgt(np.maximum(p, .002)), Fq[..., None], np.zeros_like(p), V, False, [2.3])[0] + 1e-6 * p, 50 + p)
        z = np.where(p < .40, np.minimum(remap(e, p, np.array(V)), .399), p)
        a, b = dict(zip(V, full(p))), dict(zip(V, full(z)))
        for nm, f in (("all", lambda v: True), ("warm", lambda v: v < 20261001), ("cool", lambda v: v > 20261001)):
            card(f"224 REFS midday Day {d}, {nm}", {v: g for v, g in a.items() if f(v)}, b, M.P, UR, W, out)
    print("\n".join(out))
    (C.OUTPUT / "s225.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
