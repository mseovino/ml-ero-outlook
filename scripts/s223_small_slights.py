"""Section 223: the Slight small-area minimum in the East, October-May, Days 1-3 (VALIDATION.md 223, pre-registered).
    V2A_TAG=2run python -m scripts.s223_small_slights choose | fall"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C, grid
from scripts import impact_overlay as IO, s114_scorecard as G7

L = grid.land_mask()
EAST, SE = L & (grid.LON2D > -104), L & (G7.regions().astype(str) == "SE")
K, NS, D = {1: 1.25, 2: 1.25, 3: 1.5}, (15, 10, 8, 5, 0), C.PROCESSED / "s223"
D.mkdir(exist_ok=True)
cool = lambda v: v // 100 % 100 >= 10 or v // 100 % 100 <= 5


def restore(fin, pre, n, buf=60.0):
    """The finished map with the East Slight minimum n in place of 15: cells the 15 rule capped and n would not get their calibrated value back (below .40)."""
    p = np.nan_to_num(pre)
    if n == 15:
        return fin
    a, b = IO._small(p, .15, .40, .149, 15, buf), IO._small(p, .15, .40, .149, n, buf)
    back = EAST & (a < .15) & (b >= .15)
    return np.where(back, np.maximum(fin, np.minimum(p, .399)), fin)


wide = lambda f, d: np.where(SE & (f >= .05) & (f < .40), np.clip(f * K[d], .05, .39), f)


def last_season():
    """{(valid, day): (finished, calibrated)} for Oct 2025-May 2026, leave-one-month-out calibration, as s198b maps()."""
    f = D / "last.npz"
    if f.exists():
        z = np.load(f)
        return {(int(k.split("_")[1]), int(k[-1])): (z[k], z["p" + k[1:]]) for k in z.files if k[0] == "f"}
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    from scripts.s198b_score import ml_grids
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    ML = {k: g for k, g in ml_grids(0).items() if k[1] <= 3 and 20251001 <= k[0] <= 20260531}
    AI, SV, ref, o, bad = aifs_grids(sorted(ML)), sev_grids(), np.load(C.PROCESSED / "s198" / "maps.npz"), {}, 0
    for d in (1, 2, 3):
        z = np.load(C.PROCESSED / "s198" / f"cal{d}_a0_old.npz")
        r, M = {c: z[c] for c in ("v", "d", "cell")}, {k: g for k, g in ML.items() if k[1] == d}
        c0, c1 = (to_grids(r, z[c], M) for c in ("C0", "C1"))
        t0 = IO.day_rules(model, d)[0]
        for k, raw in M.items():
            if k not in c0:
                continue
            h = np.where(np.isfinite(c0[k]) & (c0[k] >= t0), c0[k], np.minimum(c1[k], t0 - 1e-6)) if d in model["rules"].get("H1_days", []) else c0[k]
            fin = np.nan_to_num(chain(h, raw, AI.get(k), SV.get(k), d, model, regime(init_of(*k), d, L))).astype(np.float32)
            n = f"LIVE_{k[0]}_{d}"
            bad += n in ref.files and not np.allclose(ref[n], fin, atol=1e-6)
            o[k] = fin, np.nan_to_num(IO.mdt_remap(h, t0)).astype(np.float32)
    print(len(o), "maps; differ from the stored live chain:", bad)
    np.savez_compressed(f, **{f"{a}_{v}_{d}": x[i] for (v, d), x in o.items() for i, a in enumerate("fp")})
    return o


csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
tri = lambda a, b: ((a & b).sum(), a.sum(), b.sum())


def choose():
    from scripts.s124_pp import pp_backtest
    G = last_season()
    P = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest(sorted({k[0] for k in G})).items()}
    ks, out, T = sorted(k for k in G if k[0] in P), [], {}
    for n in NS:
        q = np.array([[tri((x >= .15) & EAST, (P[k[0]] >= 2) & EAST) for x in (lambda y: (y, wide(y, k[1])))(restore(*G[k], n))] for k in ks], float)
        T[n] = csi(q.sum(0))[0]
        dd = np.array([k[1] for k in ks])
        t = q.sum(0)
        out.append(f"S_n {n:2d}: East SLGT+ CSI {T[n]:.4f} (days 1/2/3 " + " / ".join(f"{csi(q[dd == d].sum(0))[0]:.3f}" for d in (1, 2, 3)) + f"), right/drawn {t[0, 0]:.0f}/{t[0, 1]:.0f}, observed {t[0, 2]:.0f} | with the Southeast factors {csi(t)[1]:.4f}, {t[1, 0]:.0f}/{t[1, 1]:.0f}")
    pick = max(n for n in NS if T[n] >= max(T.values()) - .002)
    out.append(f"chosen S_n {pick} on {len(ks)} maps, last season only")
    print("\n".join(out))
    (C.OUTPUT / "s223_choose.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (D / "pick.json").write_text(json.dumps({"S_n": pick}))


def rebuilt(fin, n, buf=60.0):
    """As restore() from the finished map alone: the 15 rule leaves its cells at exactly .149; groups of n or more go back to Slight (.15; the value is not stored)."""
    if n == 15:
        return fin
    q = np.where(np.isclose(fin, .149, atol=2e-6), .2, 0.)
    return np.where(EAST & (IO._small(q, .15, .40, .149, n, buf) >= .15), .15, fin)


def fall():
    from scripts.s200_score import REP, truth
    from scripts.s201_score import day
    from scripts.s206_unseen_fall import F, pps
    from scripts.s124_pp import pp_backtest
    n, out = json.loads((D / "pick.json").read_text())["S_n"], []
    a, b, c = 0, 0, 0
    last = last_season()
    for k, (f, p) in last.items():
        x, y = restore(f, p, n) >= .15, rebuilt(f, n) >= .15
        a, b, c = a + (x != y).sum(), b + (x & (f < .15)).sum(), c + (x & y & (f < .15)).sum()
    out.append(f"check of the shortcut on last season: {b} restored cells, {c} found by the shortcut, {a} cells differ")
    _, UR, W = truth()
    y, G = np.load(F), {}
    for q in sorted(REP.iterdir()):
        for d in K:
            f = q / f"day{d}_impactov.npz"
            if f.exists() and q.name >= "20261014":
                G[day(q.name, d - 1), d] = np.nan_to_num(np.load(f)["prob"])
    for m in y.files:
        if m.startswith("LIVE_impactov_") and m[-1] in "123":
            i, d = m.split("_")[2:]
            G[day(i, int(d) - 1), int(d)] = np.nan_to_num(y[m])
    P = pps()
    PB = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest(sorted({k[0] for k in last})).items()}
    AR = {"live": lambda f, d: f, "S": lambda f, d: rebuilt(f, n), "SW": lambda f, d: wide(rebuilt(f, n), d), "W": wide}

    def score(G, P, hi=20261219):
        ks = sorted(k for k in G if k[0] in P and k[0] in UR and k[0] in W and k[0] <= hi)
        A, E = np.zeros((len(ks), 4, 5, 3)), np.zeros((len(ks), 4, 4))
        for i, (v, d) in enumerate(ks):
            u, w, f0 = UR[v].astype(bool) & L, W[v].astype(bool) & L, G[v, d]
            for j, fn in enumerate(AR.values()):
                f = fn(f0, d)
                s = (f >= .15) & L
                A[i, j] = [tri((f >= t) & L, (P[v] >= g) & L) for t, g in ((.05, 1), (.15, 2), (.40, 3))] + [tri(s, u), tri(s, w)]
                x, s0 = s & (f0 < .15), (f0 >= .15) & L
                E[i, j] = x.sum(), (x & u).sum(), (x & (P[v] >= 2)).sum(), (x & w).sum()
        return ks, A, E
    kl, Al, El = score({k: x[0] for k, x in last.items()}, PB, 20260531)
    ks, A, E = score(G, P)
    o = np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v, _ in ks])
    g = np.unique(o, return_inverse=True)[1]
    Y = csi(np.stack([A[g == j].sum(0) for j in range(g.max() + 1)])[np.random.default_rng(0).integers(0, g.max() + 1, (4000, g.max() + 1))].sum(1))
    dd, N = np.array([k[1] for k in ks]), ("MRGL+ PP", "SLGT+ PP", "MDT+ PP", "SLGT+ UFVS+reports", "SLGT+ warnings")
    for nm, kk, X, Z in (("last season (chosen on it)", kl, Al, El), ("this fall", ks, A, E)):
        t, e = X.sum(0), Z.sum(0)
        out.append(f"{nm}: {len(kk)} maps, {kk[0][0]}..{kk[-1][0]}")
        for j, m in enumerate(AR):
            out.append(f"  {m:4s} " + ", ".join(f"{q} {csi(t)[j, i]:.4f}" for i, q in enumerate(N)) + f"; Slights {t[j, 1, 0]:.0f}/{t[j, 1, 1]:.0f} of {t[j, 1, 2]:.0f}" +
                       (f"; added {e[j, 0]:.0f}: flood {e[j, 1] / max(e[j, 0], 1):.0%}, PP Slight {e[j, 2] / max(e[j, 0], 1):.0%}, warned {e[j, 3] / max(e[j, 0], 1):.0%}" if j else f"; drawn cells flood {t[0, 3, 0] / t[0, 3, 1]:.0%}"))
    t = csi(A.sum(0))
    for j, m in ((1, "S"), (2, "SW")):
        better, worse = (Y[:, j] > Y[:, 0]).mean(0), (Y[:, j] < Y[:, 0]).mean(0)
        ld = [csi(A[dd == d].sum(0))[[0, j], 1] for d in (1, 2, 3)]
        fl = [Z.sum(0)[j, 1] / max(Z.sum(0)[j, 0], 1) for Z in (El, E)]
        R = {"a": t[j, 1] > t[0, 1] and better[1] >= .9, "b": t[j, 0] >= t[0, 0] - .002 and t[j, 2] >= t[0, 2] - .010, "c": worse[3] < .5 and worse[4] < .5, "d": min(fl) >= .15, "e": all(q[1] >= q[0] - .003 for q in ld)}
        out.append(f"{m} vs live, this fall: P(better) SLGT+ PP {better[1]:.0%}; P(worse) UFVS+reports {worse[3]:.0%}, warnings {worse[4]:.0%}; by lead " + ", ".join(f"Day {d} {q[0]:.3f} -> {q[1]:.3f}" for d, q in enumerate(ld, 1)) + f"; { {k: bool(x) for k, x in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
    print("\n".join(out))
    (C.OUTPUT / "s223_fall.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
