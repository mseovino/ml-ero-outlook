"""Sections 235 / 236 scores (VALIDATION.md, pre-registered).
    V2A_TAG=2run python -m scripts.s235_score fix      -> output/s235.txt
    V2A_TAG=2run python -m scripts.s235_score rare     -> output/s236.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C
from scripts import refs_last as Q
from scripts.s200_score import truth
from scripts.s212_seats import pp
from scripts.s225_scorecard import card, csi, tri
from scripts.s226_hrrr_last import IX, IY, sea, step
from scripts.s227_smooth import B23, smooth, step_all
from scripts.s228_rest import grid_, onto, rrfs

L, PR = Q.L, C.PROCESSED
back = np.argsort(np.argsort(np.ravel_multi_index((IY, IX), L.shape)))
Z = np.load(PR / "s235" / "fields.npz")
(_, UR, W), PP_ = truth(), {}


def base(run):
    z = np.load(Q.PART / f"part_{run}.npz")
    V = [int(v) for v in z["V"]]
    k = np.array([f"F_{run}_{v}" in Z.files and f"R_{run}_{v}" in Z.files for v in V])
    V, p = [v for v, t in zip(V, k) if t], z["P"][k][:, back].astype(float)
    return V, p, np.stack([Z[f"F_{run}_{v}"] for v in V]).astype(float), np.stack([Z[f"R_{run}_{v}"] for v in V]).astype(float)


def filled(run, V, F):
    """Missing cells from the RRFS signal, mapped onto the REFS odds of the season."""
    m = np.isnan(F)
    if not m.any():
        return F
    X = rrfs(int(run[1]), run[0] == "m")
    ok = [i for i, v in enumerate(V) if v in X]
    full = [i for i in ok if m[i].mean() <= .02]
    o = np.nan_to_num(F)
    Y = onto(np.stack([X[V[i]] for i in ok]).astype(float), [V[i] for i in ok], np.nan_to_num(F[full]), [V[i] for i in full])
    for i, y in zip(ok, Y):
        o[i] = np.where(m[i], y, o[i])
    return o


def neutral(V, p, F):
    """Missing cells get the mean smoothed signal of their outlook level and season (no push either way)."""
    m, z0 = np.isnan(F), np.log(np.clip(p, .002, .995) / (1 - np.clip(p, .002, .995)))
    s, se = smooth(np.nan_to_num(F), V, 2), np.array([sea(v) for v in V])
    lev = np.searchsorted(Q.EDGE, z0)
    for h in "wc":
        for l in range(9):
            q = (lev == l) & (se == h)[:, None]
            if (q & ~m).any():
                s[q & m] = s[q & ~m].mean()
    return s


def fix():
    out, T = [], {}
    for run in ("d1", "o2"):
        V, p, F, _ = base(run)
        P = pp(V)
        bad = np.isnan(F).mean(1) > .02
        a = {v: grid_(x) for v, x in zip(V, p)}
        for nm, G in (("zero (as tested)", smooth(np.nan_to_num(F), V, 2)), ("R RRFS fill", smooth(filled(run, V, F), V, 2)), ("N neutral", neutral(V, p, F))):
            q = step(p, G, V, B23)[0]
            for h, s in (("all", "wc"), ("warm", "w"), ("cool", "c")):
                card(f"{run} {nm}, {h}", {v: a[v] for v in V if sea(v) in s}, {v: grid_(x) for v, x in zip(V, q)}, P, UR, W, out)
            for b, x in ((nm, q), ("live", p)):
                T.setdefault(b, {})[run] = sum(np.array([tri((x[i] >= .15), t) for t in (P[V[i]][IY, IX] >= 2, W[V[i]][IY, IX].astype(bool), UR[V[i]][IY, IX].astype(bool))]) for i in np.flatnonzero(bad))
        out.append(f"{run}: affected days {[V[i] for i in np.flatnonzero(bad)]}")
    for nm, t in T.items():
        c = csi(sum(t.values()).astype(float))
        out.append(f"AFFECTED DAYS POOLED, {nm}: SLGT+ CSI vs PP {c[0]:.4f}, warnings {c[1]:.4f}, UFVS+reports {c[2]:.4f}")
    (C.OUTPUT / "s235.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def rare():
    out, M = [], {}
    for run in ("d1", "o2", "u1", "m2"):
        V, p, F, R = base(run)
        P, F = pp(V), filled(run, V, F)
        X, se = onto(R, V, F, V), np.array([sea(v) for v in V])
        S = {"odds": smooth(F, V, 2), "rarity": smooth(X, V, 2), "mean": smooth((F + X) / 2, V, 2)}
        t = np.stack([P[v][IY, IX] for v in V])
        a = {v: grid_(x) for v, x in zip(V, p)}
        for nm, q in (("live", p), *((n, step_all(p, s, V)) for n, s in S.items())):
            for h in "wc":
                m = q[se == h] >= .4
                w = np.stack([W[v][IY, IX] for v in V])[se == h].astype(bool)
                M.setdefault(nm, {})[run, h] = np.array([*tri(m, t[se == h] >= 3), (m & (t[se == h] < 2)).sum(), (m & w).sum()], float)
            if nm != "live":
                card(f"{run} Z1 {nm}, all", a, {v: grid_(x) for v, x in zip(V, q)}, P, UR, W, out)
        for nm in ("odds", "mean"):
            card(f"{run} Z2 {nm}, all", a, {v: grid_(x) for v, x in zip(V, step(p, S[nm], V, B23)[0])}, P, UR, W, out)
    for nm, x in M.items():
        for h, ks in (("all", "wc"), ("warm", "w"), ("cool", "c")):
            s = sum(v for k, v in x.items() if k[1] in ks)
            out.append(f"FOUR RUNS POOLED {nm:7s} {h:4s}: MDT+ CSI {csi(s[:3]):.3f}, drawn {s[1]:.0f}, false {s[3]:.0f}, warned inside {s[4]:.0f}" + ("" if h != "all" else " | per run " + " ".join(f"{r} {csi(sum(v[:3] for k, v in x.items() if k[0] == r)):.3f}" for r in ("d1", "o2", "u1", "m2"))))
    (C.OUTPUT / "s236.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"fix": fix, "rare": rare}[sys.argv[1]]()
