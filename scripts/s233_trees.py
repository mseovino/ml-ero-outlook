"""Section 233: the trees' REFS part added last (VALIDATION.md 233, pre-registered).
    V2A_TAG=2run python -m scripts.s233_trees d1 | o2 | m2"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

from ero import config as C, grid
from scripts.s225_scorecard import card
from scripts.s226_hrrr_last import IX, IY, PR, sea, step
from scripts.s227_smooth import B23, days, smooth
from scripts.s228_rest import grid_, onto, rrfs

case, out = sys.argv[1], []
p, F, V, P, UR, W = days(case)
R, z = rrfs(int(case[1]), case[0] == "m"), np.load(PR / "s215" / "refs.npz")
a = {"d1": "R1", "o2": "R2"}.get(case)
k = np.array([v in R and v in UR and v in P and (a is None or f"{a}_{v}" in z.files) for v in V])
V, p, F = [v for v, t in zip(V, k) if t], p[k], F[k]
S = [smooth(F, V, 2), smooth(onto(np.stack([R[v] for v in V]).astype(float), V, F, V), V, 2), F]
if a:
    S.append(smooth(onto(np.stack([z[f"{a}_{v}"] for v in V]).astype(float), V, F, V), V, 2))
Y = np.stack([np.asarray(UR[v])[IY, IX] for v in V]).astype(float)
lgt = lambda x: np.log(x / (1 - x))
z0, mo, se = lgt(np.clip(p, .002, .995)), np.array([v // 100 for v in V]), np.array([sea(v) for v in V])
cool, west = se == "c", grid.LON2D[IY, IX] < -104
lev, use = np.searchsorted(lgt(np.array([.005, .01, .02, .05, .10, .15, .25, .40])), z0), (z0 > -5.5) | (S[0] > .05)
b = lambda i, x: np.broadcast_to(x, z0[i].shape)
sg = lambda x: 1 / (1 + np.exp(-x))


def trees(tr, te, sig):
    T = lambda i: np.stack([z0[i][use[i]], b(i, cool[i][:, None])[use[i]], b(i, west)[use[i]], *([s[i][use[i]] for s in S] if sig else [])], 1).astype(np.float32)
    g = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=12, min_data_in_leaf=300, lambda_l2=20, num_threads=3, verbose=-1, seed=0), lgb.Dataset(T(tr), Y[tr][use[tr]], init_score=z0[tr][use[tr]]), 60)
    q = np.zeros_like(z0[te])
    q[use[te]] = g.predict(T(te), raw_score=True)
    return q


def ridge(tr, te):
    c = []
    for s in S[:2]:                                                      # REFS odds, RRFS ratio, centred per level and season on the training days
        x = np.zeros_like(s)
        for h in "wc":
            for l in range(9):
                m = lev[tr][se[tr] == h] == l
                x[(lev == l) & (se == h)[:, None]] = s[(lev == l) & (se == h)[:, None]] - (s[tr][se[tr] == h][m].mean() if m.sum() > 30 else 0)
        c.append(x)
    X = lambda i: np.stack([x[i][use[i]] * g for x in c for g in (1, b(i, cool[i][:, None])[use[i]], b(i, west)[use[i]])], 1)
    A, o, y = X(tr), z0[tr][use[tr]], Y[tr][use[tr]]
    f = lambda w: (np.logaddexp(0, e := o + A @ w).sum() - (y * e).sum() + .5 * w @ w, A.T @ (sg(e) - y) + w)
    q = np.zeros_like(z0[te])
    q[use[te]] = X(te) @ minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x
    return q


def put(e):
    """Scores onto the live distribution of the season's other months, below MDT, as step()."""
    e, q = np.where(p < .40, e + 1e-6 * p, 50 + p), np.zeros_like(p)
    for m in np.unique(mo):
        for h in "wc":
            own, tr = (mo == m) & (se == h), (mo != m) & (se == h)
            if own.any():
                r, g = np.sort(e[tr].ravel()), np.sort(p[tr].ravel())
                q[own] = np.interp(np.searchsorted(r, e[own]) / len(r), np.linspace(0, 1, len(g)), g)
    return np.where(p < .40, np.minimum(q, .399), p)


T, K = np.zeros_like(z0), np.zeros_like(z0)
for m in np.unique(mo):
    te, tr = np.flatnonzero(mo == m), np.flatnonzero(mo != m)
    T[te] = trees(tr, te, True) - trees(tr, te, False)
    if case == "m2":
        K[te] = ridge(tr, te)
A = {v: grid_(x) for v, x in zip(V, p)}
for nm, q in (("fixed step", step(p, S[0], V, B23)[0]), ("T trees part", put(z0 + T)), *((("C ridge", put(z0 + K)),) if case == "m2" else ())):
    B = {v: grid_(x) for v, x in zip(V, q)}
    for h, s in (("all", "wc"), ("warm", "w"), ("cool", "c")):
        card(f"{case} {nm}, {h}", {v: A[v] for v in V if sea(v) in s}, B, P, UR, W, out)
(C.OUTPUT / f"s233_{case}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
