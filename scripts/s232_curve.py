"""Section 232: learning curve of the REFS step (VALIDATION.md 232, pre-registered).
    V2A_TAG=2run python -m scripts.s232_curve d1 | o2 | m2"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

from ero import config as C, grid
from scripts.s226_hrrr_last import IX, IY, PR, sea
from scripts.s227_smooth import days, smooth
from scripts.s228_rest import onto, rrfs

case, rng, out = sys.argv[1], np.random.default_rng(0), []
p, F, V, P, UR, W = days(case)
R, sig = rrfs(int(case[1]), case[0] == "m"), {}
z = np.load(PR / "s215" / "refs.npz")
ari = {"d1": "R1", "o2": "R2"}.get(case)
k = np.array([v in R and v in UR and v in P and (ari is None or f"{ari}_{v}" in z.files) for v in V])
V, p, F = [v for v, t in zip(V, k) if t], p[k], F[k]
S = [smooth(F, V, 2), smooth(onto(np.stack([R[v] for v in V]).astype(float), V, F, V), V, 2)]
if ari:
    S.append(smooth(onto(np.stack([z[f"{ari}_{v}"] for v in V]).astype(float), V, F, V), V, 2))
Y, Q = (np.stack([np.asarray(x[v])[IY, IX] for v in V]) for x in (UR, P))
Y, Q = Y.astype(float), Q >= 2
z0, mo, cool = np.log(np.clip(p, .002, .995) / (1 - np.clip(p, .002, .995))), np.array([v // 100 for v in V]), np.array([sea(v) == "c" for v in V])
west = grid.LON2D[IY, IX] < -104
lev = np.searchsorted(np.log(np.array([.005, .01, .02, .05, .10, .15, .25, .40]) / (1 - np.array([.005, .01, .02, .05, .10, .15, .25, .40]))), z0)
sg = lambda x: 1 / (1 + np.exp(-x))


def feats(tr):
    """Signals centred on their mean at the same outlook level and season over the training days."""
    o = []
    for s in S:
        c = np.zeros_like(s)
        for h in (False, True):
            t = tr[cool[tr] == h]
            for l in range(9):
                q = (lev == l) & (cool == h)[:, None]
                m = lev[t] == l
                c[q] = s[q] - (s[t][m].mean() if m.sum() > 30 else 0)
        o.append(c)
    return o


def ridge(X, o, y):
    f = lambda b: (np.logaddexp(0, e := o + X @ b).sum() - (y * e).sum() + .5 * b @ b, X.T @ (sg(e) - y) + b)
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def run(tr, te):
    c = feats(tr)
    e = {"A fixed": z0[te] + 2.3 * c[0][te]}
    use = lambda i: (z0[i] > -5.5) | (c[0][i] > .02)                     # rows that can matter; the rest keep the live value
    a, b = use(tr), use(te)
    o, y = z0[tr][a], Y[tr][a]
    e["B strength"] = z0[te] + ridge(c[0][tr][a][:, None], o, y)[0] * c[0][te]
    X = lambda i, m: np.stack([x[i][m] * g for x in c for g in (1, np.broadcast_to(cool[i][:, None], x[i].shape)[m], np.broadcast_to(west, x[i].shape)[m])], 1)
    q = z0[te].copy()
    q[b] += X(te, b) @ ridge(X(tr, a), o, y)
    e["C ridge"] = q
    T = lambda i, m: np.stack([z0[i][m], *(x[i][m] for x in c), F[i][m], np.broadcast_to(cool[i][:, None], z0[i].shape)[m], np.broadcast_to(west, z0[i].shape)[m]], 1).astype(np.float32)
    g = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=12, min_data_in_leaf=300, lambda_l2=20, num_threads=3, verbose=-1, seed=0), lgb.Dataset(T(tr, a), y, init_score=o), 60)
    q = z0[te].copy()
    q[b] += g.predict(T(te, b), raw_score=True)
    e["D trees"] = q
    return e


def score(e):
    """Brier change from live in %, and Slight CSI vs PP at the live cell count per season."""
    h = 0
    for s in (False, True):
        n = int((p[cool == s] >= .15).sum())
        t = np.partition(e[cool == s].ravel(), -n)[-n] if n else np.inf
        h += np.array([((e[cool == s] >= t) & Q[cool == s]).sum(), (e[cool == s] >= t).sum(), Q[cool == s].sum()])
    return 100 * (((sg(e) - Y) ** 2).sum() / ((sg(z0) - Y) ** 2).sum() - 1), h[0] / (h[1] + h[2] - h[0])


out.append(f"{case}: {len(V)} days ({cool.sum()} cool), live CSI {score(z0)[1]:.3f}; Brier change vs live (CSI vs PP)")
for n in (20, 40, 60, 999):
    res = {}
    for r in range(4 if n < 999 else 1):
        E = {}
        for m in np.unique(mo):
            te, tr = np.flatnonzero(mo == m), np.flatnonzero(mo != m)
            tr = np.sort(rng.choice(tr, n, replace=False)) if n < len(tr) else tr
            for nm, x in run(tr, te).items():
                E.setdefault(nm, np.zeros_like(z0))[te] = x
        for nm, x in E.items():
            res.setdefault(nm, []).append(score(x))
    out.append(f"  train {n if n < 999 else 'all'} days: " + " | ".join(f"{nm} {np.mean([x[0] for x in r]):+.2f}% ({np.mean([x[1] for x in r]):.3f})" for nm, r in res.items()))
    print(out[-1], flush=True)
(C.OUTPUT / f"s232_{case}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
