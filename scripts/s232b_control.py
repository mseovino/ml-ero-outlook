"""Section 232b: is the trees' gain REFS or only a rescaled live map? The same trees without any REFS / HRRR signal (post-hoc control), and the curve on a year of HRRR days.
    V2A_TAG=2run python -m scripts.s232b_control refs d1|o2|m2   |   hrrr 1|2"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import lightgbm as lgb
import numpy as np

from ero import config as C, grid
from scripts.s226_hrrr_last import IX, IY, PR, load, sea
from scripts.s227_smooth import days, smooth
from scripts.s228_rest import onto, rrfs

kind, case = sys.argv[1:3]
rng, sg = np.random.default_rng(0), lambda x: 1 / (1 + np.exp(-x))
if kind == "refs":
    p, F, V, P, UR, W = days(case)
    R, z = rrfs(int(case[1]), case[0] == "m"), np.load(PR / "s215" / "refs.npz")
    a = {"d1": "R1", "o2": "R2"}.get(case)
    k = np.array([v in R and v in UR and v in P and (a is None or f"{a}_{v}" in z.files) for v in V])
    V, p, F = [v for v, t in zip(V, k) if t], p[k], F[k]
    S = [smooth(F, V, 2), smooth(onto(np.stack([R[v] for v in V]).astype(float), V, F, V), V, 2), F]
    if a:
        S.append(smooth(onto(np.stack([z[f"{a}_{v}"] for v in V]).astype(float), V, F, V), V, 2))
    N, reps = (20, 40, 60, 999), 3
else:
    B, P, UR, W, RF, signal = load(int(case))
    H = signal("H1" if case == "1" else "H2")
    V = sorted(v for v in B if v in H and v in P and v in UR)
    p, F = np.stack([B[v] for v in V]), np.stack([H[v] for v in V]).astype(float)
    S, N, reps = [smooth(F, V, 2), F], (40, 100, 200, 999), 1
Y, Q = np.stack([np.asarray(UR[v])[IY, IX] for v in V]).astype(float), np.stack([np.asarray(P[v])[IY, IX] for v in V]) >= 2
z0, mo = np.log(np.clip(p, .002, .995) / (1 - np.clip(p, .002, .995))), np.array([v // 100 for v in V])
cool, west = np.array([sea(v) == "c" for v in V]), grid.LON2D[IY, IX] < -104
use = (z0 > -5.5) | (S[0] > .05)
b = lambda i, x: np.broadcast_to(x, z0[i].shape)
FE = {"no signal": lambda i, m: [], "signal": lambda i, m: [s[i][m] for s in S]}


def fit(tr, te, nm):
    T = lambda i: np.stack([z0[i][use[i]], b(i, cool[i][:, None])[use[i]], b(i, west)[use[i]], *FE[nm](i, use[i])], 1).astype(np.float32)
    g = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=12, min_data_in_leaf=300, lambda_l2=20, num_threads=3, verbose=-1, seed=0), lgb.Dataset(T(tr), Y[tr][use[tr]], init_score=z0[tr][use[tr]]), 60)
    q = z0[te].copy()
    q[use[te]] += g.predict(T(te), raw_score=True)
    return q


def score(e):
    h = 0
    for s in (False, True):
        n = int((p[cool == s] >= .15).sum())
        t = np.partition(e[cool == s].ravel(), -n)[-n] if n else np.inf
        h += np.array([((e[cool == s] >= t) & Q[cool == s]).sum(), (e[cool == s] >= t).sum(), Q[cool == s].sum()])
    return 100 * (((sg(e) - Y) ** 2).sum() / ((sg(z0) - Y) ** 2).sum() - 1), h[0] / (h[1] + h[2] - h[0])


out = [f"{kind} {case}: {len(V)} days ({cool.sum()} cool), live CSI {score(z0)[1]:.3f}"]
fold = np.unique(mo) if kind == "refs" else np.arange(6)                  # a year of months: six groups of months
grp = mo if kind == "refs" else np.searchsorted(np.unique(mo), mo) % 6
for n in N:
    r = {k: [] for k in FE}
    for _ in range(reps if n < 999 else 1):
        E = {k: np.zeros_like(z0) for k in FE}
        for m in fold:
            te, tr = np.flatnonzero(grp == m), np.flatnonzero(grp != m)
            tr = np.sort(rng.choice(tr, n, replace=False)) if n < len(tr) else tr
            for k in FE:
                E[k][te] = fit(tr, te, k)
        for k in FE:
            r[k].append(score(E[k]))
    a, c = (np.mean(r[k], 0) for k in FE)
    out.append(f"  {n if n < 999 else 'all'} days: trees without signal {a[0]:+.2f}% ({a[1]:.3f}), with {c[0]:+.2f}% ({c[1]:.3f}) -> from the signal {c[0] - a[0]:+.2f} points, CSI {c[1] - a[1]:+.3f}")
print("\n".join(out))
(C.OUTPUT / f"s232b_{kind}_{case}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
