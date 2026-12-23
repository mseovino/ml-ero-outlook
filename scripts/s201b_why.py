"""Section 201b (exploratory): is the 201 gain the NBM or just location / month? One fit on the fit days, scored on the test days.
    V2A_TAG=2run python -m scripts.s201b_why LEAD"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import lightgbm as lgb
import numpy as np

from ero import grid
from scripts.s200_score import IX, IY, cloud, lg, truth
from scripts.s201_score import FIT, TEST, base, equal_area, nbm, sk

d = int(sys.argv[1])
U, UR, W = truth()
B, c = base(d), cloud()
PP = {int(k[3:]): np.where(c[k] > 4, 0, c[k])[IY, IX] for k in c.files if k.startswith("PP_")}
N = {v: nbm(v, d) for v in sorted(B) if v in U}
vs = np.array([v for v in N if N[v] is not None and (FIT[0] <= v <= FIT[1] or (TEST[0] <= v <= TEST[1] and v in PP))])
n, f = len(IY), vs <= FIT[1]
X = np.stack([np.column_stack([lg(B[v]), N[v]]) for v in vs]).astype(np.float32)
mo = (vs // 100 % 100)[:, None] * np.ones((1, n))
loc = np.stack([np.tile(grid.LAT2D[IY, IX], (len(vs), 1)), np.tile(grid.LON2D[IY, IX], (len(vs), 1)), np.sin(mo * np.pi / 6), np.cos(mo * np.pi / 6)], -1).astype(np.float32)
y = np.stack([U[v][IY, IX] for v in vs]).astype(np.int8)
t, w, cat = np.stack([UR[v][IY, IX] for v in vs[~f]]).astype(float), np.stack([W[v][IY, IX] for v in vs[~f]]).astype(float), np.stack([PP[v] for v in vs[~f]])
live = np.stack([B[v] for v in vs[~f]])
west = grid.LON2D[IY, IX] <= -104
print(f"Day {d}, {(~f).sum()} test days | live: flood skill {sk(live, t):.4f}, warnings {sk(live, w):.4f}")
for nm, F in (("location + month only", np.concatenate([X[..., :1], loc], -1)), ("NBM only", X), ("both (201 B)", np.concatenate([X, loc], -1))):
    k = F.shape[-1]
    g = lgb.train(dict(objective="binary", num_leaves=15, learning_rate=.03, min_data_in_leaf=2000, num_threads=1, verbose=-1, seed=0), lgb.Dataset(F[f].reshape(-1, k), y[f].ravel(), init_score=X[f][..., 0].ravel().astype(float)), 200)
    q = (1 / (1 + np.exp(-(g.predict(F[~f].reshape(-1, k), raw_score=True, num_threads=1) + X[~f][..., 0].ravel())))).reshape(live.shape)
    s, pb = equal_area(live, q, cat, vs[~f], 3)
    print(f"  {nm:22s} flood {sk(q, t):.4f} (East {sk(q[:, ~west], t[:, ~west]):.4f}, West {sk(q[:, west], t[:, west]):.4f}), warnings {sk(q, w):.4f} | PP equal area MRGL+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, SLGT+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, "
          f"MDT-level {s[0, 2]:.3f} -> {s[1, 2]:.3f} | mean prob {live.mean():.4f} -> {q.mean():.4f}", flush=True)
