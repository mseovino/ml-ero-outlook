"""Section 199c (exploratory): B3 only in the interior West on the unseen fall days of 198h.
    V2A_TAG=2run python -m scripts.s199c_west_fall"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from ero.categories import cat_of
from scripts import s114_scorecard as S
from scripts.s200_score import L, truth
from scripts.s201_score import day
from scripts.s206_unseen_fall import F, SPAN, pps

z, P, (_, UR, W), out = np.load(F), pps(), truth(), []
M = L & (S.regions().astype(str) == "WEST other")
T = {"SLGT+ vs PP": (2, lambda v: P[v] >= 2), "MRGL+ vs PP": (1, lambda v: P[v] >= 1), "MDT+ vs PP": (3, lambda v: P[v] >= 3),
     "SLGT+ vs UFVS with reports": (2, lambda v: UR[v].astype(bool)), "SLGT+ vs warnings": (2, lambda v: W[v].astype(bool))}
G = []
for k in sorted(k for k in z.files if k.startswith("LIVE_impactov_")):
    s, d = k.split("_")[2:]
    v = day(s, int(d) - 1)
    if SPAN[0] <= v <= SPAN[1] and v in P and v in UR and v in W:
        G.append((v, [np.where(L, cat_of(z[n]), 0) for n in (k, "B3" + k[4:])]))
V = np.array([np.datetime64(f"{v // 10000}-{v // 100 % 100:02d}-{v % 100:02d}").astype(int) for v, _ in G])
b = np.unique(V // 3, return_inverse=True)[1]
r = np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))
csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
for nm, (c, t) in T.items():
    A = np.array([[[((x >= c) & t(v) & M).sum(), ((x >= c) & M).sum(), (t(v) & M).sum()] for x in K] for v, K in G], float)
    y = csi(np.stack([A[b == j].sum(0) for j in range(b.max() + 1)])[r].sum(1))
    q, u = A.sum(0), [j for j in range(b.max() + 1) if A[b == j].sum()]
    d3 = min(float(np.diff(csi(A[(V < k) | (V > k + 2)].sum(0)))[0]) for k in range(V.min(), V.max() + 1))
    out.append(f"{nm:27s} CSI {csi(q)[0]:.3f} -> {csi(q)[1]:.3f}, P(worse) {(y[:, 1] < y[:, 0]).mean():.0%}; right/drawn {q[0, 0]:.0f}/{q[0, 1]:.0f} -> {q[1, 0]:.0f}/{q[1, 1]:.0f}, observed {q[0, 2]:.0f}; smallest change with any 3 days out {d3:+.3f}")
    print(out[-1], flush=True)
sw = [int(np.abs(np.where(M, K[1], K[0]) - K[0])[L].astype(bool).sum()) for _, K in G]
out.append(f"{len(G)} day-grids; grids changed in the West {sum(x > 0 for x in sw)}")
print(out[-1])
(C.OUTPUT / "s199c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
