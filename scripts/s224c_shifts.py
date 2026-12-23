"""Section 224c (exploratory): the real REFS gain against every wrong-day shift, by season. V2A_TAG=2run python -m scripts.s224c_shifts"""
import numpy as np

from ero import config as C
from scripts import s212_seats as S, s224_midday_last as M
from scripts.s215_prob import adjust
from scripts.s222_last import IX, IY, remap

out, csi = [], lambda f, o: (f & o).sum() / max((f | o).sum(), 1)
for d, G in M.GS.items():
    V = np.array(sorted(G))
    p, F = np.stack([G[v][IY, IX] for v in V]).astype(float), np.stack([M.R[f"F{d}_{v}"] for v in V]).astype(float)
    o, w = np.stack([M.P[v][IY, IX] for v in V]) >= 2, np.stack([M.W[v][IY, IX] for v in V]).astype(bool)
    low, cool, res = p < .40, V > 20261001, {}
    for n in range(max(cool.sum(), (~cool).sum())):
        i = np.arange(len(V))
        for k in (cool, ~cool):
            i[k] = np.roll(np.flatnonzero(k), -n)
        e = np.where(low, adjust(S.lgt(np.maximum(p, .002)), F[i][..., None], np.zeros_like(p), list(V), False, [2.3])[0] + 1e-6 * p, 50 + p)
        q = np.where(low, np.minimum(remap(e, p, V), .399), p)
        res[n] = [csi(q[k] >= .15, t[k]) - csi(p[k] >= .15, t[k]) for t in (o, w) for k in (~cool, cool)]
    for j, h in enumerate(("warm vs PP", "cool vs PP", "warm vs warnings", "cool vs warnings")):
        m = (~cool, cool)[j % 2].sum()
        x = np.array([res[n][j] for n in range(1, m)])
        out.append(f"Day {d} {h}: real {res[0][j]:+.4f}; {m - 1} wrong-day shifts: mean {x.mean():+.4f}, highest {x.max():+.4f}, at or above the real one {(x >= res[0][j]).sum()} ({(x >= res[0][j]).mean():.0%})")
print("\n".join(out))
(C.OUTPUT / "s224c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
