"""Section 214, check 2: observed rain smoothed like PP, weights fitted within a season (leave one 7-day block group out) to PP Slight+, dates checked.
    V2A_TAG=2run python -m scripts.s214c_smooth"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression

from ero import config as C
from scripts import s212_seats as S
from scripts.s201_score import equal_area

IY, IX, L = S.IY, S.IX, S.L
with np.load(C.PROCESSED / "st4_cell_daily.npz") as z:
    di, q4 = {int(v): i for i, v in enumerate(z["dates"])}, z["q"]
arms = np.load(S.D / "arms.npz")
P, out = S.pp(sorted({int(k.split("_")[1]) for k in arms.files})), []
sm = lambda g, s: (ndi.gaussian_filter(np.where(L, np.nan_to_num(g), 0).astype(float), s) / np.maximum(ndi.gaussian_filter(L.astype(float), s), .05))[IY, IX]
g = lambda i: q4[i].reshape(L.shape)
V0 = [v for v in sorted(int(k.split("_")[1]) for k in arms.files if k.startswith("L1_")) if v in P and all(di.get(v, -9) + o in range(len(q4)) for o in (-1, 0, 1))]
out.append("PP Slight+ vs smoothed rain, correlation at day offset " + ", ".join(f"{o:+d}: {np.corrcoef(np.concatenate([S.l1(sm(g(di[v] + o), 1.)) for v in V0]), np.concatenate([(P[v][IY, IX] >= 2) for v in V0]))[0, 1]:.3f}" for o in (-1, 0, 1)))
for d in (1, 2, 3):
    ini = {S.vday(s, d): s for s in S.DAYS}
    V = [v for v in sorted(int(k.split("_")[1]) for k in arms.files if k.startswith(f"L{d}_")) if v in P and v in di and np.isfinite(g(di[v])[IY, IX]).mean() > .9]
    va = np.array(V)
    p = np.stack([arms[f"L{d}_{v}"] for v in V]).astype(float)
    cat = np.stack([P[v][IY, IX] for v in V])
    X = [S.lgt(p)]
    ff = [np.load(C.PROCESSED / "ffg" / f"ffg_{ini[v]}.npz")["ffg6"] for v in V]
    for s in (.7, 1.5):
        X.append(np.stack([S.l1(sm(g(di[v]), s)) for v in V]))
        X.append(np.stack([sm(S.clip5(g(di[v]) / np.where(f > 0, f, np.nan)), s) for v, f in zip(V, ff)]))
    X = np.stack(X, -1)
    cool = va >= 20261014
    blk = np.array([S.dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in V])
    for nm, k in (("warm", ~cool), ("cool", cool)):
        r = np.zeros_like(p)
        for b in range(4):
            te = k & (blk % 4 == b)
            tr = k & ~te
            r[te] = LogisticRegression(max_iter=500).fit(X[tr].reshape(-1, X.shape[-1]), (cat[tr] >= 2).ravel()).decision_function(X[te].reshape(-1, X.shape[-1])).reshape(-1, p.shape[1])
        vs = [int(v) for v in va[k]]
        a, b = equal_area(p[k], r[k], cat[k], vs, 7)
        c = equal_area(p[k], X[k][..., 2] + .1 * X[k][..., 1], cat[k], vs, 7)[0]
        out.append(f"Day {d} {nm} ({k.sum()} days): " + " | ".join(f"{t} live {a[0, j]:.3f}, live + observed rain {a[1, j]:.3f}, observed rain alone {c[1, j]:.3f}" for j, t in enumerate(("MRGL+", "SLGT+", ".40"))))
print("\n".join(out))
with open(C.OUTPUT / "s214.txt", "a", encoding="utf-8") as f:
    f.write("\n".join(["smoothed, fitted within season (s214c):"] + out) + "\n")
