"""Section 214, check: the same ceiling with the weight of the observed rain refitted (leave one month out), and observed rain alone.
    V2A_TAG=2run python -m scripts.s214b_refit"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C
from scripts import s212_seats as S
from scripts.s200_score import truth
from scripts.s201_score import equal_area

IY, IX, L = S.IY, S.IX, S.L
with np.load(C.PROCESSED / "st4_cell_daily.npz") as z:
    di, q4 = {int(v): i for i, v in enumerate(z["dates"])}, z["q"]
arms, UR = np.load(S.D / "arms.npz"), truth()[1]
P, out = S.pp(sorted({int(k.split("_")[1]) for k in arms.files})), []
for d in (1, 2, 3):
    ini = {S.vday(s, d): s for s in S.DAYS}
    V = [v for v in sorted(int(k.split("_")[1]) for k in arms.files if k.startswith(f"L{d}_")) if v in P and v in UR and v in di and np.isfinite(q4[di[v]].reshape(L.shape)[IY, IX]).mean() > .9]
    p = np.stack([arms[f"L{d}_{v}"] for v in V]).astype(float)
    T = np.stack([np.nan_to_num(q4[di[v]].reshape(L.shape)[IY, IX]) for v in V]).astype(float)
    F = []
    for v in V:
        with np.load(C.PROCESSED / "ffg" / f"ffg_{ini[v]}.npz") as z:
            F.append(S.clip5(q4[di[v]].reshape(L.shape) / np.where(z["ffg6"] > 0, z["ffg6"], np.nan))[IY, IX])
    F = np.stack(F).astype(float)
    y = np.stack([UR[v][IY, IX] for v in V]).astype(int)
    cat = np.stack([P[v][IY, IX] for v in V])
    X = np.stack([S.lgt(p), S.l1(T), S.l1(T) ** 2, F, S.lgt(p) * S.l1(T)], -1)
    va = np.array(V)
    mo, cool, r = va // 100, va >= 20261014, np.zeros_like(p)
    for m in np.unique(mo):
        a = mo != m
        k = LogisticRegression(C=1.0, max_iter=500).fit(X[a].reshape(-1, X.shape[-1]), y[a].ravel())
        r[mo == m] = k.decision_function(X[mo == m].reshape(-1, X.shape[-1])).reshape(-1, p.shape[1])
    for nm, k in (("warm", ~cool), ("cool", cool)):
        vs = [int(v) for v in va[k]]
        a, b = equal_area(p[k], r[k], cat[k], vs, 7)[0], equal_area(p[k], F[k] + 1e-3 * S.l1(T[k]), cat[k], vs, 7)[0]
        c = np.corrcoef(S.l1(T[k]).ravel(), cat[k].ravel())[0, 1], np.corrcoef(S.lgt(p[k]).ravel(), cat[k].ravel())[0, 1]
        out.append(f"Day {d} {nm} ({k.sum()} days): " + " | ".join(f"{t} live {a[0, j]:.3f}, observed rain with refitted weight {a[1, j]:.3f}, observed rain / FFG alone {b[1, j]:.3f}" for j, t in enumerate(("MRGL+", "SLGT+", ".40"))) + f" | correlation with PP: rain {c[0]:.2f}, live {c[1]:.2f}")
print("\n".join(out))
with open(C.OUTPUT / "s214.txt", "a", encoding="utf-8") as f:
    f.write("\n".join(["refitted (s214b):"] + out) + "\n")
