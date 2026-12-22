"""Section 200, after the FAIL (exploratory, decides nothing): where hi-res rain adds to Day 2. HRRR over a full year (leave one month out), RRFS Aug-Sep and Oct-Dec.
    V2A_TAG=2run python -m scripts.s200_explore   -> output/s200d.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import s200_score as Z
from scripts.s200_rrfs_d2 import B_END, S, TEST, L, day, lines, log

A = np.load(S / "stepa_pred.npz")
U, UR, W = Z.truth()
IY, IX = Z.IY, Z.IX
r = np.load(C.PROCESSED / "s198" / "rows2.npz")
from scripts.early_detect import CACHE

c = np.load(CACHE)
iy, ix = c["iy"][r["k"]], c["ix"][r["k"]]
oof = np.load(C.PROCESSED / "s198" / "oof2_a0_s0.npy")
D = {}
for v, i in pd.DataFrame({"v": r["valid"]}).groupby("v").indices.items():
    q = C.PROCESSED / "v20_inputs_2run" / f"{Z.vd(v, -1)}.npz"
    if q.exists():
        g = np.zeros(L.shape, np.float32)
        g[iy[i], ix[i]] = np.nan_to_num(oof[i])
        with np.load(q) as f:
            D[int(v)] = g, {k: f[f"2_{k}"] for k in ("ffg1", "ffg3")}
X = lambda v, d, n: Z.cols(*d, *(A[f"{n}_{k}_{v}"] for k in ("p", "pk1", "pk3")))
fv = [v for v in sorted(D) if v <= B_END and f"H_p_{v}" in A.files and v in U]
XF, y = np.stack([X(v, D[v], "H") for v in fv]), np.stack([U[v][IY, IX] for v in fv])
mo = np.array(fv) // 100
P = np.zeros(y.shape)
for m in np.unique(mo):
    P[mo == m] = Z.fitb(XF[mo != m].reshape(-1, 5), y[mo != m].ravel()).predict_proba(XF[mo == m].reshape(-1, 5))[:, 1].reshape(y[mo == m].shape)
mB = Z.fitb(XF.reshape(-1, 5), y.ravel())
sk = lambda p, t: 1 - ((p - t) ** 2).sum() / ((t.mean() - t) ** 2).sum()
E = grid.LON2D[IY, IX] > -104


def show(n, vs, a, b):
    a, b = np.stack(a), np.stack(b)
    o = []
    for nm, T in (("UFVS with reports", UR), ("warnings", W)):
        t = np.stack([T[v][IY, IX] for v in vs]).astype(float)
        e = np.column_stack([((x - t) ** 2).sum(1) for x in (a, b)])
        s = [(((x >= .15) & (t > 0)).sum(), (x >= .15).sum()) for x in (a, b)]
        cs = [h / max(f + t.sum() - h, 1) for h, f in s]
        o.append(f"{nm}: skill {sk(a, t):.4f} -> {sk(b, t):.4f} (P(worse) {Z.boot(e, vs, blk=3):.0%}; East {sk(a[:, E], t[:, E]):.4f} -> {sk(b[:, E], t[:, E]):.4f}, West {sk(a[:, ~E], t[:, ~E]):.4f} -> {sk(b[:, ~E], t[:, ~E]):.4f}), "
                 f"15%+ CSI {cs[0]:.3f} -> {cs[1]:.3f}, cells {s[0][1]} -> {s[1][1]}")
    log(f"{n} ({len(vs)} days)\n   " + "\n   ".join(o))


live = 1 / (1 + np.exp(-XF[:, :, 0]))
mm = np.array(fv) // 100 % 100
for n, ms in (("HRRR Jun-Sep", (6, 7, 8, 9)), ("HRRR Oct-Dec", (10, 11, 12)), ("HRRR Jan-Mar", (1, 2, 3)), ("HRRR Apr-May", (4, 5))):
    j = np.flatnonzero(np.isin(mm, ms))
    show(n, [fv[i] for i in j], live[j], P[j])
SD = Z.season_days()
for n, Q, lo, hi in (("RRFS Aug 14 - Sep 30", D, 20260814, 20260930), ("RRFS Oct 15 - Dec 19", SD, *TEST)):
    vs = [v for v in sorted(Q) if lo <= v <= hi and f"U_p_{v}" in A.files and v in UR]
    show(n, vs, [Q[v][0][IY, IX] for v in vs], [mB.predict_proba(X(v, Q[v], "U"))[:, 1] for v in vs])
(C.OUTPUT / "s200d.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
