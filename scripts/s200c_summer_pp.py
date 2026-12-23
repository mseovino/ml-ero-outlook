"""Section 200c: the summer Day 2 HRRR / RRFS step against PP v5.3 at equal area (VALIDATION.md 200c).
    V2A_TAG=2run python -m scripts.s200c_summer_pp"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from scripts.s200_score import IX, IY, S, boot, cols, fitb, lg, truth, vd
from scripts.s201_score import base, equal_area, sk
from scripts.s124_pp import pp_backtest

A, B, out = np.load(S / "stepa_pred.npz"), base(2), []
U, UR, W = truth()
ffg = {}
for v in B:
    q = C.PROCESSED / "v20_inputs_2run" / f"{vd(v, -1)}.npz"
    if v // 100 % 100 in (6, 7, 8, 9) and v <= 20260930 and v in U and q.exists():
        with np.load(q) as f:
            ffg[v] = {k: f[f"2_{k}"] for k in ("ffg1", "ffg3")}


def grid_(v):
    from scripts.s200_score import L
    g = np.zeros(L.shape, np.float32)
    g[IY, IX] = B[v]
    return g


P = {int(k): np.where(x > 4, 0, x)[IY, IX] for k, x in pp_backtest(sorted(ffg)).items()}
D = {t: [v for v in sorted(ffg) if f"{t}_p_{v}" in A.files and v in W and v in P] for t in "HU"}
X = {t: np.stack([cols(grid_(v), ffg[v], *(A[f"{t}_{k}_{v}"] for k in ("p", "pk1", "pk3"))) for v in D[t]]) for t in "HU"}
y, mh = np.stack([U[v][IY, IX] for v in D["H"]]), np.array(D["H"]) // 100
M = {m: fitb(X["H"][mh != m].reshape(-1, X["H"].shape[-1]), y[mh != m].ravel()) for m in {v // 100 for t in "HU" for v in D[t]}}
R = []
for t, nm, blk, need in (("H", "HRRR stand-in", 7, .9), ("U", "RRFS", 3, .8)):
    vs = np.array(D[t])
    q = np.stack([M[v // 100].predict_proba(x)[:, 1] for v, x in zip(D[t], X[t])])
    p, cat = np.stack([B[v] for v in D[t]]), np.stack([P[v] for v in D[t]])
    ur, w = (np.stack([T[v][IY, IX] for v in D[t]]).astype(float) for T in (UR, W))
    s, pb = equal_area(p, q, cat, vs, blk)
    pw = boot(np.column_stack([((x - w) ** 2).sum(1) for x in (p, q)]), vs, blk=blk)
    ok = pb >= need and s[1, :2].mean() > s[0, :2].mean() and s[1, 1] >= s[0, 1] and pw < .5
    R.append(ok)
    out.append(f"{nm} ({len(vs)} days {vs[0]}..{vs[-1]}): MRGL+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, SLGT+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, .40 level {s[0, 2]:.3f} -> {s[1, 2]:.3f}, P(better) {pb:.0%} | UFVS with reports skill {sk(p, ur):.4f} -> {sk(q, ur):.4f} | "
               f"warnings {sk(p, w):.4f} -> {sk(q, w):.4f}, P(worse) {pw:.0%} -> {'ok' if ok else 'not ok'}")
out.append("PASS" if all(R) else "FAIL")
print("\n".join(out))
(C.OUTPUT / "s200c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
