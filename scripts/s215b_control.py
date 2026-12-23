"""Section 215, control: the same one-number step with the REFS FFG probability of another day of the same month (location learning would survive this), and the step without its strongest days.
    V2A_TAG=2run python -m scripts.s215b_control"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from scripts import s212_seats as S
from scripts.s200_score import truth
from scripts.s201_score import equal_area
from scripts.s215_prob import D, IX, IY, adjust, part

UR, ca, rf = truth()[1], np.load(C.PROCESSED / "s213" / "cand.npz"), np.load(D / "refs.npz")
P, out = S.pp(sorted({int(k.split("_")[1]) for k in ca.files})), []
for d in (1, 2):
    V = [v for v in sorted(int(k.split("_")[1]) for k in ca.files if k.startswith("CAND") and k.endswith(f"_{d}")) if v in P and v in UR and v <= 20261219 and f"F{d}_{v}" in rf.files]
    p, F = np.stack([ca[f"CAND_{v}_{d}"][IY, IX] for v in V]).astype(float), np.stack([rf[f"F{d}_{v}"] for v in V]).astype(float)
    y, cat = np.stack([UR[v][IY, IX] for v in V]).astype(float), np.stack([P[v][IY, IX] for v in V])
    mo = np.array([part(v) for v in V])
    rng = np.random.default_rng(1)
    for n in ("right day", "wrong day 1", "wrong day 2"):
        G = F.copy()
        if n != "right day":
            for m in np.unique(mo):
                i = np.where(mo == m)[0]
                G[i] = F[np.roll(i, rng.integers(5, len(i) - 5))]
        z, b = adjust(S.lgt(p), G[..., None], y, V, False)
        c, pb = equal_area(p, z + 1e-6 * p, cat, V, 7)
        out.append(f"Day {d}, REFS from the {n}: MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, P(better) {pb:.0%}, slopes {[x[0] for x in b.values()]}")
        if n == "right day":
            s = np.sort((z + 1e-6 * p).ravel())[::-1][int((p >= .15).sum()) - 1]
            g = np.array([(((z + 1e-6 * p)[i] >= s) & (cat[i] >= 2)).sum() - ((p[i] >= .15) & (cat[i] >= 2)).sum() for i in range(len(V))])
            keep = np.ones(len(V), bool)
            keep[np.argsort(-g)[:5]] = False
            c, pb = equal_area(p[keep], (z + 1e-6 * p)[keep], cat[keep], [v for v, k in zip(V, keep) if k], 7)
            out.append(f"      without its 5 best days ({', '.join(str(V[i]) for i in np.argsort(-g)[:5])}): SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, P(better) {pb:.0%}; days with more / fewer Slight hits {(g > 0).sum()} / {(g < 0).sum()}")
print("\n".join(out))
(C.OUTPUT / "s215b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
