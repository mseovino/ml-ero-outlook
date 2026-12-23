"""Section 229: REFS probability-matched mean added last, Day 1 (VALIDATION.md 229, pre-registered).
    V2A_TAG=2run python -m scripts.s229_pmm"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from scripts.s200_rrfs_d2 import rain
from scripts.s212_seats import refs
from scripts.s225_scorecard import card
from scripts.s226_hrrr_last import IX, IY, PR, ratio, sea, step
from scripts.s227_smooth import B23, days, smooth, step_all
from scripts.s228_rest import grid_, onto

p, F, V, P, UR, W = days("d1")
R = {}
for v in V:
    a, q = refs(str(v))[1], PR / "ffg" / f"ffg_{v}.npz"
    if a is not None and q.exists():
        r = rain(*a)
        with np.load(q) as f:
            R[v] = ratio(r["pk1"], r["pk3"], f["ffg1"], f["ffg3"])[IY, IX]
k = np.array([v in R for v in V])
V, p, F, out = [v for v in V if v in R], p[k], F[k], []
X = onto(np.stack([R[v] for v in V]).astype(float), V, F, V)
a = {v: grid_(x) for v, x in zip(V, p)}
for nm, G in (("REFS odds alone", F), ("PMM alone", X), ("PMM + REFS odds", (F + X) / 2)):
    G = smooth(G, V, 2)
    for arm, q in (("Z2", step(p, G, V, B23)[0]), ("Z1", step_all(p, G, V))):
        b = {v: grid_(x) for v, x in zip(V, q)}
        for h, s in (("all", "wc"), ("warm", "w"), ("cool", "c")):
            card(f"{arm} {nm}, {h}", {v: a[v] for v in V if sea(v) in s}, b, P, UR, W, out)
(C.OUTPUT / "s229.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
