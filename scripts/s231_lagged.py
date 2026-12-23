"""Section 231: two consecutive REFS runs averaged, added last (VALIDATION.md 231, pre-registered).
    V2A_TAG=2run python -m scripts.s231_lagged d1 | u1 | m2"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C
from scripts.s225_scorecard import card
from scripts.s226_hrrr_last import PR, sea, step
from scripts.s227_smooth import B23, days, smooth, step_all
from scripts.s228_rest import data, grid_, onto

case, out = sys.argv[1], []
if case == "u1":
    p, arms, V, P, UR, W = data(case)
    F = next(iter(arms.values()))
else:
    p, F, V, P, UR, W = days(case)
src, key = {"d1": ("s217", "F2"), "u1": ("s215", "F1"), "m2": ("s215", "F2")}[case]      # the older run's signal for the same valid day
with np.load(PR / src / ("fields.npz" if src == "s217" else "refs.npz")) as z:
    K = {f"{v}": z[f"{key}_{v}"].astype(float) for v in V if f"{key}_{v}" in z.files}
k = np.array([str(v) in K for v in V])
V, p, F = [v for v in V if str(v) in K], p[k], F[k]
O = np.stack([K[str(v)] for v in V])
X = onto(O, V, F, V)
print(case, len(V), "days, correlation latest / older run", round(float(np.corrcoef(F.ravel(), O.ravel())[0, 1]), 2), "identical" if np.array_equal(F, O) else "")
a = {v: grid_(x) for v, x in zip(V, p)}
for nm, G in (("latest", F), ("older", X), ("mean", (F + X) / 2)):
    G = smooth(G, V, 2)
    for arm, q in (("Z2", step(p, G, V, B23)[0]), ("Z1", step_all(p, G, V))):
        b = {v: grid_(x) for v, x in zip(V, q)}
        for h, s in (("all", "wc"), ("warm", "w"), ("cool", "c")):
            if arm == "Z2" or h == "all":
                card(f"{case} {arm} {nm}, {h}", {v: a[v] for v in V if sea(v) in s}, b, P, UR, W, out)
(C.OUTPUT / f"s231_{case}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
