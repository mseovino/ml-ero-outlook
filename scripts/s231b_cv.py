"""Section 231b: the frozen code with tables that never saw the scored month (leave one month out), Moderates included, beside the in-sample tables of 230 and step_all of 227.
    V2A_TAG=2run python -m scripts.s231b_cv <run>"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C
from scripts import refs_last as R
from scripts.s200_score import truth
from scripts.s212_seats import pp
from scripts.s225_scorecard import card
from scripts.s226_hrrr_last import IX, IY
from scripts.s227_smooth import smooth, step_all

run, out = sys.argv[1], []
z, L = np.load(R.PART / f"part_{run}.npz"), R.L
V, p, F = [int(v) for v in z["V"]], z["P"].astype(float), z["F"].astype(float)
(_, UR, W), P = truth(), pp([int(v) for v in z["V"]])
mo = np.array([v // 100 for v in V])


def grid_(x):
    g = np.zeros(L.shape)
    g[L] = x
    return g


a, G = {v: grid_(x) for v, x in zip(V, p)}, {"Z2 unseen month": {}, "Z1 unseen month": {}, "Z1 same days": {}}
full = {f"{run}_{k}": x for k, x in R.tables(p, F, V).items()}
for m in np.unique(mo):
    k = mo != m
    T = {f"{run}_{n}": x for n, x in R.tables(p[k], F[k], [v for v, t in zip(V, k) if t]).items()}
    for i in np.flatnonzero(~k):
        f = grid_(F[i])
        for nm, t, md in (("Z2 unseen month", T, False), ("Z1 unseen month", T, True), ("Z1 same days", full, True)):
            G[nm][V[i]] = np.nan_to_num(R.apply(run, a[V[i]], f, V[i], moderates=md, model=t))
o = np.argsort(np.ravel_multi_index((IY, IX), L.shape))          # grid order <-> the test scripts' cell order
back = np.argsort(o)
q = step_all(p[:, back], smooth(F[:, back], V, 2), V)[:, o]
G["Z1 test script (227)"] = {v: grid_(x) for v, x in zip(V, q)}
for nm, b in G.items():
    for h, s in (("all", "wc"), ("warm", "w"), ("cool", "c")):
        card(f"{run} {nm}, {h}", {v: a[v] for v in V if R.season(v) in s}, b, P, UR, W, out)
(C.OUTPUT / f"s231b_{run}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
