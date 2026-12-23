"""Section 230 (a): does the frozen live code (scripts/refs_last.py) reproduce the tested step? One run per call; also the RRFS fallback.
    V2A_TAG=2run python -m scripts.s230_parity <run>"""
import sys

import numpy as np

from ero import config as C
from scripts import refs_last as R
from scripts.s200_score import truth
from scripts.s212_seats import pp
from scripts.s225_scorecard import card

run, out = sys.argv[1], []
z, M = np.load(R.PART / f"part_{run}.npz"), dict(np.load(R.MODEL))
V, (_, UR, W) = [int(v) for v in z["V"]], truth()
P = pp([v for v in V])


def grid_(x):
    g = np.zeros(R.L.shape)
    g[R.L] = x
    return g


a = {v: grid_(x) for v, x in zip(V, z["P"])}
for nm, k, src, mod in (("REFS", "F", "refs", False), ("REFS, Moderates too", "F", "refs", True), ("RRFS fallback", "R", "rrfs", False)):
    if k in z.files:
        b = {v: np.nan_to_num(R.apply(run, a[v], grid_(x), v, moderates=mod, source=src, model=M)) for v, x in zip(V, z[k])}
        for h, s in (("all", "wc"), ("warm", "w"), ("cool", "c")):
            card(f"{run} frozen code, {nm}, {h}", {v: a[v] for v in V if R.season(v) in s}, b, P, UR, W, out)
(C.OUTPUT / f"s230_{run}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
