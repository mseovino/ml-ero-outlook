"""Section 234: wider Southeast Slights and the REFS / RRFS step together, cool season, overnight Days 1-3 (VALIDATION.md 234, pre-registered).
    V2A_TAG=2run python -m scripts.s234_both <d1|o2|o3>   then   pool"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C
from scripts import refs_last as R
from scripts.s200_score import truth
from scripts.s212_seats import pp
from scripts.s223_small_slights import wide
from scripts.s225_scorecard import card
from scripts.s226_hrrr_last import IX, IY, step
from scripts.s227_smooth import B23, smooth
from scripts.s228_rest import grid_

D = C.PROCESSED / "s234"
D.mkdir(exist_ok=True)
CASES, ARMS = ("d1", "o2", "o3"), ("live", "W", "R", "both")


def make(run):
    z = np.load(R.PART / f"part_{run}.npz")
    back = np.argsort(np.argsort(np.ravel_multi_index((IY, IX), R.L.shape)))
    k = np.array([R.season(v) == "c" for v in z["V"]])
    V, p, F = [int(v) for v in z["V"][k]], z["P"][k][:, back].astype(float), z["F"][k][:, back].astype(float)
    F, w = smooth(F, V, 2), np.stack([np.nan_to_num(wide(grid_(x).astype(np.float32), int(run[1])))[IY, IX] for x in p]).astype(float)
    np.savez_compressed(D / f"{run}.npz", V=np.array(V), live=p, W=w, R=step(p, F, V, B23)[0], both=step(w, F, V, B23)[0])
    se = lambda x: int((x >= .15).sum())
    print(run, len(V), "days; Slight+ cells live / W", se(p), se(w))


def pool():
    (_, UR, W), Z, out = truth(), {r: np.load(D / f"{r}.npz") for r in CASES}, []
    M = {a: {(int(v), int(r[1])): grid_(x) for r, z in Z.items() for v, x in zip(z["V"], z[a])} for a in ARMS}
    P = pp(sorted({k[0] for k in M["live"]}))
    for nm, a, b in (("W vs live", "live", "W"), ("R vs live", "live", "R"), ("both vs live", "live", "both"), ("both vs R", "R", "both"), ("both vs W", "W", "both")):
        for h, ds in (("Days 1-3", (1, 2, 3)), ("Day 1", (1,)), ("Day 2", (2,)), ("Day 3", (3,))):
            K = [k for k in M[a] if k[1] in ds]
            i = {k: k[0] * 10 + k[1] for k in K}                       # one id per map: the card counts maps, truths repeat by valid day
            T = lambda X: {i[k]: X[k[0]] for k in K}
            card(f"{nm}, {h}", {i[k]: M[a][k] for k in K}, {i[k]: M[b][k] for k in K}, T(P), T(UR), T(W), out)
    (C.OUTPUT / "s234.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    pool() if sys.argv[1] == "pool" else make(sys.argv[1])
