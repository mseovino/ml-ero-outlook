"""Section 247: the impact nudger in the cool season, under .40 only (VALIDATION.md 247, pre-registered).
    V2A_TAG=2run python -m scripts.s247_cool_nudger fit LEAD   -> data/processed/s247/d<lead>.npz (Oct-May folds)
    V2A_TAG=2run python -m scripts.s247_cool_nudger score      -> output/s247.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json
import sys

import numpy as np

from ero import config as C, grid
from scripts import s204_nudger_clean as N

D, COOL, L = C.PROCESSED / "s247", (10, 11, 12, 1, 2, 3, 4, 5), grid.land_mask()
D.mkdir(exist_ok=True)


def fit(d):
    """204's fit() with the cool months as folds; its NEW6 recipe and the live calibration B."""
    N.D, N.WARM, N.ARMS = D, COOL, {"DUMMY": ("old", 1), "NEW6": ("clean", 600)}   # DUMMY: 204's loop needs an old-label arm; never scored
    N.fit(d)


def final_maps():
    from scripts import impact_overlay as IO, s114_scorecard as S
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    ML = {k: g for k, g in S.ml_grids().items() if k[1] <= 3 and k[0] % 10000 // 100 in COOL and 20250702 <= k[0] <= 20260930}
    AI, SV, A, F, E = aifs_grids(sorted(ML)), sev_grids(), {}, {}, {}
    for d in (1, 2, 3):
        z = np.load(D / f"d{d}.npz")
        m = np.isfinite(z["B_p"])
        r, sub = {c: z[c][m] for c in ("v", "d", "cell")}, {k: g for k, g in ML.items() if k[1] == d}
        gb, gn = (to_grids(r, z[f"{a}_p"][m], sub) for a in ("B", "NEW6"))
        ks = sorted(k for k in gb if k in sub)
        q, t = [], []
        for k in ks:
            R = regime(init_of(*k), d, L)
            A[k], n = (np.nan_to_num(chain(g[k], ML[k], AI.get(k), SV.get(k), d, model, R)).astype(float) for g in (gb, gn))
            F[k] = np.where(A[k] >= .40, A[k], np.minimum(n, .399))
            q.append(F[k][L]), t.append(np.nan_to_num(gn[k])[L])
        a, q, t = np.stack([A[k][L] for k in ks]), np.stack(q), np.stack(t)
        lo, e = a < .40, a.copy()
        x = np.empty(lo.sum())
        x[np.lexsort((t[lo], q[lo]))] = np.sort(a[lo])
        e[lo] = x
        for k, y in zip(ks, e):
            E[k] = np.zeros(L.shape)
            E[k][L] = y
    return A, {"F": F, "E": E}


def score():
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    A, X = final_maps()
    _, UR, W = truth()
    FL, out = {int(k): g.astype(bool) for k, g in np.load(C.PROCESSED / "s200" / "flash.npz").items()}, []
    P = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in A})).items()}
    ks = sorted(k for k in A if k[0] in P and k[0] in W and k[0] in UR)
    mo = lambda k: k[0] // 100 % 100
    for a, B in X.items():
        for nm, keep in (("Days 2-3", lambda k: k[1] > 1), ("Day 2", lambda k: k[1] == 2), ("Day 3", lambda k: k[1] == 3), ("Days 2-3, Dec-Feb", lambda k: k[1] > 1 and mo(k) in (12, 1, 2)),
                         ("Days 2-3, Oct-Nov and Mar-May", lambda k: k[1] > 1 and mo(k) not in (12, 1, 2)), ("Day 1 (reported only)", lambda k: k[1] == 1)):
            K = [k for k in ks if keep(k)]
            card(f"{a} {nm}", {k: A[k] for k in K}, B, P, UR, W, out)
            r = [[sum(((G[k] - T(k[0]))[L & (A[k] < .40)] ** 2).sum() for k in K) for G in (A, B)] for T in (lambda v: FL.get(v, np.zeros_like(L)), lambda v: FL.get(v, np.zeros_like(L)) | W[v].astype(bool))]
            c = [[sum(int(((G[k] >= t) & L).sum()) for k in K) for t in (.05, .15, .40)] for G in (A, B)]
            out.append(f"   Brier change: reports alone {r[0][1] / r[0][0] - 1:+.2%}, warnings or reports {r[1][1] / r[1][0] - 1:+.2%} | cells 5/15/40: {c[0]} -> {c[1]}")
    print("\n".join(out), flush=True)
    (C.OUTPUT / "s247.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fit(int(sys.argv[2])) if sys.argv[1] == "fit" else score()
