"""Section 203: average of three stack seeds vs the live seed (VALIDATION.md 203).
    V2A_TAG=2run python -m scripts.s203_seed_bag LEAD [LEAD ...]"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C
from scripts.s200_score import IX, IY, L, boot, lg, truth
from scripts.s201_score import equal_area, sk


def main(leads):
    from scripts.s124_pp import pp_backtest
    _, UR, W = truth()
    for d in leads:
        S = []
        for s in range(3):
            with np.load(C.PROCESSED / f"early_detect_preds_s198{'' if d <= 3 else 'd45'}_a0_s{s}.npz") as z:
                m = z["day"] == d
                p = z["p_v20" if d <= 3 else "p_v12"][m]
                v, iy, ix = z["valid"][m], z["iy"][m], z["ix"][m]
            u, inv = np.unique(v, return_inverse=True)
            g = np.full((len(u), *L.shape), np.nan, np.float32)
            g[inv, iy, ix] = p
            S.append(g[:, IY, IX])
        ok = np.array([np.isfinite(S[0][i]).any() and int(x) in UR and int(x) in W for i, x in enumerate(u)])
        S, u = [np.nan_to_num(x[ok]) for x in S], u[ok]
        B = 1 / (1 + np.exp(-np.mean([lg(x) for x in S], 0)))
        B = np.where(S[0] > 0, B, 0)
        t, w = (np.stack([T[int(x)][IY, IX] for x in u]).astype(np.float32) for T in (UR, W))
        e = lambda p, y: ((p - y) ** 2).sum(1)
        pw = lambda y: boot(np.column_stack([e(S[0], y), e(B, y)]), u, blk=7)
        P = {int(k): x for k, x in pp_backtest([int(x) for x in u]).items()}
        k = np.array([int(x) in P for x in u])
        cat = np.stack([np.where(P[int(x)] > 4, 0, P[int(x)])[IY, IX] for x in u[k]])
        c, pb = equal_area(S[0][k], B[k], cat, u[k], 7)
        bs = [sk(x, t) for x in S]
        R = {"a": sk(B, t) > max(bs) and pw(t) < .1, "b": c[1, :2].mean() > c[0, :2].mean(), "b80": pb >= .8, "c": pw(w) < .5}
        print(f"Day {d} ({len(u)} days): Brier skill seeds " + " ".join(f"{x:.4f}" for x in bs) + f", average {sk(B, t):.4f}, P(worse) {pw(t):.1%}; equal area MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, "
              f"MDT-level {c[0, 2]:.3f} -> {c[1, 2]:.3f}, P(better) {pb:.0%}; warnings P(worse) {pw(w):.0%} | { {a: bool(x) for a, x in R.items()} }", flush=True)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]])
