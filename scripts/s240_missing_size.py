"""Section 240: nights without the AIGEFS brought back to the usual size by a rank mapping (VALIDATION.md 240, pre-registered). Uses the 238 tables.
    V2A_TAG=2run python -m scripts.s240_missing_size maps | score 13 | score 45"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C
from scripts import s238_no_aigefs as N

D, L = N.D, N.L
WARM = (6, 7, 8, 9)


def onto(x, a, b):
    """x by its middle rank in a onto the distribution of b."""
    a, b = np.sort(a), np.sort(b)
    r = (np.searchsorted(a, x, "left") + np.searchsorted(a, x, "right")) / 2 / len(a)
    return np.interp(r, (np.arange(len(b)) + .5) / len(b), b)


def maps():
    from scripts.early_detect import CACHE
    valid = np.load(CACHE)["valid"]
    for d in range(1, 6):
        m, t = (np.load(D / f"oof{d}_{a}_s0.npy") for a in "MT")
        mo = valid[np.load(N.R198 / f"rows{d}.npz")["k"]] // 100
        se, ok, q = np.isin(mo % 100, WARM), np.isfinite(m) & np.isfinite(t), np.full(len(m), np.nan)
        for u in np.unique(mo[ok]):
            own, tr = ok & (mo == u), ok & (mo != u) & (se == (u % 100 in WARM))
            q[own] = onto(m[own], m[tr], t[tr])
        np.save(D / f"oof{d}_Q_s0.npy", q)
        print(f"day {d}: share of cells >= 15%: on time {(t[ok] >= .15).mean():.4f}, missing {(m[ok] >= .15).mean():.4f}, mapped {(q[ok] >= .15).mean():.4f}", flush=True)
    N.maps("Q", 0)


def score(lg):
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    days = (1, 2, 3) if lg == "13" else (4, 5)
    Z = {a: np.load(D / f"maps_{a}_s0.npz") for a in "TMQ"}
    _, UR, W = truth()
    ks = [k for k in sorted(tuple(map(int, k.split("_"))) for k in Z["T"].files) if k[1] in days]
    P = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in ks})).items()}
    ks = [k for k in ks if k[0] in P and k[0] in UR and k[0] in W]
    A = {a: {k: z[f"{k[0]}_{k[1]}"] for k in ks} for a, z in Z.items()}
    csi, out, ok = lambda a, b: (a & b).sum() / max((a | b).sum(), 1), [], {}
    for se in ("all", "warm", "cool"):
        K = [k for k in ks if se == "all" or (k[0] // 100 % 100 in WARM) == (se == "warm")]
        p, u, w = np.stack([P[k[0]] for k in K]), np.stack([UR[k[0]] & L for k in K]), np.stack([W[k[0]] & L for k in K])
        G = {a: np.stack([np.where(L, A[a][k], 0) for k in K]) for a in "TMQ"}
        lo, T = np.maximum.reduce(list(G.values())) < .40, {}
        out.append(f"Days {lg[0]}-{lg[1]}, {se} ({len(K)} maps): Brier (below .40) | PP MRGL+ SLGT+ MDT+ | warnings SLGT+ | cells 5 / 15 / 40% | false Moderates")
        for a, f in G.items():
            T[a] = t = [((f - u)[lo & L[None]] ** 2).mean(), csi(f >= .05, (p >= 1) & L), csi(f >= .15, (p >= 2) & L), csi(f >= .40, (p >= 3) & L), csi(f >= .15, w),
                        *(int((f >= x).sum()) for x in (.05, .15, .40)), int(((f >= .40) & (p < 2)).sum())]
            out.append(f"  {a}: {t[0]:.6f} | {t[1]:.4f} {t[2]:.4f} {t[3]:.4f} | {t[4]:.4f} | {t[5]} / {t[6]} / {t[7]} | {t[8]}")
        t, m, x = T["T"], T["M"], T["Q"]
        if se != "all":
            ok[se] = {"Brier": x[0] <= 1.0025 * t[0], "SLGT PP": x[2] >= t[2] - .003, "MRGL PP": x[1] >= t[1] - .002, "warnings": x[4] >= t[4] - .003, "MDT PP": x[3] >= t[3] - .010,
                      "false MDT": x[8] <= 1.10 * t[8], "b Brier": x[0] <= m[0], "b warnings": x[4] >= m[4] - .003, "b false MDT": x[8] <= m[8]}
        card(f"{se}: M -> Q", {k: A["M"][k] for k in K}, {k: A["Q"][k] for k in K}, P, UR, W, out)
    for se, r in ok.items():
        out.append(f"RULES {se}: {'PASS' if all(r.values()) else 'FAIL'}  not met: {[k for k, b in r.items() if not b]}")
    print("\n".join(map(str, out)))
    (C.OUTPUT / f"s240_{lg}.txt").write_text("\n".join(map(str, out)), encoding="utf-8")


if __name__ == "__main__":
    {"maps": maps, "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
