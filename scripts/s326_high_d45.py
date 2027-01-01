"""Section 326: a High on Days 4-5 for large atmospheric rivers in Los Angeles / San Diego? (VALIDATION.md 326, plan committed first)
    V2A_TAG=2run python -m scripts.s326_high_d45     -> output/s326.txt, data/processed/s326.npz (chance per winter left out)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C
from scripts import s251_west_coast as W

AR, FULL = np.load(W.D / "area.npy").ravel(), W.RAIN + W.INGR
VERS = (FULL, [c for c in FULL if not c.startswith("wet")])
LINE, BOXES, BIG = .80, 4, 7
num = lambda d: int(f"{d:%Y%m%d}")
day = lambda v: dt.date(v // 10000, v // 100 % 100, v % 100)
winter = lambda v: np.where(v // 100 % 100 >= 10, v // 10000, v // 10000 - 1)


def chance(a):
    """(lead, area) -> valid days, chance of a PP Moderate in or next to the box (left-out winter), GEFS mean rain and its rank: days x boxes of the area."""
    from scipy import ndimage as ndi
    from scripts.s253_ne_moderates import full_truth
    d, k = a
    T = full_truth()
    v, i, ar, X = W.loadx(d)
    m = (ar == k) & np.isin(v, [x for x in T])
    v, i, ar, X = v[m], i[m], ar[m], X[m]
    M = {int(x): ndi.maximum_filter(T[int(x)] >= 3, 3).ravel() for x in np.unique(v)}
    y, w, p = np.array([M[int(x)][j] for x, j in zip(v, i)]), winter(v), np.zeros(len(v))
    for s in np.unique(w):
        tr, te = w != s, w == s
        for cols in VERS:
            Z = W.design(X, ar, cols, False)
            p[te] += W.Logit().fit(Z[tr], y[tr]).lin(Z[te]) / 2
    b = np.flatnonzero(AR == k)
    days = np.array(sorted(int(x) for x in T if x // 100 % 100 in W.COOL and v.min() <= x <= v.max()))
    have = np.array([num(day(x) - dt.timedelta(d - 1)) for x in days])
    ok = np.array([any((C.PROCESSED / f / f"{h}.npz").exists() for f in ("sev5_inputs", "sev5q_inputs", "s251d/sev5")) for h in have])
    days = days[ok]
    r, c = np.searchsorted(days, v), np.searchsorted(b, i)
    hit = (r < len(days)) & (days[np.minimum(r, len(days) - 1)] == v)
    P, Q, R = np.zeros((len(days), len(b))), np.zeros((len(days), len(b))), np.zeros((len(days), len(b)))
    P[r[hit], c[hit]] = 1 / (1 + np.exp(-p[hit]))
    Q[r[hit], c[hit]], R[r[hit], c[hit]] = X[hit, W.ALL.index("pct_mean")], X[hit, W.ALL.index("mean24")]
    return a, days, P, Q, R


def main():
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s); print(s, flush=True)
        (C.OUTPUT / "s326.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    jobs = [(d, 1) for d in (3, 4, 5)] + [(d, k) for k in (2, 4) for d in (3, 4, 5)]
    with ProcessPoolExecutor(5) as ex:
        R = {r[0]: r[1:] for r in ex.map(chance, jobs)}
    np.savez_compressed(C.PROCESSED / "s326.npz", **{f"{n}_{d}_{k}": a for (d, k), r in R.items() for n, a in zip("vPQR", r)})
    T = full_truth()
    wz = dict(np.load(C.PROCESSED / "wpc_ero_d15.npz"))
    for k in (1, 2, 4):
        b = np.flatnonzero(AR == k)
        least, big = (BOXES, BIG) if k == 1 else (max(2, round(BOXES * len(b) / 21)), round(len(b) / 3))
        common = sorted(set.intersection(*[set(R[d, k][0].tolist()) for d in (3, 4, 5)]))
        v = np.array(common)
        t = np.stack([T[x].ravel()[b] for x in common])
        B, H = (t >= 3).sum(1) >= big, (t >= 4).any(1)
        wp = {int(a) for a, dd, c in zip(wz["valid"], wz["day"], wz["cat"]) if dd == 1 and (c.ravel()[b] >= 4).any()}
        say(f"\n{'=' * 8} {W.AREAS[k]}: {len(b)} boxes, {len(v)} days {v[0]} to {v[-1]}, {len(np.unique(winter(v)))} winters; {B.sum()} big days, {H.sum()} PP High days: {v[H].tolist()}")
        S = {}
        for d in (3, 4, 5):
            s = np.isin(R[d, k][0], v)
            P = R[d, k][1][s]
            S[d] = np.sort(P, 1)[:, -least]                       # the line at which the day just has enough boxes
        w = winter(v)
        n3 = {x: ((S[3] >= LINE) & (w != x)).sum() for x in np.unique(w)}
        for d in (3, 4, 5):
            s = np.isin(R[d, k][0], v)
            hi = {"S": S[d] >= LINE, "N": np.zeros(len(v), bool)}
            for x in np.unique(w):
                o = np.sort(S[d][w != x])[::-1]
                hi["N"][w == x] = S[d][w == x] >= o[max(n3[x], 1) - 1]
            rank = R[d, k][2][s].mean(1) + R[d, k][3][s].mean(1) * 1e-3
            hi["R"] = np.zeros(len(v), bool)
            hi["R"][np.argsort(-rank)[:hi["N"].sum()]] = True
            for n, h in hi.items():
                near = np.array([B[np.isin(v, [num(day(x) + dt.timedelta(1)), num(day(x) - dt.timedelta(1))])].any() for x in v[h & ~B]], bool)
                since = v >= 20210101
                say(f"Day {d} {n}: {h.sum()} High days, {(h & B).sum()} big ({(h & B).sum() / max(h.sum(), 1):.0%}), {near.sum()} more one day off, {(h & (t >= 3).any(1)).sum()} with any PP Moderate; PP High days with a High {(h & H).sum()} of {H.sum()}; big days {(h & B).sum() / max(B.sum(), 1):.0%}; WPC Day 1 Highs since 2021 {sum(int(a) in wp for a in v[h & since])} of {sum(int(a) in wp for a in v)}")
                if n != "R" or d == 4:
                    say("    " + " ".join(f"{a}{'H' if c else 'B' if e else 'm' if f else '-'}" for a, c, e, f in zip(v[h], H[h], B[h], (t >= 3).any(1)[h])))
        say("PP High days, chance at the 4th highest box (or its share) on Day 3 / 4 / 5: " + "; ".join(f"{a} {S[3][j]:.2f} / {S[4][j]:.2f} / {S[5][j]:.2f}" for j, a in enumerate(v) if H[j]))


if __name__ == "__main__":
    main()
