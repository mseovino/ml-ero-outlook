"""Section 306b: East Oct-May Days 1-2 Moderates only where the storm's own chance is 40% or more (VALIDATION.md 306b, plan committed first).
    V2A_TAG=2run python -m scripts.s306b_map          -> output/s306b.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts.s306_storms import D, L, N8, RAINY, REG, SIZE, design, loso, storms, yr

E6, BAR = 1e-6, .40


def chances():
    """{(valid, lead): [(mask of the storm and its neighbours, chance)]}; each winter from a fit on the others, winters without PP from all."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    A = np.load(D / "storms.npz")["A"]
    k = A[:, 3] >= 0
    s, Z, y = np.array([yr(int(v)) for v in A[:, 0]]), design(A), A[:, 3] >= 10
    m = np.full(len(A), np.nan)
    m[k] = loso(Z[k], y[k], s[k])
    q = StandardScaler().fit(Z[k & (s != 2026)])
    f = LogisticRegression(C=.1, max_iter=2000).fit(q.transform(Z[k & (s != 2026)]), y[k & (s != 2026)])
    m[~k] = f.decision_function(q.transform(Z[~k]))
    p, out = 1 / (1 + np.exp(-m)), {}
    for d in (1, 2):
        with np.load(C.PROCESSED / "s282" / f"table_{d}.npz") as z:
            v, i, x = z["v"], z["i"], z["X"][:, 0].astype(float)
        rows = A[:, 1] == d
        e, j = np.flatnonzero(np.diff(v, prepend=-1, append=-1)), 0
        P = p[rows]
        for a, b in zip(e[:-1], e[1:]):
            g = np.zeros(L.size)
            g[i[a:b]] = np.nan_to_num(x[a:b])
            lab, n = ndi.label(REG & (g.reshape(L.shape) >= RAINY), N8)
            o = []
            for h in range(1, n + 1):
                if (lab == h).sum() >= SIZE:
                    o.append((ndi.binary_dilation(lab == h, N8), P[j]))
                    j += 1
            out[int(v[a]), d] = o
        assert j == rows.sum(), (j, rows.sum())
    return out


def areas(P):
    lab, n = ndi.label(ndi.binary_dilation(P, N8), N8)
    return [q for h in range(1, n + 1) if (q := (lab == h) & P).sum() >= 3]


def main(H=None, name="s306b"):
    from scripts.s253_ne_moderates import full_truth
    from scripts.s279_east_options import samples
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / f"{name}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    T, H = full_truth(), H or chances()
    R = []   # sample, valid, lead, value, right, kept, no table
    touched = {}
    G = {}
    for d in (1, 2):
        for s, days in samples(d).items():
            if s == "copy2":
                continue
            for v, g in days:
                if v > 20261217:
                    continue
                g, w = np.nan_to_num(np.asarray(g, float)), T[v] >= 3
                m = REG & (g >= .40 - E6)
                G[s, v, d] = (g, m, w)
                if not m.any():
                    continue
                keep = np.zeros_like(m)
                for q, c in H.get((v, d), []):
                    if c >= BAR:
                        keep |= q
                miss = (v, d) not in H
                for a in np.flatnonzero(m):
                    R.append(({"fresh": 0, "copy": 1, "ours": 2}[s], v, d, g.flat[a], w.flat[a], keep.flat[a] or miss, miss))
    R = np.array(R, float)
    sm, y, k = R[:, 0], R[:, 4] > 0, R[:, 5] > 0
    ctl = np.zeros(len(R), bool)
    for q in (0, 1, 2):
        j = np.flatnonzero(sm == q)
        ctl[j[np.argsort(-R[j, 3], kind="stable")[: int(k[j].sum())]]] = True
    val = lambda a: y[a].sum() - .5 * (~y[a]).sum()
    show = lambda a: f"{a.sum():5d} ({y[a].sum():4d}, {100 * y[a].mean() if a.any() else 0:3.0f}%) score {val(a):7.1f}"
    say(f"boxes without GEFS inputs (left as they are): {int(R[:, 6].sum())}")
    for n, a in (("fresh 2021-24", sm == 0), ("copy 2024-25", sm == 1), ("OUR OWN MAPS", sm == 2), ("  2025-26", (sm == 2) & (R[:, 1] < 20260901)), ("  fall 2026", (sm == 2) & (R[:, 1] > 20260901)), ("  Day 1", (sm == 2) & (R[:, 2] == 1)), ("  Day 2", (sm == 2) & (R[:, 2] == 2)), ("older together", sm < 2)):
        say(f"{n:15s} now {show(a)} | rule {show(a & k)} | control {show(a & ctl)} | right kept {y[a & k].sum() / max(y[a].sum(), 1):.0%}")
    a = sm < 2
    wk = np.unique([dt.date(int(v) // 10000, int(v) // 100 % 100, int(v) % 100).toordinal() // 7 for v in R[a, 1]], return_inverse=True)[1]
    c = np.where(y, 1, -.5)[a]
    b0, b1, b2 = (np.bincount(wk, c * t[a]) for t in (np.ones(len(R)), k, ctl))
    K = np.random.default_rng(0).integers(0, len(b0), (4000, len(b0)))
    say(f"older maps, whole weeks drawn: rule above now in {np.mean(b1[K].sum(1) > b0[K].sum(1)):.0%}, above the control in {np.mean(b1[K].sum(1) > b2[K].sum(1)):.0%}")
    kept = {}
    for r, t in zip(R, k):
        kept.setdefault((int(r[0]), int(r[1]), int(r[2])), []).append(t)
    n = {s: [0, 0, 0] for s in ("fresh", "copy", "ours")}
    for (s, v, d), (g, m, w) in G.items():
        q = np.zeros_like(m)
        if m.any():
            q.flat[np.flatnonzero(m)] = kept[{"fresh": 0, "copy": 1, "ours": 2}[s], v, d]
        for z in areas(w & REG):
            b = ndi.binary_dilation(z, N8, 2)
            n[s][0] += 1
            n[s][1] += (m & b).any()
            n[s][2] += (q & b).any()
    say("PP Moderate areas of 3+ boxes: " + "; ".join(f"{s} {a}, touched now {b}, with the rule {c}" for s, (a, b, c) in n.items()))
    say("\nour own maps, days with 5 or more Moderate boxes: boxes (right) -> kept (right)")
    for v, d in sorted({(int(r[1]), int(r[2])) for r in R[sm == 2]}):
        j = (sm == 2) & (R[:, 1] == v) & (R[:, 2] == d)
        if j.sum() >= 5:
            say(f"    {v} Day {d}: {j.sum()} ({y[j].sum()}) -> {(j & k).sum()} ({y[j & k].sum()}); storms {', '.join(f'{c:.0%}' for _, c in H.get((v, d), [])) or 'none'}")


if __name__ == "__main__":
    main()
