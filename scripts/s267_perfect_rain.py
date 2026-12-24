"""Diagnostic (exploratory, no candidate): this fall's maps with perfect rain in place of REFS, through the same last step, and what REFS showed where it flooded.
Perfect rain = MRMS FLASH rain / FFG (largest 1 / 3 / 6-h ratio, FFG in force at the time), 99th percentile in the box: known only afterwards.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s267_perfect_rain      -> output/s267.txt
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s267_perfect_rain alone -> maps drawn from perfect rain and FFG alone, Day 1"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import refs_last as R
from scripts.s200_score import truth
from scripts.s253_ne_moderates import full_truth
from scripts.s263_fall_cases import BOX, CASES

L, E6, RUN = R.L, 1e-6, {1: "d1", 2: "o2", 3: "o3"}
LA, LO = grid.LAT2D, grid.LON2D


def main():
    P, W, out, M, raw = full_truth(), truth()[2], [], {}, {}
    z = np.load(C.PROCESSED / "s264" / "maps_w.npz")                                 # 0 = before the REFS step, A = now, B = REFS on Moderates too (264b)
    for p in (C.PROCESSED / "s220").glob("ffg_2026*.npz"):
        with np.load(p) as q:
            if int(q["n"]) >= 6:
                raw[int(p.stem[-8:])] = np.nan_to_num(q["p99"]) / 100
    for d, run in RUN.items():
        q = np.load(R.PART / f"part_{run}.npz")
        V0 = [int(v) for v in q["V"]]
        V = [v for v in V0 if 20261014 <= v <= 20261217 and v != 20261015 and v in raw and v in P and v in W and f"0_{v}_{d}" in z.files]
        F = np.stack([q["F"][V0.index(v)] for v in V]).astype(float)
        O = np.stack([ndi.uniform_filter(np.clip(raw[v], 0, 2), 3, mode="nearest")[L] for v in V])
        O = np.interp(np.searchsorted(np.sort(O.ravel()), O) / O.size, np.linspace(0, 1, F.size), np.sort(F.ravel()))      # onto the distribution of the REFS odds
        p, wk = np.stack([z[f"0_{v}_{d}"][L] for v in V]).astype(float), np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in V])
        for w in np.unique(wk):
            k = np.abs(wk - w) > 1
            T = {f"{run}_{n}": x for n, x in R.tables(p[k], O[k], [v for v, t in zip(V, k) if t]).items()}
            for i in np.flatnonzero(wk == w):
                g, s = z[f"0_{V[i]}_{d}"].astype(float), np.zeros(L.shape)
                s[L] = O[i]
                a, b = (np.nan_to_num(R.apply(run, g, s, V[i], moderates=x, model=T)).astype(float) for x in (False, True))
                M[V[i], d] = dict(none=g, now=z[f"A_{V[i]}_{d}"].astype(float), refs_mdt=z[f"B_{V[i]}_{d}"].astype(float), perfect=a, perfect_mdt=b)
    tri = lambda a, b: np.array([(a & b).sum(), a.sum(), b.sum()], float)
    csi = lambda q: q[0] / max(q[1] + q[2] - q[0], 1)
    show = {"none": "no REFS", "now": "REFS on Slights (now)", "refs_mdt": "REFS on Moderates too", "perfect": "perfect rain on Slights", "perfect_mdt": "perfect rain, Moderates too"}
    out.append(f"All land, valid 10/14-12/17, {len(M)} maps")
    for d in ("1-3", 1, 2, 3):
        for n, t in show.items():
            K = [k for k in M if d == "1-3" or k[1] == d]
            s = sum(tri(L & (M[k][n] >= .15 - E6), L & (P[k[0]] >= 2)) for k in K)
            m = sum(tri(L & (M[k][n] >= .40 - E6), L & (P[k[0]] >= 3)) for k in K)
            w = sum(tri(L & (M[k][n] >= .15 - E6), L & (W[k[0]] > 0)) for k in K)
            out.append(f"  Day {d} {t:28s} Slight+ {csi(s):.3f} ({s[1]:.0f} boxes, {s[0]:.0f} right, PP {s[2]:.0f}) | warnings {csi(w):.3f} | Moderate {csi(m):.3f} ({m[1]:.0f}, {m[0]:.0f} right)")
    out.append("\nThe eleven cases, Days 1-3")
    for n, t in show.items():
        s, m = np.zeros(3), np.zeros(3)
        for v, c in CASES:
            a, b, e, f = BOX[c]
            q = L & (LA >= a) & (LA <= b) & (LO >= e) & (LO <= f)
            for d in RUN:
                if (v, d) in M:
                    s += tri(q & (M[v, d][n] >= .15 - E6), q & (P[v] >= 2))
                    m += tri(q & (M[v, d][n] >= .40 - E6), q & (P[v] >= 3))
        out.append(f"  {t:28s} Slight+ {csi(s):.3f} ({s[1]:.0f} boxes, {s[0]:.0f} right, {s[1] - s[0]:.0f} false) | Moderate {csi(m):.3f} ({m[1]:.0f}, {m[0]:.0f} right, {m[1] - m[0]:.0f} false)")
    out.append("\nWhat the rain and REFS showed in the PP Slight+ boxes (all fall; within one box)")
    near = lambda x: ndi.maximum_filter(np.where(L, np.nan_to_num(x), 0), 3)
    c = {}
    for d in (1, 2):
        q = np.load(R.PART / f"part_{RUN[d]}.npz")
        V0 = [int(v) for v in q["V"]]
        for v, e in M:
            if e != d:
                continue
            f = np.zeros(L.shape)
            f[L] = q["F"][V0.index(v)]
            t, o, r = L & (P[v] >= 2), near(raw[v]), near(f)
            for nm, k in (("all", t), ("our map below Slight before REFS", t & (M[v, d]["none"] < .15 - E6))):
                x = c.setdefault((d, nm), np.zeros(5))
                x += [k.sum(), (k & (o >= 1)).sum(), (k & (o >= .5)).sum(), (k & (r >= .1)).sum(), (k & (r >= .3)).sum()]
            k = L & (P[v] < 1) & (r >= .3)
            c.setdefault((d, "false alarm"), np.zeros(5))[:2] += [(L & (r >= .3)).sum(), k.sum()]
    for (d, nm), x in c.items():
        out.append(f"  Day {d}, REFS odds of 30% or more: {x[0]:.0f} boxes, {x[1] / x[0]:.0%} where PP has nothing" if nm == "false alarm" else
                   f"  Day {d}, {nm}: {x[0]:.0f} boxes; observed rain over FFG {x[1] / x[0]:.0%}, over half of FFG {x[2] / x[0]:.0%}; REFS odds 10%+ {x[3] / x[0]:.0%}, 30%+ {x[4] / x[0]:.0%}")
    (C.OUTPUT / "s267.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def alone():
    """Day 1 maps from the observed rain / FFG alone, at the size of the truth area; and how often rain over FFG was warned."""
    P, (_, U, W), z, raw = full_truth(), truth(), np.load(C.PROCESSED / "s264" / "maps_w.npz"), {}
    sm = lambda g, s: ndi.gaussian_filter(np.where(L, g, 0), s, mode="constant") / np.maximum(ndi.gaussian_filter(L.astype(float), s, mode="constant"), 1e-6) if s else np.where(L, g, 0)
    csi = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
    for f in (C.PROCESSED / "s220").glob("ffg_2026*.npz"):
        v = int(f.stem[-8:])
        if 20261014 <= v <= 20261217 and v != 20261015 and v in P and v in W and v in U and f"A_{v}_1" in z.files:
            with np.load(f) as q:
                if int(q["n"]) >= 6:
                    raw[v] = np.clip(np.nan_to_num(q["p99"]) / 100, 0, 2)
    V = sorted(raw)
    p, m, w, u = (np.stack([g[v][L] >= t for v in V]) for g, t in ((P, 2), (P, 3), (W, .5), (U, .5)))
    a, o = np.stack([z[f"A_{v}_1"][L] for v in V]) >= .15 - E6, np.stack([raw[v][L] for v in V])
    out = [f"{len(V)} days. Our Day 1 map now: Slight+ {csi(a, p):.3f}, against warnings {csi(a, w):.3f}"]
    for s in (0, 1, 2):
        x = np.stack([sm(raw[v], s)[L] for v in V])
        cut = lambda t: x >= np.sort(x.ravel())[-t.sum()]
        out.append(f"perfect rain and FFG alone, smoothing {s}: Slight+ {csi(cut(p), p):.3f}, Moderate {csi(cut(m), m):.3f}, warnings {csi(cut(w), w):.3f}")
    for lo, hi in ((.5, 1), (1, 1.5), (1.5, 3)):
        k = (o >= lo) & (o < hi)
        out.append(f"rain {lo}-{hi} x FFG in the box: {k.sum()} boxes, warned {w[k].mean():.0%}, warned or UFVS+reports {(w | u)[k].mean():.0%}")
    out.append(f"{w.sum()} warned boxes: rain over FFG {(o[w] >= 1).mean():.0%}, 50-100% {((o[w] >= .5) & (o[w] < 1)).mean():.0%}, less {(o[w] < .5).mean():.0%}")
    (C.OUTPUT / "s267_alone.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    alone() if "alone" in sys.argv else main()
