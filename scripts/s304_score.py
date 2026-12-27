"""Section 304: is the rain of WeatherNext 3 better placed than what we have? 150 sample nights, Days 1-3 (VALIDATION.md 304, plan committed first).
    V2A_TAG=2run python -m scripts.s304_score inputs | score          -> data/processed/s304/inputs.pkl, output/s304_score.txt
Every source draws as many boxes as were seen, so only the placement counts. inputs needs s304_wn3_pull; score also needs the members and other rain of 303."""
import os
import pickle
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s303_tomorrows import COLS, D, L, day, truth, vd, warm

WN3, OUT = C.PROCESSED / "wn3", C.PROCESSED / "s304"
FY, FX = np.round((grid.LAT2D[:, 0] - 24) * 10).astype(int), np.round((grid.LON2D[0] + 125) * 10).astype(int)       # box centres on the 0.1-degree grid


def _one(p):
    """{(valid, lead): [24-h mean mm, largest hourly 90th percentile mm, 1-h FFG, 6-h FFG]} of one night, land boxes."""
    n = int(p.stem)
    with np.load(p) as z:
        r = (z["r"].astype(np.float32) / 100) ** 2
    f = C.PROCESSED / "ffg" / f"ffg_{vd(n, -1)}.npz"
    with np.load(f) as z:
        g1, g6 = z["ffg1"].astype(float)[L], z["ffg6"].astype(float)[L]
    o, big = {}, lambda x: ndi.maximum_filter(ndi.uniform_filter(x, 3, mode="nearest"), 3, mode="nearest")[FY][:, FX][L]            # 3 x 3 averages centred up to 0.1 degree from the box centre: stays inside the box
    for d in range(3):
        o[vd(n, d), d + 1] = np.stack([big(3 * r[0, d].sum(0)), np.max([big(x) for x in r[1, d]], 0), g1, g6]).astype(np.float32)
    return o


def inputs():
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(exist_ok=True)
    P = sorted(p for p in WN3.glob("2*.npz") if "part" not in p.name)
    o = {}
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(_one, P, chunksize=4):
            o.update(r)
    pickle.dump(o, open(OUT / "inputs.pkl", "wb"))
    print(len(P), "nights,", len(o), "day-leads")


def sources():
    """All signals on the same day-leads, and the truths."""
    A, O, X = pickle.load(open(OUT / "inputs.pkl", "rb")), pickle.load(open(D / "other_rain.pkl", "rb")), {}
    for p in sorted(D.glob("mem_[0-9]*.pkl")):
        X.update(pickle.load(open(p, "rb")))
    z, P = np.load(D / "obs.npz"), truth()
    days = set(z["days"].tolist())
    K = [k for k in sorted(A) if k in X and k[0] in days and k[0] in P and all((*k, s) in O for s in ("GEFS", "AIGEFS", "AIFS-ENS"))]
    ob, v_, i_, m_ = {}, z["v"], z["i"], np.expm1(z["X"][:, 0])
    for v in {k[0] for k in K}:
        g, q = np.zeros(L.sum(), np.float32), v_ == v
        g[i_[q]] = m_[q]
        ob[v] = g
    a, x = np.stack([A[k] for k in K], 1), np.stack([X[k] for k in K], 1)
    w2 = lambda n: x[COLS.index(n)]
    lg, g1, g6 = lambda q: np.log(np.maximum(q, 1e-3)), a[2], a[3]
    R = {}
    for j, t in enumerate((1, 2, 3)):
        s = {"WN3 mean": a[0], "WN2 mean": w2("mean"), "WN2 share": w2(f"in{t}") + 1e-4 * w2("mean")}
        for n in ("GEFS", "AIGEFS"):
            y = np.stack([O[(*k, n)] for k in K], 1)
            s[f"{n} mean"], s[f"{n} share"] = y[0], y[t] + 1e-4 * y[0]
        s["AIFS-ENS odds"] = np.stack([O[(*k, "AIFS-ENS")][t] for k in K])
        R[t] = s
    F = {"WN3 both": (lg(a[1] / g1) + lg(a[0] / g6)) / 2, "WN3 peak hour": lg(a[1] / g1), "WN3 day": lg(a[0] / g6),
         "WN2 share over FFG": w2("ffg") + 1e-4 * w2("mean") / g6, "WN2 day": lg(w2("mean") / g6)}
    F = {n: np.where(np.isfinite(f), f, -99) for n, f in F.items()}
    return K, R, F, np.stack([ob[k[0]] for k in K]), np.stack([P[k[0]][L] for k in K])


def table(K, S, Y, say, name, new, old):
    """Threat scores with as many boxes as seen (by season and lead), and how often `new` beats the best of `old` in resamples of whole weeks."""
    se, le = np.array([warm(v) for v, _ in K]), np.array([d for _, d in K])
    early = np.array([20260101 <= v <= 20260630 for v, _ in K])
    wk = np.array([day(v).toordinal() // 7 for v, _ in K])
    E = {}
    for n, f in S.items():
        c = np.zeros((len(K), 2))
        for w in (False, True):
            for d in (1, 2, 3):
                k = np.flatnonzero((se == w) & (le == d))
                y = Y[k]
                if y.sum():
                    m = f[k] >= np.sort(f[k].ravel())[::-1][y.sum() - 1]
                    c[k] = np.stack([(m & y).sum(1), (m | y).sum(1)], 1)
        E[n] = c
    t = lambda q: q[..., 0] / np.maximum(q[..., 1], 1)
    say(f"\n{name}")
    for h, k in (("all", se | ~se), ("Oct-May", ~se), ("Jun-Sep", se), ("all without Jan-Jun 2026", ~early), ("Oct-May without Jan-Jun 2026", ~se & ~early), ("Jun-Sep without Jan-Jun 2026", se & ~early), *((f"Day {d}", le == d) for d in (1, 2, 3))):
        u, i = np.unique(wk[k], return_inverse=True)
        r = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000).astype(float)
        T = {n: t(c[k].sum(0)) for n, c in E.items()}
        b = max(old, key=T.get)
        B = {n: r @ np.stack([np.bincount(i, E[n][k][:, j], len(u)) for j in (0, 1)], 1) for n in (new, b)}
        say(f"  {h} ({k.sum()} maps, {int(Y[k].sum())} boxes): " + ", ".join(f"{n} {x:.3f}" for n, x in T.items()) + f"  | {new} above {b} in {(t(B[new]) > t(B[b])).mean():.0%}")


def score():
    out = []
    def say(s):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s304_score.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    K, R, F, ob, P = sources()
    say(f"{len(K)} day-leads, {len({v for v, _ in K})} days")
    for t in (1, 2, 3):
        table(K, R[t], ob >= 25.4 * t, say, f"Question 1: {t} in in 24 h", "WN3 mean", [n for n in R[t] if n != "WN3 mean"])
    for c, n in ((3, "PP Moderate or higher"), (2, "PP Slight or higher")):
        table(K, F, P >= c, say, f"Question 2: {n}", "WN3 both", ["WN2 share over FFG", "WN2 day"])


if __name__ == "__main__":
    {"inputs": inputs, "score": score}[sys.argv[1]]()
