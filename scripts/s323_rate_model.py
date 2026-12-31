"""Section 323: the 6-hour rain rate of East cool-season storms from the ingredients (VALIDATION.md 323, plan committed first).
    V2A_TAG=2run python -m scripts.s323_rate_model          -> output/s323.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from ero import config as C, grid
from scripts.s251_west_coast import INGR, RAIN
from scripts.s268_ceiling import IX, IY
from scripts.s306_storms import L, N8, REG, yr
from scripts.s322_steady_rain import LAST, MONTHS, PR, areas, day, num

D = PR / "s323"
WX = [7 + n for n, k in enumerate(INGR) if not k.startswith("wet")]


def rows(d):
    """valid, box, winter, arms {R, M, X}, observed log rate (nan where none) of lead d."""
    z = np.load(PR / "s282" / f"table_{d}.npz")
    v, i, X = z["v"], z["i"], z["X"]
    k = (v >= 20211001) & (v <= LAST) & np.isin(v // 100 % 100, MONTHS) & REG.ravel()[i]
    v, i, X = v[k], i[k], X[k].astype(np.float32)
    r, reg = dict(np.load(PR / "s322" / "rain.npz")), np.flatnonzero(REG.ravel())
    at, pos = {int(t): n for n, t in enumerate(r["v"])}, np.full(L.size, -1)
    pos[reg] = np.arange(len(reg))
    g = r[f"g{d}"][np.array([at[int(t)] for t in v]), :, pos[i]]
    o = np.load(PR / "s324" / "obs6.npz")             # table 268 plus the missing days of 2026 (324 correction)
    ov, q = {int(t): n for n, t in enumerate(o["v"])}, o["q6"]
    back = np.full(L.size, -1)
    back[IY * L.shape[1] + IX] = np.arange(len(IY))
    n = np.array([ov.get(int(t), -1) for t in v])
    y = np.where((n >= 0) & (back[i] >= 0), q[np.maximum(n, 0), back[i]], np.nan).astype(np.float32)
    key = {(int(a), int(b)): c for c, (a, b) in enumerate(zip(v, i))}
    wk = {int(t): num(day(int(t)) - dt.timedelta(7)) for t in np.unique(v)}
    old = np.array([key.get((wk[int(a)], int(b)), -1) for a, b in zip(v, i)])
    W = X[:, WX]
    S = np.where((old >= 0)[:, None], W[np.maximum(old, 0)], np.nan)
    mo = 2 * np.pi * (v // 100 % 100) / 12
    place = np.column_stack([grid.LAT2D.ravel()[i], grid.LON2D.ravel()[i], np.sin(mo), np.cos(mo)])
    base = np.column_stack([X[:, :7], g])
    return v, i, np.array([yr(int(t)) for t in v]), {"R": base, "M": np.column_stack([base, W, place]), "X": np.column_stack([base, S, place])}, y, g


def fit(a):
    import lightgbm as lgb
    A, y, B = a
    k = np.isfinite(y)
    return lgb.train(dict(objective="regression", learning_rate=.05, num_leaves=15, min_data_in_leaf=500, lambda_l2=50, feature_fraction=.5, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=2, verbose=-1, seed=1),
                     lgb.Dataset(A[k], y[k]), 200).predict(B)


def main():
    from scripts.s253_ne_moderates import full_truth
    from scripts.s279_east_options import samples
    D.mkdir(exist_ok=True)
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s323.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P, T, jobs = full_truth(), {}, []
    for d in (1, 2, 3):
        v, i, s, A, y, g = rows(d)
        T[d] = dict(v=v, i=i, s=s, y=y, g=g, p={k: np.full(len(v), np.nan) for k in A})
        jobs += [((d, k, w), (a[s != w], y[s != w], a[s == w])) for k, a in A.items() for w in np.unique(s)]
    with ProcessPoolExecutor(5) as ex:
        for (d, k, w), p in zip([j[0] for j in jobs], ex.map(fit, [j[1] for j in jobs])):
            T[d]["p"][k][T[d]["s"] == w] = p
    inch = lambda x: np.expm1(x) / 25.4
    say("A. storm days (25+ East boxes with 1.25 in in the GEFS mean): rank correlation of forecast and observed 6-hour rate")
    cuts, F, SD = {}, {}, {}
    for d, t in T.items():
        S = []
        e = np.flatnonzero(np.diff(t["v"], prepend=-1, append=-1))
        for a, b in zip(e[:-1], e[1:]):
            v, m = int(t["v"][a]), t["g"][a:b, 0] >= 1.25
            f = np.full((3, L.size), np.nan)
            f[0, t["i"][a:b]], f[1, t["i"][a:b]], f[2, t["i"][a:b]] = t["g"][a:b, 0], inch(t["p"]["M"][a:b]), t["g"][a:b, 0]
            F[d, v] = f.reshape(3, *L.shape)
            if m.sum() < 25 or v not in P:
                continue
            q = np.zeros(L.size, bool)
            q[t["i"][a:b][m]] = True
            pp = ((P[v] >= 3) & ndi.binary_dilation(q.reshape(L.shape), N8) & REG).sum() >= 4
            S.append((v, inch(t["y"][a:b][m]).mean(), t["g"][a:b, 1][m].mean(), *(inch(t["p"][k][a:b][m]).mean() for k in "RMX"), pp, t["g"][a:b, 0][m].mean()))
        S = SD[d] = np.array(S, float)
        cuts[d] = np.quantile(S[:, 4], .18)
        k = np.isfinite(S[:, 1])
        c = lambda j: spearmanr(S[k, j], S[k, 1])[0]
        lo = S[:, 4] < cuts[d]
        say(f"  Day {d}: {k.sum()} days with observed rate: GEFS own rate {c(2):.2f}, R {c(3):.2f}, M {c(4):.2f}, X {c(5):.2f}; 24-h rain {c(7):.2f} | PP Moderate: M's rate low {S[lo, 6].sum():.0f} of {lo.sum()} ({S[lo, 6].mean():.0%}), rest {S[~lo, 6].sum():.0f} of {(~lo).sum()} ({S[~lo, 6].mean():.0%})")
    Z = {d: S[np.isfinite(S[:, 1])] for d, S in SD.items() if d > 1}
    def two(pick=None):
        r = np.zeros(4)
        for d, S in Z.items():
            w = np.array([day(int(x)).toordinal() // 7 for x in S[:, 0]])
            s = S if pick is None else S[np.concatenate([np.flatnonzero(w == u) for u in pick if (w == u).any()])]
            r += [spearmanr(s[:, j], s[:, 1])[0] / 2 for j in (2, 3, 4, 5)]
        return r
    wk = np.unique([day(int(x)).toordinal() // 7 for S in Z.values() for x in S[:, 0]])
    rng, c = np.random.default_rng(0), two()
    B = np.array([two(rng.choice(wk, len(wk))) for _ in range(500)])
    more = lambda a, b: (B[:, a] > B[:, b]).mean()
    say(f"  Days 2-3 together: GEFS {c[0]:.2f}, R {c[1]:.2f}, M {c[2]:.2f}, X {c[3]:.2f}; M above GEFS in {more(2, 0):.0%}, above R in {more(2, 1):.0%} of resampled weeks, X above R in {more(3, 1):.0%}")
    say(f"  A {'PASSES' if c[2] - c[0] >= .10 and c[2] - c[1] >= .05 and more(2, 1) >= .8 and c[3] - c[1] < .05 else 'FAILS'}")
    # B: the finished maps, as in 322
    A = []
    for d in (1, 2, 3):
        for n, days in samples(d).items():
            for v, g in days if n != "copy2" else []:
                if v > LAST or (d, v) not in F:
                    continue
                f, g, pp = F[d, v], np.nan_to_num(np.asarray(g, float)), (P[v] >= 3) & REG
                near = ndi.binary_dilation(pp, N8)
                for a in areas((g >= .40 - 1e-6) & REG):
                    w = ndi.binary_dilation(a, N8, iterations=3) & REG & (np.nan_to_num(f[0]) >= 1.25)
                    w = w if w.any() else a
                    rate = np.nanmean(f[1][w]) if np.isfinite(f[1][w]).any() else 9.
                    A.append((d, n == "ours", a.sum(), (a & pp).sum(), (a & near).any(), rate, np.nan_to_num(f[0])[w].mean(), g[a].mean(), cuts[d]))
    A = np.array(A, float)
    lead, own, n, r, ok = A[:, 0], A[:, 1] > 0, A[:, 2], A[:, 3], A[:, 4] > 0
    drop = A[:, 5] < A[:, 8]
    def lowest(x):
        m = np.zeros(len(A), bool)
        for d in (1, 2, 3):
            q = np.flatnonzero(lead == d)
            m[q[np.argsort(x[q], kind="stable")[:drop[q].sum()]]] = True
        return m
    gain = lambda m: (n - r)[m].sum() - r[m].sum()
    def line(t, k, m):
        a, b = k & m, k & ~m
        say(f"  {t:18s} areas {k.sum()}, dropped {a.sum()}: right {ok[a].sum()} ({ok[a].mean() if a.any() else 0:.0%}) against {ok[b].mean() if b.any() else 0:.0%} of those kept; boxes gone: {(n - r)[a].sum():.0f} of {(n - r)[k].sum():.0f} wrong, {r[a].sum():.0f} of {r[k].sum():.0f} right")
    say(f"\nB. Moderate areas of 4+ boxes on finished maps; cutoffs {', '.join(f'Day {d} {c:.2f} in' for d, c in cuts.items())}")
    al = np.ones(len(A), bool)
    line("ALL LEADS", al, drop)
    for d in (1, 2, 3):
        line(f"Day {d}", lead == d, drop)
    line("older maps", ~own, drop)
    line("our own maps", own, drop)
    M = {"24-hour rain": lowest(A[:, 6]), "map probability": lowest(A[:, 7])}
    for k, m in M.items():
        line(k, al, m)
    rand = np.array([gain(lowest(rng.random(len(A)))) for _ in range(2000)])
    say(f"  wrong minus right boxes removed: M's rate {gain(drop):.0f}, " + ", ".join(f"{k} {gain(m):.0f}" for k, m in M.items()) + f", random {rand.mean():.0f} ({np.quantile(rand, .025):.0f} to {np.quantile(rand, .975):.0f})")
    a, b = ok[drop].mean() if drop.any() else 1, ok[~drop].mean()
    w, x = (n - r)[drop].sum() / (n - r).sum(), r[drop].sum() / r.sum()
    say(f"  mark 1 {'met' if a <= b / 2 else 'NOT met'}; mark 2 {'met' if w >= .15 and x <= .05 else 'NOT met'} ({w:.0%} of the wrong, {x:.0%} of the right); mark 3 {'met' if gain(drop) > max(*(gain(m) for m in M.values()), rand.mean()) else 'NOT met'}; mark 4 {'met' if all(gain(drop & (lead == d)) >= 0 for d in (1, 2, 3)) else 'NOT met'}")
    np.savez_compressed(D / "rates.npz", **{f"{k}_{d}": t[k] for d, t in T.items() for k in ("v", "i")}, **{f"M_{d}": t["p"]["M"].astype(np.float32) for d, t in T.items()})


if __name__ == "__main__":
    main()
