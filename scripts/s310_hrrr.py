"""Section 310: HRRR on Day 1 for the East cool-season Moderates (VALIDATION.md 310, plan committed first).
    V2A_TAG=2run python -m scripts.s310_hrrr          -> output/s310.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s307_coverage as S
from scripts.s306_storms import L, N8, REG, yr
from scripts.s309_between import big
from scripts.s309_levels import cut, ix, lgt

WT = np.maximum(ndi.uniform_filter(L.astype(float), 9, mode="constant"), 1e-6)
shift = lambda t, n: int(f"{dt.date(t // 10000, t // 100 % 100, t % 100) + dt.timedelta(n):%Y%m%d}")
run_sum = lambda h, n: np.stack([h[k:k + n].sum(0) for k in range(h.shape[0] - n + 1)]).max(0)


def around(a, peak=None):
    """Features of a 24-h rain field (in): box, 3 x 3, 5 x 5, wide mean, share of the surroundings with 1 and 2 in."""
    a = np.where(L, np.nan_to_num(a), 0)
    return [a, ndi.maximum_filter(a, 3), ndi.uniform_filter(a, 5, mode="constant"), S.gauss(a)] + [ndi.uniform_filter((a >= q).astype(float), 9, mode="constant") / WT for q in (1, 2)]


def hrrr(t):
    p = next((q for q in (S.PR / n / f"hrrr_d1_{t}.npz" for n in ("hrrr", "hrrr_s212", "hrrr_live")) if q.exists()), None)
    if p is None:
        return t, None
    f = []
    with np.load(p) as z:
        for r in (f"{t}00", f"{shift(t, -1)}18"):
            if f"{r}_mean" not in z.files:
                return t, None
            m, x = z[f"{r}_mean"].astype(np.float32) / 25.4, z[f"{r}_max"].astype(np.float32) / 25.4
            if not np.isfinite(m[:, L]).any():
                return t, None
            m, x = np.nan_to_num(m), np.nan_to_num(x)
            f += around(m.sum(0)) + [run_sum(m, 1), run_sum(m, 3), run_sum(m, 6), ndi.maximum_filter(x.max(0), 3), ndi.uniform_filter((x.max(0) >= 1).astype(float), 9, mode="constant") / WT, ndi.uniform_filter((run_sum(m, 3) >= 1).astype(float), 9, mode="constant") / WT]
    return t, np.stack(f)[:, REG].astype(np.float32)


def fold(a):
    X, y, s, t = a
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.where(np.isfinite(X), X, np.nanmedian(X, 0))
    tr, te = s != t, s == t
    q = StandardScaler().fit(X[tr])
    A, B = q.transform(X[tr]), q.transform(X[te])
    l = LogisticRegression(C=.003, max_iter=300, tol=1e-3).fit(A, y[tr]).decision_function(B)
    g = [lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=12, min_data_in_leaf=800, lambda_l2=50, feature_fraction=.4, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=2, verbose=-1, seed=e),
                   lgb.Dataset(A, y[tr].astype(float)), 120).predict(B, raw_score=True) for e in (1, 2, 3)]
    return np.flatnonzero(te), (l + np.mean(g, 0)) / 2


def main():
    from scripts.s253_ne_moderates import full_truth
    from scripts.s279_east_options import samples
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s310.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P = {t: ((g >= 3) & REG).ravel()[ix] for t, g in full_truth().items()}
    r, b = np.load(S.D / "rows_1.npz"), np.load(S.D / "boxes_1.npz")
    T, ri, Z, bp = cut(r["v"]), r["i"], r["Z"], b["p"]
    with np.load(S.PR / "st4_cell_daily.npz") as z:
        sa, Q = {int(x): j for j, x in enumerate(z["dates"])}, z["q"]
    im = set(np.load(S.D / "impacts.npz")["v"].tolist())
    days = [t for t in P if t >= 20211001 and t % 10000 // 100 not in (6, 7, 8, 9) and t in im and t in sa]
    with ProcessPoolExecutor(5) as ex:
        HR = {t: f for t, f in ex.map(hrrr, sorted(set(days) | {shift(t, -7) for t in days}), chunksize=20) if f is not None}
    days = [t for t in days if t in HR and shift(t, -7) in HR]
    pos = np.full(L.size, -1)
    pos[ix] = np.arange(len(ix))
    st = S.static().reshape(4, -1)[:, ix].T
    la, lo = grid.LAT2D.ravel()[ix], grid.LON2D.ravel()[ix]
    G, H, X, K, y, day, box = [], [], [], [], [], [], []
    for n, t in enumerate(days):
        base, zz = np.full((len(ix), 2), -7.), np.full((len(ix), Z.shape[1]), np.nan, np.float32)
        if t in T:
            a, c = T[t]
            q = pos[ri[a:c]]
            base[q], zz[q] = lgt(bp[:, a:c].T.astype(float)), Z[a:c]
        k = np.flatnonzero((base[:, 0] > -7) | (np.maximum(HR[t][1], HR[t][13]) >= 1))
        mo = 2 * np.pi * (t // 100 % 100) / 12
        G.append(np.column_stack([base[k], zz[k], st[k], la[k], lo[k], np.full(len(k), np.sin(mo)), np.full(len(k), np.cos(mo))]).astype(np.float32))
        H.append(HR[t][:, k].T)
        X.append(HR[shift(t, -7)][:, k].T)
        K.append(np.stack(around(Q[sa[t]].reshape(L.shape).astype(float) / 25.4))[:, REG][:, k].T.astype(np.float32))
        y.append(P[t][k]); day.append(np.full(len(k), n)); box.append(k)
    G, H, X, K, y, day, box = (np.concatenate(a) for a in (G, H, X, K, y, day, box))
    sd = np.array([yr(t) for t in days])
    s = sd[day]
    say(f"{len(days)} days {days[0]}-{days[-1]}, {len(y)} rows, PP Moderate {y.mean():.1%}; PP Moderate boxes outside the rows {1 - y.sum() / sum(P[t].sum() for t in days):.0%}")
    F = {"G GEFS": G, "H + HRRR": np.column_stack([G, H]), "X HRRR a week off": np.column_stack([G, X]), "K + known rain": np.column_stack([G, K])}
    M = {n: np.full((len(days), len(ix)), -99.) for n in F}
    p = {n: np.zeros(len(y)) for n in F}
    with ProcessPoolExecutor(4) as ex:
        jobs = [(n, ex.submit(fold, (F[n], y, s, t))) for n in F for t in np.unique(s)]
        for n, j in jobs:
            k, v = j.result()
            p[n][k] = v
    for n in F:
        M[n][day, box] = p[n]
    say("AUC per box: " + ", ".join(f"{n} {S.auc(y, p[n]):.3f}" for n in F))
    def put(m):
        g = np.zeros(L.size, bool)
        g[ix] = m
        return g.reshape(L.shape)
    PA = [big(put(P[t])) for t in days]
    PD = [ndi.binary_dilation(put(P[t]), N8) for t in days]
    storm = [[any((m & ndi.binary_dilation(q, N8)).any() for m, _ in SC.get((t, 1), [])) for q in PA[n]] for SC in [S.chances()] for n, t in enumerate(days)]
    tot = sum(map(len, PA))
    def line(x, goal, js):
        lo, hi = np.quantile(x[x > -90], [.80, .9999])
        for _ in range(12):
            l = (lo + hi) / 2
            n = sum(len(big(put(x[j] >= l))) for j in js)
            lo, hi = (l, hi) if n > goal else (lo, l)
        return l
    def grade(f, js):
        """per day: drawn, right, boxes, boxes right, PP areas, caught, with a GEFS storm (n, caught), without (n, caught)"""
        R = []
        for j in js:
            g = f(j)
            a = big(g)
            u = np.any(a, 0) if a else np.zeros_like(g)
            d = ndi.binary_dilation(u, N8) if a else u
            c = [bool((q & d).any()) for q in PA[j]]
            w = storm[j]
            R.append([len(a), sum((q & PD[j]).any() for q in a), u.sum(), (u & put(P[days[j]])).sum(), len(c), sum(c), sum(w), sum(x and z for x, z in zip(c, w)), len(w) - sum(w), sum(x and not z for x, z in zip(c, w))])
        return np.array(R, float)
    txt = lambda r: f"{r[0]:.0f} areas, {r[1] / max(r[0], 1):.0%} right; boxes {r[2]:.0f}, {r[3] / max(r[2], 1):.0%} right; caught {r[5]:.0f} of {r[4]:.0f} ({r[5] / max(r[4], 1):.0%}); with a GEFS storm {r[7]:.0f} of {r[6]:.0f}, without {r[9]:.0f} of {r[8]:.0f}"
    J, wk, keep = range(len(days)), np.array([dt.date(t // 10000, t // 100 % 100, t % 100).toordinal() // 7 for t in days]), {}
    u, inv = np.unique(wk, return_inverse=True)
    W = np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
    LN = {}
    for nm, f in (("halfway (75% of PP)", .75), ("as WPC (50% of PP)", .5), ("as PP", 1)):
        say(f"\n{nm}: {f * tot:.0f} areas on {len(days)} days")
        for n in F:
            l = LN[n, f] = line(M[n], f * tot, J)
            keep[n, f] = grade(lambda j: put(M[n][j] >= l), J)
            say(f"    {n:18s} {txt(keep[n, f].sum(0))}")
        c = lambda n: np.bincount(inv, keep[n, f][:, 5])[W].sum(1)
        say("    more caught than G in resampled weeks: " + ", ".join(f"{n} {np.mean(c(n) > c('G GEFS')):.0%}" for n in list(F)[1:]))
    say("\nby winter at the halfway number: " + "; ".join(f"{w}: " + ", ".join(f"{n[0]} {keep[n, .75][sd == w][:, 5].sum():.0f}" for n in F) + f" of {keep['G GEFS', .75][sd == w][:, 4].sum():.0f}" for w in np.unique(sd)))
    O = {v: np.nan_to_num(np.asarray(g, float)) for v, g in samples(1)["ours"]}
    js = [j for j, t in enumerate(days) if t in O]
    say(f"\nour own Day 1 maps, {len(js)} days")
    say(f"    {'our map':18s} {txt(grade(lambda j: (O[days[j]] >= .40 - 1e-6) & REG, js).sum(0))}")
    for n in F:
        say(f"    {n:18s} {txt(keep[n, .75][js].sum(0))}")
    np.savez_compressed(S.PR / "s307" / "s310.npz", days=np.array(days), **{f"M{k}": M[n].astype(np.float32) for k, n in enumerate(F)}, lines=np.array([LN[n, .75] for n in F]))


if __name__ == "__main__":
    main()
