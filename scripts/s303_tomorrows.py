"""Section 303: the chance of a PP Moderate given the rain of a day, learned from 2007 to June 2025, and used on every member of an ensemble (VALIDATION.md 303, plan committed first).
    V2A_TAG=2run python -m scripts.s303_tomorrows obs | fit | before | counts | members [part of]          (score: scripts/s303_score.py)
obs: Stage IV rain averaged to 0.25 degree -> box inputs, 2007 to 2026-12-17.  fit: the converter.  members: box inputs and chances of the WeatherNext 2 members."""
import datetime as dt
import os
import pickle
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s303_wn2_pull import LAT, LON, OUT as WN, mask

PR, D = C.PROCESSED, C.PROCESSED / "s303"
L = grid.land_mask()
IY, IX = np.where(L)
FY, FX = np.round((grid.LAT2D[:, 0] - 24) * 4).astype(int), np.round((grid.LON2D[0] + 125) * 4).astype(int)      # box centres on the 0.25-degree grid
M4, EAST = mask(), LON >= -105
LASTFIT, LAST = 20250630, 20261217
BIN = np.linspace(0, 25, 501)                                          # square root of mm, .05 apart
RAIN = ["m24", "a24", "m6", "m24_1", "m24_2", "m6_1", "m6_2", "r24", "r24_1", "r24_2", "r6", "r6_1", "r6_2"]
REST = ["g3", "d30", "lat", "lon", "pop", "urb", "relief", "month"]
_w = {s: np.maximum(ndi.gaussian_filter(L.astype(float), s, mode="constant"), .02) for s in (1, 2)}
day = lambda v: dt.datetime.strptime(str(v), "%Y%m%d").date()
vd = lambda v, k: int(f"{day(v) + dt.timedelta(k):%Y%m%d}")
warm = lambda v: 6 <= v // 100 % 100 <= 9


def _index():
    """0.25-degree point of every Stage IV pixel."""
    from ero import stage4
    with np.load(stage4.GEO_PATH) as z:
        i, j = np.round((z["lat"] - 24) * 4).astype(int), np.round((np.where(z["lon"] > 180, z["lon"] - 360, z["lon"]) + 125) * 4).astype(int)
    k = np.where((i >= 0) & (i < len(LAT)) & (j >= 0) & (j < len(LON)), i * len(LON) + j, -1)
    return k.ravel()


def quarter(v, k):
    ok = (k >= 0) & np.isfinite(v.ravel())
    n = len(LAT) * len(LON)
    c = np.bincount(k[ok], minlength=n)
    return np.where(c > 0, np.bincount(k[ok], v.ravel()[ok], n) / np.maximum(c, 1), np.nan).reshape(len(LAT), len(LON))


def rare():
    """Local 5-year rain (24 h, 6 h) averaged to 0.25 degree, largest of the box."""
    from ero import stage4
    k, z = _index(), np.load(stage4.ARI_PATH)
    o = []
    for n in ("q24", "q6"):
        a = quarter(z[n].astype(float), k)
        a = np.where(np.isfinite(a), a, np.nanmedian(a))
        o.append(np.maximum(np.nan_to_num(ndi.maximum_filter(np.nan_to_num(a), 3)[FY][:, FX], nan=0), 10.))
    return o


def boxes(x24, x6, A):
    """Box inputs (land boxes x RAIN) from two 0.25-degree maps in mm."""
    x24, x6 = np.nan_to_num(x24), np.nan_to_num(x6)
    b = lambda f, x: f(x, 3, mode="nearest")[FY][:, FX]
    m, a, s = b(ndi.maximum_filter, x24), b(ndi.uniform_filter, x24), b(ndi.maximum_filter, x6)
    sm = lambda g, q: ndi.gaussian_filter(np.where(L, g, 0), q, mode="constant") / _w[q]
    m_, a_, s_, r, t = np.log1p(m), np.log1p(a), np.log1p(s), m / A[0], s / A[1]
    return np.stack([m_, a_, s_, sm(m_, 1), sm(m_, 2), sm(s_, 1), sm(s_, 2), r, sm(r, 1), sm(r, 2), t, sm(t, 1), sm(t, 2)], -1)[L].astype(np.float32), m[L]


def hist(x24, x6):
    """Counts of the square-root rain, [west/east, 24 h / 6 h, bin]."""
    return np.stack([np.stack([np.histogram(np.sqrt(np.clip(x[..., M4 & (EAST[None] == e)], 0, None)), BIN)[0] for x in (x24, x6)]) for e in (False, True)])


def _obs(V):
    from ero import stage4
    k, A, o = _index(), rare(), []
    for v in V:
        x = stage4.load_day(day(v))
        if x is None:
            continue
        q24, q6 = quarter(x[0], k), quarter(x[1], k)
        if np.isfinite(q24[M4]).mean() < .8:
            continue
        F, m = boxes(q24, q6, A)
        w = np.flatnonzero(m >= 10)
        o.append((v, w.astype(np.int16), F[w], hist(np.nan_to_num(q24), np.nan_to_num(q6)).astype(np.int32) if v >= 20250702 else None))
    return o


def truth():
    """PP v5.6 by day, kept in a file (made once from full_truth)."""
    f = D / "truth.pkl"
    if not f.exists():
        from scripts.s253_ne_moderates import full_truth
        D.mkdir(exist_ok=True)
        pickle.dump({int(v): np.asarray(c, np.uint8) for v, c in full_truth().items()}, open(f, "wb"))
    return pickle.load(open(f, "rb"))


def obs():
    from concurrent.futures import ProcessPoolExecutor
    P = truth()
    V = [v for v in sorted(P) if 20070101 <= v <= LAST]
    D.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        R = [r for q in ex.map(_obs, [V[i:i + 60] for i in range(0, len(V), 60)]) for r in q]
    v = np.concatenate([np.full(len(r[1]), r[0]) for r in R])
    i = np.concatenate([r[1] for r in R])
    pp = np.concatenate([P[r[0]][L][r[1]] for r in R]).astype(np.uint8)
    np.savez(D / "obs.npz", v=v, i=i, X=np.concatenate([r[2] for r in R]), pp=pp, days=np.array([r[0] for r in R]))
    pickle.dump({r[0]: r[3] for r in R if r[3] is not None}, open(D / "obs_hist.pkl", "wb"))
    n = sum(int((P[r[0]][L] >= 3).sum()) for r in R)
    print(len(R), "days of", len(V), "rows", len(v), "PP Moderate boxes", n, "in rows", int((pp >= 3).sum()))


def rest(v, i, lag):
    """Inputs that do not come from the day's rain (REST) for rows (valid, box): what fell up to `lag` days before."""
    from scripts.s268_ceiling import ground, place
    u, k = np.unique(v, return_inverse=True)
    g, p = ground(u, lag), place()
    f = lambda q: np.log1p(np.maximum(np.nan_to_num(q[k, i]), 0))
    return np.stack([f(g["h3"]), f(g["d30"]), *(p[n][i] for n in REST[2:7]), u[k] // 100 % 100], 1).astype(np.float32)


def fit():
    import lightgbm as lgb
    z = np.load(D / "obs.npz")
    v, i, X, pp = (z[k] for k in ("v", "i", "X", "pp"))
    X = np.concatenate([X, rest(v, i, 2)], 1)
    S = np.array([warm(int(q)) for q in np.unique(v)])[np.unique(v, return_inverse=True)[1]]
    for lev in (3, 2):
        for s in (True, False):
            k = np.flatnonzero((S == s) & (v <= LASTFIT))
            y = pp[k] >= lev
            q = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=500, lambda_l2=20, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, num_threads=8, verbose=-1, seed=0)
            m = lgb.train(q, lgb.Dataset(X[k], y.astype(float), feature_name=RAIN + REST), 300)
            m.save_model(str(D / f"conv_{lev}_{'w' if s else 'c'}.txt"))
            t = np.flatnonzero((S == s) & (v > LASTFIT))
            p = m.predict(X[t], num_threads=8)
            print(f"PP level {lev} {'Jun-Sep' if s else 'Oct-May'}: {len(k)} rows to June 2025, {y.mean():.2%}; test days: mean chance {p.mean():.2%}, seen {(pp[t] >= lev).mean():.2%}", flush=True)
            np.savez(D / f"known_{lev}_{'w' if s else 'c'}.npz", v=v[t], i=i[t], p=p.astype(np.float32))


def before():
    """REST that changes from day to day (rain of the 3 and 30 days before the run) for all test days and leads, once."""
    from scripts.s268_ceiling import ground
    V = np.array([v for v in (vd(20250702, k) for k in range(700)) if v <= LAST])
    f = lambda x: np.log1p(np.maximum(np.nan_to_num(x), 0)).astype(np.float32)
    np.savez(D / "before.npz", v=V, x=np.stack([np.stack([f(g["h3"]), f(g["d30"])], -1) for g in (ground(V, d + 1) for d in range(1, 6))]))


def _rest_all():
    from scripts.s268_ceiling import place
    with np.load(D / "before.npz") as z:
        V, x = z["v"], z["x"]
    p = place()
    s = np.stack([p[n] for n in REST[2:7]], -1).astype(np.float32)
    return lambda v, d: np.concatenate([x[d - 1, np.searchsorted(V, v)], s, np.full((len(s), 1), v // 100 % 100, np.float32)], 1)


def _rain(n):
    """Members of the run for night n: 24-h rain and largest 6-h rain, mm, [lead, member, lat, lon]."""
    with np.load(WN / f"{n}.npz") as z:
        x = (z["r"].astype(np.float32) / 12) ** 2
    x = x.reshape(x.shape[0], 5, 4, *x.shape[2:])
    return x.sum(2).swapaxes(0, 1), x.max(2).swapaxes(0, 1)


def _hist(N):
    o = {}
    for n in N:
        a, b = _rain(n)
        o.update({(vd(n, d), d + 1): hist(a[d], b[d]).astype(np.int32) for d in range(5)})
    return o


def nights():
    return sorted(int(p.stem) for p in WN.glob("2*.npz") if len(p.stem) == 8)


def counts():
    """Counts of the member rain per day and lead (new nights only are added)."""
    from concurrent.futures import ProcessPoolExecutor
    f = D / "mem_hist.pkl"
    H = pickle.load(open(f, "rb")) if f.exists() else {}
    N = [n for n in nights() if (n, 1) not in H]
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(_hist, [N[i::20] for i in range(20)]):
            H.update(r)
    pickle.dump(H, open(f, "wb"))
    print(len(nights()), "nights,", len(H), "day-leads")


def rank_map(v, d, H, O):
    """Tables member rain -> observed rain by rank (west/east, 24 h / 6 h): same season and lead, the scored month and its neighbours left out."""
    m = lambda q: q // 10000 * 12 + q // 100 % 100
    K = [q for (q, e) in H if e == d and q in O and warm(q) == warm(v) and abs(m(q) - m(v)) > 1]
    h, o = sum(H[q, d].astype(np.int64) for q in K), sum(O[q].astype(np.int64) for q in K)
    c = lambda x: np.concatenate([np.zeros((2, 2, 1)), np.cumsum(x, -1) / x.sum(-1, keepdims=True)], -1)
    ch, co, T = c(h), c(o), np.zeros((2, 2, len(BIN)))
    for e in range(2):
        for k in range(2):
            u, i = np.unique(co[e, k], return_index=True)
            T[e, k] = np.interp(ch[e, k], u, BIN[i])
    return T


def _members(N):
    G = _rest_all()
    import lightgbm as lgb
    H, O, A = pickle.load(open(D / "mem_hist.pkl", "rb")), {k: q for k, q in pickle.load(open(D / "obs_hist.pkl", "rb")).items() if q is not None}, rare()
    B = {(l, s): lgb.Booster(model_file=str(D / f"conv_{l}_{s}.txt")) for l in (2, 3) for s in "wc"}
    T, out = {}, {}
    n2 = lambda x: ndi.maximum_filter(x, 5)
    for n in N:
        X24, X6 = _rain(n)
        f = PR / "ffg" / f"ffg_{vd(n, -1)}.npz"
        F6 = np.load(f)["ffg6"].astype(float)[L] if f.exists() else np.full(L.sum(), np.nan)
        for d in range(5):
            v = vd(n, d)
            if v > LAST:
                continue
            k = (v // 100, d)
            if k not in T:
                T[k] = rank_map(v, d + 1, H, O)
            se, P3, P2, P3n = "w" if warm(v) else "c", np.zeros(L.sum()), np.zeros(L.sum()), np.zeros(L.sum())
            S, rst = {q: np.zeros(L.sum()) for q in ("raw", "mean", "ffg", "in1", "in2", "in3")}, G(v, d + 1)
            M = len(X24[d])
            for m in range(M):
                q = [np.where(EAST[None], *(np.interp(np.sqrt(x), BIN, T[k][e, j]) for e in (1, 0))) ** 2 for j, x in ((0, X24[d, m]), (1, X6[d, m]))]
                f_, b = boxes(*q, A)
                w = np.flatnonzero(b >= 10)
                S["raw"] += ndi.maximum_filter(X24[d, m], 3)[FY][:, FX][L]
                S["mean"] += b
                S["ffg"] += np.expm1(f_[:, 2]) > F6
                for j, t in ((1, 25.4), (2, 50.8), (3, 76.2)):
                    S[f"in{j}"] += b >= t
                if len(w):
                    Z = np.concatenate([f_[w], rst[w]], 1)
                    g = np.zeros(L.shape)
                    p = B[3, se].predict(Z, num_threads=1)
                    g[IY[w], IX[w]] = p
                    P3[w] += p
                    P3n += n2(g)[L]
                    P2[w] += B[2, se].predict(Z, num_threads=1)
            if not np.isfinite(F6).any():
                S["ffg"][:] = np.nan
            out[v, d + 1] = np.stack([P3 / M, P2 / M, P3n / M, *(S[q] / M for q in S)]).astype(np.float32)
    return out


COLS = ["E3", "E2", "E3n", "raw", "mean", "ffg", "in1", "in2", "in3"]


def members(part="0", of="1"):
    """Chances from the members, for one part of the nights (run the parts next to each other)."""
    from concurrent.futures import ProcessPoolExecutor
    done = {}
    for p in D.glob("mem_[0-9]*.pkl"):
        done.update(pickle.load(open(p, "rb")))
    H = pickle.load(open(D / "mem_hist.pkl", "rb"))
    N = [n for n in nights() if (n, 1) not in done and (n, 1) in H][int(part)::int(of)]
    out = {}
    with ProcessPoolExecutor(5) as ex:
        J = [N[i::15] for i in range(15)]
        for r in ex.map(_members, J):
            out.update(r)
    pickle.dump(out, open(D / f"mem_{len(list(D.glob('mem_[0-9]*.pkl')))}{part}.pkl", "wb"))
    print(len(N), "nights,", len(out), "day-leads")


if __name__ == "__main__":
    {"obs": obs, "fit": fit, "before": before, "counts": counts, "members": members}[sys.argv[1]](*sys.argv[2:])
