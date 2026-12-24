"""Section 251: West Coast cool-season Moderates by area (VALIDATION.md 251).
    python -m scripts.s251_west_coast area     -> data/processed/s251/area.npy (area code per cell)
    python -m scripts.s251_west_coast table    -> data/processed/s251/table.npz (GEFS rain + ingredients, Days 1-5, Oct-May 2007-2026)
    python -m scripts.s251_west_coast long     -> step 1, long record (output/s251_long.txt)
"""
import datetime as dt
import functools
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

D = C.PROCESSED / "s251"
D.mkdir(exist_ok=True)
L, LA, LO = grid.land_mask(), grid.LAT2D, grid.LON2D
AREAS = ["", "LA / San Diego", "Bay Area", "Rest of N California", "Central coast / San Joaquin", "Deserts / Death Valley", "W Oregon / Washington", "E Oregon / Washington"]
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
RAIN = ["mean24", "nb_mean", "nb5_mean", "p50_6", "p100_24", "rmax6", "rmax24"]
INGR = ["pct_mean", "extent", "cape", "pwat", "llj", "mflux", "speed", "ivt", "ivt_nb3", "ivt_dur", "upslope", "wet30", "wet3"]


def area():
    z = np.load(C.PROCESSED / "state_grid.npz")
    st = np.where(z["idx"] < 0, "", z["codes"][z["idx"]])
    a, ca = np.zeros(L.shape, np.uint8), (st == "CA") & L
    des = ca & ((LO >= -116.5) | ((LA >= 35) & (LA <= 37.5) & (LO >= -118)) | ((LA == 34.5) & (LO >= -117.5)))
    so = ca & ~des & (LA <= 34.5)
    bay = ca & (LA >= 37) & (LA <= 38.5) & (LO <= -121.5)
    cen = ca & ~des & ~so & ~bay & (LA < 37)
    ow = np.isin(st, ["OR", "WA"]) & L
    for k, m in ((1, so), (2, bay), (3, ca & ~des & ~so & ~bay & ~cen), (4, cen), (5, des), (6, ow & (LO <= -120.5)), (7, ow & (LO > -120.5))):
        a[m] = k
    np.save(D / "area.npy", a)
    print({AREAS[k]: int((a == k).sum()) for k in range(1, 8)})


@functools.lru_cache(1)
def _wet():
    """Running totals of the daily rain (inches) from the Stage IV cell archive (read only)."""
    z = np.load(C.PROCESSED / "st4_cell_daily.npz")
    ds, q = [int(x) for x in z["dates"]], np.nan_to_num(z["q"].astype(np.float32)) / 25.4
    have = np.isfinite(z["q"][:, L.ravel()]).mean(1) > .5
    d0 = dt.date(2000, 1, 1)
    n = np.array([(dt.datetime.strptime(str(d), "%Y%m%d").date() - d0).days for d in ds])
    full, ok = np.zeros((n.max() + 2, q.shape[1]), np.float32), np.zeros(n.max() + 2, bool)
    full[n], ok[n] = q, have
    return d0, np.cumsum(full, 0, dtype=np.float64), np.cumsum(ok)


def _year(y):
    """Rows of one cool season (Oct y to May y+1)."""
    from scripts.s137_highsep import pct
    from scripts.s142_highmodel import SEV5, SEV5Q
    from scripts.s160_ingredients import ingredients
    from scripts.s168_ivt import ivt_feats
    a = np.load(D / "area.npy")
    idx = np.flatnonzero(a.ravel() > 0)
    d0, cum, okc = _wet()
    out = {d: [] for d in range(1, 6)}
    day, end = dt.date(y, 10, 1), dt.date(y + 1, 5, 31)
    while day <= end:
        v = int(f"{day:%Y%m%d}")
        for d in range(1, 6):
            ini = day - dt.timedelta(d - 1)
            s = int(f"{ini:%Y%m%d}")
            f = (SEV5Q if s < 20200101 else SEV5) / f"{s}.npz"
            if not f.exists():
                continue
            with np.load(f) as z:
                if f"{d}_g5_mean24_in" not in z.files:
                    continue
                g = lambda n: np.nan_to_num(z[f"{d}_g5_{n}"].astype(float))
                m, p6, p100, r6, r24 = g("mean24_in"), g("p50_6"), g("p100_24"), g("rmax6"), g("rmax24")
            G, V = ingredients(s, d), ivt_feats(s, d)
            if G is None or V is None:
                continue
            pm = pct(m, min(d, 4), "g5_mean24_in", v)
            n = (ini - d0).days - 2                   # last day known at a 00Z run (12Z to 12Z days, labelled by their start)
            w3 = w30 = np.full(m.size, np.nan)
            if 31 < n < len(cum) and okc[n] - okc[n - 30] >= 25:
                w3, w30 = cum[n] - cum[n - 3], cum[n] - cum[n - 30]
            ext = ndi.uniform_filter(((pm >= .97) & L).astype(float), 9, mode="constant") * 81
            F = [m, ndi.maximum_filter(m, 3), ndi.maximum_filter(m, 5), p6, p100, r6, r24, pm, ext, G["cape_max"], G["pwat_max"], G["llj_max"], G["mflux_max"], G["mw_speed"],
                 V["ivt_max"], V["ivt_nb3"], V["ivt_dur"], V["upslope_max"], w30, w3]
            X = np.column_stack([np.asarray(x, float).ravel()[idx] for x in F]).astype(np.float32)
            k = X[:, 1] >= .25                        # some rain forecast in the cell or next to it
            if k.any():
                out[d].append((np.full(k.sum(), v, np.int32), idx[k].astype(np.int32), X[k]))
        day += dt.timedelta(1)
    return {d: tuple(np.concatenate([r[j] for r in rs]) for j in range(3)) for d, rs in out.items() if rs}


def table():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        P = list(ex.map(_year, list(range(2007, 2019)) + list(range(2020, 2027)) + [2019]))
    o = {}
    for d in range(1, 6):
        for j, n in enumerate(("v", "i", "X")):
            o[f"{d}_{n}"] = np.concatenate([p[d][j] for p in P if d in p])
        print(d, o[f"{d}_X"].shape, "seasons", sorted({int(v) // 10000 for v in o[f"{d}_v"]}), "nan share", np.isnan(o[f"{d}_X"]).mean(0).round(2).tolist(), flush=True)
    np.savez_compressed(D / "table.npz", **o)


def truth_build(part):
    """PP v5.4 on every scored day -> truth.npz. part = the 2021-10 to 2025-07 days built by the v5-ext recipe."""
    from scripts.s124_pp import pp_backtest
    h, T = np.load(D / "pp_hist54.npz"), {}
    T.update({int(v): c for v, c in zip(h["dates"], h["cat"])})
    z = np.load(part)
    T.update({int(v): c for v, c in zip(z["dates"], z["pp"])})
    n = len(T)
    vs = [v for v in T if v >= 20250702]
    T.update(pp_backtest([v for v in vs if v <= 20260930]))
    ks = sorted(T)
    np.savez_compressed(D / "truth.npz", dates=np.array(ks), cat=np.stack([np.where(T[k] > 4, 0, T[k]).astype(np.uint8) for k in ks]))
    print(n, "days", ks[0], ks[-1])


def load(d):
    """(valid, cell, area, X, y MDT+ near, y MDT+ in the cell, y HIGH near) for lead d."""
    z, t, a = np.load(D / "table.npz"), np.load(D / "truth.npz"), np.load(D / "area.npy").ravel()
    v, i, X = z[f"{d}_v"], z[f"{d}_i"], z[f"{d}_X"]
    j = {int(x): k for k, x in enumerate(t["dates"])}
    m = np.array([int(x) in j for x in np.unique(v)])
    ok = np.isin(v, np.unique(v)[m])
    v, i, X = v[ok], i[ok], X[ok]
    c, r = t["cat"], np.array([j[int(x)] for x in np.unique(v)])
    day = np.searchsorted(np.unique(v), v)
    M3 = np.stack([ndi.maximum_filter(c[k] >= 3, 3) for k in r]).reshape(len(r), -1)
    H = np.stack([ndi.maximum_filter(c[k] >= 4, 3) for k in r]).reshape(len(r), -1)
    C3 = (c[r] >= 3).reshape(len(r), -1)
    return v, i, a[i], X, M3[day, i], C3[day, i], H[day, i]


TR = {n: (lambda x: np.log(np.maximum(x, .02))) for n in ("mean24", "nb_mean", "nb5_mean", "p100_24")}
TR.update({n: (lambda x: np.log1p(np.maximum(x, 0))) for n in ("p50_6", "rmax6", "rmax24", "extent", "wet30", "wet3", "cape", "upslope")})
TR["pct_mean"] = lambda x: -np.log(np.maximum(1 - x, .003))
TR["ivt"] = TR["ivt_nb3"] = lambda x: np.maximum(x, 0) / 250
ALL = RAIN + INGR
SETS = {"G0": (RAIN, False), "G1": (RAIN, True), "G2": (RAIN + INGR, False), "G3": (RAIN + INGR, True)}


def design(X, a, cols, areas):
    """Transformed columns, plus area intercepts and an area slope on the rain when areas is True."""
    Z = [np.nan_to_num(TR.get(n, lambda x: x)(X[:, ALL.index(n)].astype(float)), nan=np.nan) for n in cols]
    if areas:
        r = Z[1]
        for k in range(1, 8):
            Z += [(a == k).astype(float), (a == k) * r]
    return np.column_stack(Z)


class Logit:
    """Ridge logistic on standardised columns; missing values take the training mean."""

    def __init__(self, C_=.05):
        self.C = C_

    def fit(self, Z, y, w=None):
        from sklearn.linear_model import LogisticRegression
        self.m, self.s = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
        self.f = LogisticRegression(C=self.C, max_iter=400).fit(self._z(Z), y, sample_weight=w)
        return self

    def _z(self, Z):
        return np.nan_to_num((Z - self.m) / self.s)

    def lin(self, Z):
        return self.f.decision_function(self._z(Z))


def auc(s, y):
    from scipy.stats import rankdata
    n = y.sum()
    return (rankdata(s)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def long():
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    sea = lambda v: np.where(v // 100 % 100 >= 10, v // 10000, v // 10000 - 1)
    pool = {n: [] for n in SETS}
    Y, V, A_ = [], [], []
    for d in range(1, 6):
        v, i, a, X, y, _, _ = load(d)
        tr, te = v < 20200101, (v >= 20211001) & (v <= 20250531)
        say(f"Day {d}: train rows {tr.sum()}, positives {y[tr].sum()} on {len(np.unique(v[tr & y]))} days | test rows {te.sum()}, positives {y[te].sum()} on {len(np.unique(v[te & y]))} days")
        q = {}
        for n, (cols, ar) in SETS.items():
            Z = design(X, a, cols, ar)
            s = Logit().fit(Z[tr], y[tr]).lin(Z[te])
            q[n] = 1 / (1 + np.exp(-s))
            say(f"   {n}: AUC {auc(s, y[te]):.3f} | Brier {np.mean((q[n] - y[te]) ** 2):.5f} | mean forecast {q[n].mean():.4f}, observed {y[te].mean():.4f} | by area "
                + " ".join(f"{AREAS[k].split(' ')[0]}{k} {auc(s[a[te] == k], y[te][a[te] == k]):.2f}" for k in range(1, 8) if y[te][a[te] == k].sum() > 20))
            if d <= 3:
                pool[n].append(q[n])
        if d <= 3:
            Y.append(y[te]); V.append(v[te]); A_.append(a[te])
    y, v = np.concatenate(Y), np.concatenate(V)
    P = {n: np.concatenate(p) for n, p in pool.items()}
    days = np.unique(v)
    row = [np.flatnonzero(v == x) for x in days]
    say("\nDays 1-3 pooled, 2021-10 to 2025-05")
    for b, c in (("G0", "G1"), ("G2", "G3"), ("G0", "G2"), ("G1", "G3")):
        da, db = auc(P[c], y) - auc(P[b], y), np.mean((P[b] - y) ** 2) - np.mean((P[c] - y) ** 2)
        R = []
        for s in range(2):
            g = np.random.default_rng(s)
            for _ in range(150):
                k = np.concatenate([row[j] for j in g.integers(0, len(days), len(days))])
                R.append((auc(P[c][k], y[k]) - auc(P[b][k], y[k]), np.mean((P[b][k] - y[k]) ** 2) - np.mean((P[c][k] - y[k]) ** 2)))
        lo = np.percentile(np.array(R), [2.5, 97.5], 0)
        w = [auc(P[c][m], y[m]) > auc(P[b][m], y[m]) for x in np.unique(sea(v)) for m in [sea(v) == x] if y[m].sum() > 20]
        say(f"   {c} over {b}: AUC {da:+.3f} ({lo[0, 0]:+.3f} to {lo[1, 0]:+.3f}) | Brier gain {db * 1e5:+.1f}e-5 ({lo[0, 1] * 1e5:+.1f} to {lo[1, 1] * 1e5:+.1f}) | better in {sum(w)} of {len(w)} winters")
    (C.OUTPUT / "s251_long.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    f = {"area": area, "table": table, "truth": truth_build, "long": long}[sys.argv[1]]
    f(*sys.argv[2:])
