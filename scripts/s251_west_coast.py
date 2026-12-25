"""Section 251: West Coast cool-season Moderates by area (VALIDATION.md 251).
    python -m scripts.s251_west_coast area     -> data/processed/s251/area.npy (area code per cell)
    python -m scripts.s251_west_coast table    -> data/processed/s251/table.npz (GEFS rain + ingredients, Days 1-5, Oct-May 2007-2026)
    python -m scripts.s251_west_coast long     -> step 1, long record (output/s251_long.txt)
"""
import datetime as dt
import functools
import os
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

D = C.PROCESSED / os.environ.get("S251_DIR", "s251")      # s251c = with the coast boxes (251c)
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
    # 251c: land boxes whose centre is offshore or across the border have no state (Santa Monica, Long Beach, Half Moon Bay ...): nearest area within 1.2 degrees
    i, j = np.nonzero(a)
    for y, x in zip(*np.nonzero(L & (z["idx"] < 0) & (LO <= -114.5) & (a == 0))):
        r = np.hypot(LA[i, j] - LA[y, x], (LO[i, j] - LO[y, x]) * np.cos(np.radians(LA[y, x])))
        if r.min() <= 1.2:
            a[y, x] = a[i[r.argmin()], j[r.argmin()]]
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


def _year(y, span=None, extra=None):
    """Rows of one cool season (Oct y to May y+1), or of span = (first, last) valid date; extra = folder with more rain files."""
    from scripts.s137_highsep import pct
    from scripts.s142_highmodel import SEV5, SEV5Q
    from scripts.s160_ingredients import ingredients
    from scripts.s168_ivt import ivt_feats
    a = np.load(D / "area.npy")
    idx = np.flatnonzero(a.ravel() > 0)
    d0, cum, okc = _wet()
    out = {d: [] for d in range(1, 6)}
    day, end = span or (dt.date(y, 10, 1), dt.date(y + 1, 5, 31))
    while day <= end:
        v = int(f"{day:%Y%m%d}")
        for d in range(1, 6):
            ini = day - dt.timedelta(d - 1)
            s = int(f"{ini:%Y%m%d}")
            f = (SEV5Q if s < 20200101 else SEV5) / f"{s}.npz"
            if extra is not None and not f.exists():
                f = extra / f"{s}.npz"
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


def _pull(d):
    """5-member GEFS rain features of one run, as scripts/build_sev5_inputs.py, in data/processed/s251/sev5."""
    from concurrent.futures import ThreadPoolExecutor
    from ero import gefs
    from scripts import build_sev_inputs as B
    f = D / "sev5" / f"{d:%Y%m%d}.npz"
    if f.exists():
        return f"{d} exists"
    if B._A is None or not len(B._A):
        B._init()
    t0, fh = dt.datetime(d.year, d.month, d.day), list(range(18, 133, 6))
    J = [(m, h) for m in gefs.MEMBERS[:5] for h in fh]
    with ThreadPoolExecutor(20) as ex:
        a = list(ex.map(lambda j: gefs.fetch_fields(t0, j[0], j[1], gefs.MEMBER_FIELDS)["apcp"], J))
    a = np.stack(a).reshape(5, len(fh), *L.shape)
    o = {}
    for k in range(1, 6):
        F = B.ens_stats(B.window(a, fh, k), "g5")
        for n in ("g5_rmax24", "g5_rmax6"):
            F[n + "_n5"] = np.where(np.isnan(F[n]), np.nan, ndi.maximum_filter(np.nan_to_num(F[n], nan=-1), 5, mode="nearest"))
        o.update({f"{k}_{n}": np.asarray(x, np.float32) for n, x in F.items()})
    np.savez_compressed(f, **o)
    return f"{d} ok"


def fallpull(a, b):
    (D / "sev5").mkdir(exist_ok=True)
    d, e = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (a, b))
    while d <= e:
        print(_pull(d), flush=True)
        d += dt.timedelta(1)


def falltable():
    o = _year(2026, (dt.date(2026, 10, 1), dt.date(2026, 12, 19)), D / "sev5")
    np.savez_compressed(D / "table_fall.npz", **{f"{d}_{n}": o[d][j] for d in o for j, n in enumerate(("v", "i", "X"))})
    print({d: (len(o[d][0]), len(np.unique(o[d][0])), int(o[d][0].max())) for d in o})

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
if os.environ.get("S251_NOWET"):       # the long-record model without the recent-rain inputs
    INGR_USED = [n for n in INGR if not n.startswith("wet")]
else:
    INGR_USED = INGR
SETS = {"G0": (RAIN, False), "G1": (RAIN, True), "G2": (RAIN + INGR_USED, False), "G3": (RAIN + INGR_USED, True)}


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


def near(m):
    return ndi.maximum_filter(m, 3)


@functools.lru_cache(2000)
def aifs_in(v, d):
    """AIFS Single 24-h rain (inches) of the run for this map, or None (Days 1-3 only, as live)."""
    if d > 3:
        return None
    s = dt.datetime.strptime(str(v), "%Y%m%d") - dt.timedelta(d - 1)
    f = C.PROCESSED / "v20_inputs_2run" / f"{s:%Y%m%d}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return z[f"{d}_aifs_tot"] / 25.4 if f"{d}_aifs_tot" in z.files else None


def small(x, d, model, live, v):
    """The live size rule for Moderates (.40 to .69) on a changed map x, with the live exceptions: a small area stays when the AIFS has 2 inches in it
    (115l K2), or when it was already a small area on the live map (kept there by the AIFS or the severity rule)."""
    from scripts import impact_overlay as IO
    r = model["rules"]
    n, buf = IO.day_rules(model, d)[1], r["buf_km"]
    cut = np.nan_to_num(IO._small(x, .40, .70, .399, n, buf))
    back = IO.keep_corroborated(cut, x, aifs_in(v, d), r["K"]["q_in"], n, buf)
    lc = np.nan_to_num(IO._small(live, .40, .70, .399, n, buf))
    exempt = (live >= .40 - 1e-6) & (lc < .40 - 1e-6)      # small areas that are on the live map
    return np.where(exempt & (x >= .40 - 1e-6), x, back)


def lines(X, a, v, train, y):
    """Log-odds of the long-record model (G3) trained on the rows in train."""
    Z = design(X, a, *SETS["G3"])
    return Logit().fit(Z[train], y[train]).lin(Z)


def rows2(S, days):
    """Stack rows for our maps: valid, day, cell, area, logit(calibrated), G3, final value, PP MDT+ near, PP MDT+ in the cell."""
    out = []
    lg = lambda p: np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99)))
    for d in days:
        v, i, a, X, y, yc, _ = load(d)
        g = lines(X, a, v, (v < 20250601), y)
        for x in np.unique(v[v >= 20251001]):
            k = f"{x}_{d}"
            if f"cal_{k}" not in S:
                continue
            m = np.flatnonzero(v == x)
            c, f = S[f"cal_{k}"].ravel()[i[m]], S[f"fin_{k}"].ravel()[i[m]]
            out.append(np.column_stack([np.full(len(m), x), np.full(len(m), d), i[m], a[m], lg(c), g[m], f, y[m], yc[m]]))
    return np.concatenate(out)


def stackfit(R, tr):
    Z = np.column_stack([R[:, 4], R[:, 5]] + [(R[:, 1] == d).astype(float) for d in np.unique(R[:, 1])[1:]])
    f = Logit(1.).fit(Z[tr], R[tr, 7] > 0)
    s = f.lin(Z)
    n = 1.3 * R[tr, 8].sum()                      # Moderate cells wanted on the training months
    q = np.sort(s[tr & (R[:, 6] >= .15 - 1e-6)])[::-1]
    return s, q[min(int(round(n)), len(q) - 1)], f


def apply(fin, R, s, bar, d, model, how, v):
    """New map: West Coast Moderates only where s >= bar (D: take away, DU: also add on Slights), then the size rule."""
    x, a = fin.copy().ravel(), np.load(D / "area.npy").ravel()
    P = np.full(x.size, -99.)
    P[R[:, 2].astype(int)] = s
    w, mod = a > 0, (x >= .40 - 1e-6) & (x < .70)
    x[w & mod & (P < bar)] = .399
    if how == "DU":
        x[w & (x >= .15 - 1e-6) & (x < .40 - 1e-6) & (P >= bar)] = .40
    return small(x.reshape(fin.shape), d, model, fin, v)


def events(P, days):
    a = np.load(D / "area.npy") > 0
    act = [v for v in days if ((P[v] >= 3) & a).any()]
    o = [dt.datetime.strptime(str(v), "%Y%m%d").toordinal() for v in act]
    return [list(g) for g in np.split(np.array(act), np.flatnonzero(np.diff(o) > 1) + 1)]


def compare(M, P, say, label):
    """Moderates on the West Coast: false cells, hits, tolerance CSI, events caught, by candidate. M = {name: {(v, d): map}}."""
    a = np.load(D / "area.npy")
    w = a > 0
    ks = sorted(k for k in M["live"] if k[0] in P)
    EV = events(P, sorted({k[0] for k in ks}))
    say(f"\n{label}: {len(ks)} maps, {len(EV)} PP Moderate events on the West Coast")
    res = {}
    for n in M:
        T, mo, hit, area_ = np.zeros(4), {}, {}, np.zeros((8, 2))
        for k in ks:
            f, p = (M[n][k] >= .40 - 1e-6) & w, (P[k[0]] >= 3) & w
            fa = f & ~near(P[k[0]] >= 3)
            T += [f.sum(), fa.sum(), p.sum(), (p & near(f)).sum()]
            mo[k[0] // 100] = mo.get(k[0] // 100, 0) + fa.sum()
            for q in range(1, 8):
                area_[q] += [(f & (a == q)).sum(), (fa & (a == q)).sum()]
            if (f & near(p)).any():
                hit.setdefault(k[0], set()).add(k[1])
        ev = [sorted({(v, d) for v in e for d in hit.get(v, ())}) for e in EV]
        csi = (T[0] - T[1] + T[3]) / max(T[0] + T[2], 1)          # tolerance CSI (symmetric form)
        res[n] = dict(T=T, mo=mo, ev=[bool(x) for x in ev], evd=ev, csi=csi)
        say(f"  {n:5s} Moderate cells {T[0]:.0f}, false {T[1]:.0f} ({T[1] / max(T[0], 1):.0%}) | PP cells {T[2]:.0f}, caught {T[3]:.0f} ({T[3] / max(T[2], 1):.0%}) | skill {csi:.3f} | events caught {sum(map(bool, ev))} of {len(EV)}, map-days {sum(map(len, ev))} | "
            + " ".join(f"{AREAS[q].split()[0]}{q} {area_[q][0]:.0f}/{area_[q][1]:.0f}" for q in range(1, 8) if area_[q][0]))
    return EV, res


def maps2():
    import json
    from scripts import impact_overlay as IO
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    model = json.loads(IO.MODEL.read_text())
    S = {f"{n}_{v}_{d}": g for (v, d), gs in baseline().items() for n, g in zip(("raw", "cal", "fin"), gs)}
    t = np.load(D / "truth.npz")
    P = {int(v): c for v, c in zip(t["dates"], t["cat"])}
    M = {n: {} for n in ("live", "D", "DU")}
    for grp in ((1, 2, 3), (4, 5)):
        R = rows2(S, grp)
        mon, s, bar = R[:, 0] // 100, np.zeros(len(R)), np.zeros(len(R))
        for m in np.unique(mon):
            te = mon == m
            q, b, f = stackfit(R, ~te)
            s[te], bar[te] = q[te], b
        full = stackfit(R, np.ones(len(R), bool))
        say(f"Days {grp}: rows {len(R)}, PP MDT+ cells {R[:, 8].sum():.0f}; weights (standardised) our value {full[2].f.coef_[0][0]:+.2f}, long record {full[2].f.coef_[0][1]:+.2f}; "
            f"AUC ours alone {auc(R[:, 4], R[:, 7] > 0):.3f}, long record alone {auc(R[:, 5], R[:, 7] > 0):.3f}, both, unseen months {auc(s, R[:, 7] > 0):.3f}")
        for v, d in sorted({(int(r[0]), int(r[1])) for r in R[:, :2]}):
            k = (R[:, 0] == v) & (R[:, 1] == d)
            fin = S[f"fin_{v}_{d}"].astype(float)
            M["live"][v, d] = fin
            for h in ("D", "DU"):
                M[h][v, d] = apply(fin, R[k], s[k], bar[k][0], d, model, h, v)
        np.savez(D / f"fit_{grp[0]}.npz", m=full[2].m, s=full[2].s, coef=full[2].f.coef_[0], b=full[2].f.intercept_[0], bar=full[1])
    for lab, g in (("Days 1-5", (1, 2, 3, 4, 5)), ("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        EV, r = compare({n: {k: x for k, x in m.items() if k[1] in g} for n, m in M.items()}, P, say, f"Backtest Oct 2025 - May 2026, {lab}")
        if lab == "Days 1-5":
            for j, e in enumerate(EV):
                a = np.load(D / "area.npy")
                big = max(int(((P[v] >= 3) & (a > 0)).sum()) for v in e)
                say(f"     event {e[0]}-{e[-1]} (largest day {big} cells): " + " | ".join(f"{n} {' '.join(f'{str(v)[4:]}D{d}' for v, d in r[n]['evd'][j]) or 'none'}" for n in M))
            say("     false cells by month: " + " | ".join(f"{n} {dict(r[n]['mo'])}" for n in M))
    (C.OUTPUT / "s251_maps.txt").write_text("\n".join(out) + "\n", encoding="utf-8")

def baseline():
    """{(valid, day): (first guess, calibrated, final)} Oct 2025 - May 2026 with the Days 4-5 Pacific Northwest cut that is live since 2026-12-22."""
    import json
    from scripts import impact_overlay as IO, west_cool as WC
    from scripts.s191_pnw_scale import soils
    S, model = np.load(D / "stages.npz"), json.loads(IO.MODEL.read_text())
    with np.load(WC.SOIL_Q70) as z:
        q70, box = z["q70"].astype(float), z["box"]
    _, _, soil = soils()
    out, miss = {}, 0
    for k in S.files:
        n, v, d = k.split("_")
        v, d = int(v), int(d)
        if n != "fin" or v < 20251001 or v // 100 % 100 not in COOL:
            continue
        raw, cal, fin = (S[f"{m}_{v}_{d}"].astype(float) for m in ("raw", "cal", "fin"))
        if d >= 4:
            if (v, d) in soil:
                fin = np.nan_to_num(WC.pnw(fin, cal, raw, soil[v, d], q70, box, d, model))
            else:
                miss += 1
        out[v, d] = (raw, cal, fin)
    print(f"{len(out)} maps, {miss} Days 4-5 maps without soil (unchanged)")
    return out


def levels():
    from scripts.s200_score import truth
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    B, t, a = baseline(), np.load(D / "truth.npz"), np.load(D / "area.npy").ravel()
    P = {int(v): c.ravel() for v, c in zip(t["dates"], t["cat"])}
    U = truth()[0]
    lg = lambda p: np.log(np.clip(p, .005, .99) / (1 - np.clip(p, .005, .99)))
    GR = {"California": (a >= 1) & (a <= 5), "Oregon / Washington": a >= 6, "West Coast": a > 0}
    for grp in ((1, 2, 3), (4, 5)):
        R = []
        for d in grp:
            v, i, ar, X, _, _, _ = load(d)
            y = {l: np.array([P[int(x)][j] >= l for x, j in zip(v, i)]) for l in (1, 2)}
            g = {l: lines(X, ar, v, v < 20250601, y[l]) for l in (1, 2)}
            for x in np.unique(v[v >= 20251001]):
                if (int(x), d) in B:
                    m = np.flatnonzero(v == x)
                    raw, cal, fin = (q.ravel()[i[m]] for q in B[int(x), d])
                    R.append(np.column_stack([np.full(len(m), x), np.full(len(m), d), i[m], lg(cal), g[1][m], g[2][m], fin, y[1][m], y[2][m]]))
        R = np.concatenate(R)
        ks = sorted({(int(r[0]), int(r[1])) for r in R[:, :2]})
        rows = {k: np.flatnonzero((R[:, 0] == k[0]) & (R[:, 1] == k[1])) for k in ks}
        mon = R[:, 0] // 100
        s, bar = {}, {}
        for l in (1, 2):
            s[l], bar[l] = np.zeros(len(R)), np.zeros(len(R))
            Z = np.column_stack([R[:, 3], R[:, 3 + l]] + [(R[:, 1] == d).astype(float) for d in grp[1:]])
            yl = R[:, 6 + l] > 0
            for m in np.unique(mon):
                te = mon == m
                f = Logit(1.).fit(Z[~te], yl[~te])
                q = f.lin(Z)
                s[l][te] = q[te]
                bar[l][te] = np.sort(q[~te])[::-1][min(int(yl[~te].sum()), (~te).sum() - 1)]
        M = {}
        for k in ks:
            r, x = rows[k], B[k][2].ravel().copy()
            c = R[r, 2].astype(int)
            mod = x[c] >= .40 - 1e-6
            sl = mod | (s[2][r] >= bar[2][r])
            mg = sl | (s[1][r] >= bar[1][r])
            z = x[c]
            z = np.where(sl, np.where(mod, z, np.clip(z, .15, .39)), np.minimum(z, .149))
            z = np.where(mg, np.maximum(z, .05), np.minimum(z, .049))
            x[c] = z
            M[k] = x
        days = np.unique([k[0] for k in ks])
        say(f"\nDays {grp[0]}-{grp[-1]}: {len(ks)} maps, {len(days)} days")
        for l, th, nm in ((2, .15, "Slight or higher"), (1, .05, "Marginal or higher")):
            for gn, gm in GR.items():
                T = np.zeros((len(days), 2, 3))
                for k in ks:
                    j, p = np.searchsorted(days, k[0]), (P[k[0]] >= l) & gm
                    for h, f in enumerate((B[k][2].ravel(), M[k])):
                        f = (f >= th - 1e-6) & gm
                        T[j, h] += [(f & p).sum(), f.sum(), p.sum()]
                csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
                b = T[np.random.default_rng(0).integers(0, len(days), (4000, len(days)))].sum(1)
                lo, hi = np.percentile(csi(b)[:, 1] - csi(b)[:, 0], [2.5, 97.5])
                q = T.sum(0)
                say(f"   {nm:18s} {gn:20s} drawn {q[0, 1]:.0f} -> {q[1, 1]:.0f} (PP {q[0, 2]:.0f}) | right {q[0, 0] / max(q[0, 1], 1):.0%} -> {q[1, 0] / max(q[1, 1], 1):.0%} | caught {q[0, 0] / max(q[0, 2], 1):.0%} -> {q[1, 0] / max(q[1, 2], 1):.0%}"
                    f" | CSI {csi(q)[0]:.3f} -> {csi(q)[1]:.3f} ({lo:+.3f} to {hi:+.3f})")
        for gn, gm in GR.items():
            e = np.zeros(2)
            n = 0
            for k in ks:
                if k[0] in U:
                    u = np.asarray(U[k[0]]).ravel()[gm] > 0
                    e += [((B[k][2].ravel()[gm] - u) ** 2).sum(), ((M[k][gm] - u) ** 2).sum()]
                    n += 1
            say(f"   UFVS Brier error, {gn}: {(e[1] / max(e[0], 1e-9) - 1):+.1%} ({n} maps)")
        np.savez_compressed(D / f"levels_{grp[0]}.npz", **{f"{v}_{d}": x.astype(np.float32) for (v, d), x in M.items()})
    (C.OUTPUT / "s251_levels.txt").write_text("\n".join(out) + "\n", encoding="utf-8")

def fallbase():
    """As baseline() for the fall of 2026, from the site's own maps (first guess, before the area rules, final), and PP {valid: grid}."""
    import json
    from scripts import impact_overlay as IO, west_cool as WC
    from scripts.s191_pnw_scale import soils
    G, z, model = np.load(D / "live_fall.npy", allow_pickle=True).item(), np.load(C.PROCESSED / "s205" / "fall.npz"), json.loads(IO.MODEL.read_text())
    P = {int(k[3:]): np.where(z[k] > 4, 0, z[k]) for k in z.files if k.startswith("PP_")}
    from scripts.pp_west import archive
    P.update({v: c for v, c in archive().items() if v in P})   # PP v5.5 (section 293)
    with np.load(WC.SOIL_Q70) as q:
        q70, box = q["q70"].astype(float), q["box"]
    soil, out, miss = soils()[2], {}, 0
    for (i, d), r in G.items():
        v = int(f"{dt.datetime.strptime(i, '%Y%m%d') + dt.timedelta(d - 1):%Y%m%d}")
        if v not in P or r.get("fg_imp") is None or r.get("fg_imp_pre") is None:
            continue
        raw, cal, fin = (np.nan_to_num(r[n]).astype(float) for n in ("fg", "fg_imp_pre", "fg_imp"))
        if d >= 4:
            if (v, d) in soil:
                fin = np.nan_to_num(WC.pnw(fin, cal, raw, soil[v, d], q70, box, d, model))
            else:
                miss += 1
        out[v, d] = (raw, cal, fin)
    print(f"fall: {len(out)} maps, {len({v for v, _ in out})} days, {miss} Days 4-5 maps without soil")
    return out, P


def loadx(d):
    """Long table to May 2026 plus the fall rows (valid 2026-10-14 on) for lead d: v, i, area, X."""
    z, f, a = np.load(D / "table.npz"), np.load(D / "table_fall.npz"), np.load(D / "area.npy").ravel()
    k, m = z[f"{d}_v"] <= 20260531, f[f"{d}_v"] >= 20261014
    v, i, X = (np.concatenate([z[f"{d}_{n}"][k], f[f"{d}_{n}"][m]]) for n in ("v", "i", "X"))
    return v, i, a[i], X


lgt = lambda p: np.log(np.clip(p, .005, .99) / (1 - np.clip(p, .005, .99)))


def moderates2():
    import json
    from scripts import impact_overlay as IO
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    model = json.loads(IO.MODEL.read_text())
    B, (F, PF), t = baseline(), fallbase(), np.load(D / "truth.npz")
    P = {int(v): c for v, c in zip(t["dates"], t["cat"])}
    ALLP = {**{v: c for v, c in P.items() if v < 20261014}, **PF}
    maps = {**B, **F}
    names = ("live", "V10", "V20", "E1", "E2")
    M = {n: {} for n in names}
    sea = lambda v: np.where(v // 100 % 100 >= 10, v // 10000, v // 10000 - 1)
    for d in range(1, 6):
        v, i, a, X = loadx(d)
        near_ = {int(x): ndi.maximum_filter(ALLP[int(x)] >= 3, 3).ravel() if int(x) in ALLP else None for x in np.unique(v)}
        ok = np.array([near_[int(x)] is not None for x in np.unique(v)])[np.searchsorted(np.unique(v), v)]
        v, i, a, X = v[ok], i[ok], a[ok], X[ok]
        y = np.array([near_[int(x)][j] for x, j in zip(v, i)])
        yc = np.array([ALLP[int(x)].flat[j] >= 3 for x, j in zip(v, i)])
        tr, La, bv = v < 20250601, np.full(len(v), -9.), {}
        for k in range(1, 8):
            m = np.flatnonzero(a == k)
            Z, trk = design(X[m], a[m], SETS["G2"][0], False), tr[m]
            if len(np.unique(v[m][trk & y[m]])) < 8:
                q = (a >= 6) if k == 7 else (a > 0)          # too few cases: the neighbour area's rows are used as well
                La[m] = Logit().fit(design(X[q & tr], a[q & tr], SETS["G2"][0], False), y[q & tr]).lin(Z)
                bv[k] = None
                continue
            La[m] = Logit().fit(Z[trk], y[m][trk]).lin(Z)
            cv, s_ = np.full(len(m), -9.), sea(v[m])
            for q in np.unique(s_[trk]):
                te = s_ == q
                if (te & trk & yc[m]).any():
                    cv[te & trk] = Logit().fit(Z[trk & ~te], y[m][trk & ~te]).lin(Z[te & trk])
            dd = [cv[(v[m] == x) & trk].max() for x in np.unique(v[m][trk & yc[m]])]
            bv[k] = np.percentile(dd, [10, 20])
        say(f"Day {d} veto levels (probability, 90% / 80% of the real days kept): " + ", ".join(f"{AREAS[k].split(' ')[0]}{k} " + ("none" if b is None else f"{1 / (1 + np.exp(-b[0])):.3f}/{1 / (1 + np.exp(-b[1])):.3f}") for k, b in bv.items()))
        ks = sorted(x for x, dd in maps if dd == d)
        rows = {x: np.flatnonzero(v == x) for x in ks}
        cal, fin = np.full(len(v), np.nan), np.full(len(v), np.nan)
        for x in ks:
            cal[rows[x]], fin[rows[x]] = lgt(maps[x, d][1].ravel()[i[rows[x]]]), maps[x, d][2].ravel()[i[rows[x]]]
        win = (v >= 20251001) & (v <= 20260531) & np.isfinite(cal)
        for x in ks:
            f0 = maps[x, d][2]
            M["live"][x, d] = f0
            r = rows[x]
            g = {n: f0.copy().ravel() for n in names[1:]}
            base = win & (v // 100 != x // 100)
            for k in range(1, 8):
                cells = np.load(D / "area.npy").ravel() == k
                ra = r[a[r] == k]
                md = cells & (f0.ravel() >= .40 - 1e-6) & (f0.ravel() < .70)
                if bv[k] is not None:
                    top = La[ra].max() if len(ra) else -9.
                    for n, b in zip(("V10", "V20"), bv[k]):
                        if top < b:
                            g[n][md] = .399
                b_ = base & (a == k)
                if not b_.any():
                    continue
                st = [(np.mean(c[b_]), np.std(c[b_]) + 1e-6) for c in (cal, La)]
                s = lambda q: ((cal[q] - st[0][0]) / st[0][1] + (La[q] - st[1][0]) / st[1][1]) / 2
                qb = np.flatnonzero(b_)
                n0 = int((fin[qb] >= .40 - 1e-6).sum())
                pool = np.sort(s(qb[fin[qb] >= .15 - 1e-6]))[::-1]
                sx = s(ra) if len(ra) else np.zeros(0)
                for n, w in (("E1", 1.), ("E2", .7)):
                    c = int(round(w * n0))
                    bar = pool[min(c, len(pool)) - 1] if c > 0 and len(pool) else np.inf
                    g[n][md] = .399
                    hit = i[ra[(sx >= bar) & (fin[ra] >= .15 - 1e-6)]]
                    g[n][hit] = np.maximum(g[n][hit], .40)
            for n in names[1:]:
                M[n][x, d] = small(g[n].reshape(f0.shape), d, model, f0, x)
    a = np.load(D / "area.npy") > 0
    for lab, lo, hi in (("Backtest Oct 2025 - May 2026", 20251001, 20260531), ("FALL 2026 (10/14 - 12/19)", 20261014, 20261219)):
        for gl, gr in (("Days 1-5", (1, 2, 3, 4, 5)), ("Days 1-3", (1, 2, 3))):
            EV, r = compare({n: {k: x for k, x in m.items() if lo <= k[0] <= hi and k[1] in gr} for n, m in M.items()}, ALLP, say, f"{lab}, {gl}")
            if gl == "Days 1-3":
                continue
            L0 = r["live"]
            for n in names[1:]:
                q = r[n]
                big = [max(int(((ALLP[x] >= 3) & a).sum()) for x in e) >= 10 for e in EV]
                c0 = [h for h in range(len(EV)) if L0["ev"][h]]
                keep = sum(q["ev"][h] for h in c0)
                lost = [EV[h][0] for h in c0 if not q["ev"][h]]
                cut = 1 - q["T"][1] / max(L0["T"][1], 1)
                gain = {mm: L0["mo"].get(mm, 0) - q["mo"].get(mm, 0) for mm in L0["mo"]}
                share = max(gain.values()) / max(sum(gain.values()), 1)
                say(f"   -> {n}: false cells {-cut:+.0%}; live events kept {keep}/{len(c0)} (lost {lost or 'none'}), big ones all kept {all(q['ev'][h] or not big[h] for h in c0)}; skill {L0['csi']:.3f} -> {q['csi']:.3f}; largest month's share of the gain {share:.0%}")
            for h, e in enumerate(EV):
                say(f"     {e[0]}-{e[-1]}: " + " | ".join(f"{n} {' '.join(f'{str(x)[4:]}D{d}' for x, d in r[n]['evd'][h]) or 'none'}" for n in names))
    np.savez_compressed(D / "mod2.npz", **{f"{n}_{v}_{d}": x.astype(np.float32) for n in names for (v, d), x in M[n].items()})
    (C.OUTPUT / "s251_mod2.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def split4b():
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    B, (F, PF), t = baseline(), fallbase(), np.load(D / "truth.npz")
    P = {**{int(v): c for v, c in zip(t["dates"], t["cat"]) if v < 20261014}, **PF}
    a, maps, M = np.load(D / "area.npy").ravel(), {**B, **F}, {}
    ca, ow = (a >= 1) & (a <= 5), a >= 6
    for grp in ((1, 2, 3), (4, 5)):
        R = []
        for d in grp:
            v, i, ar, X = loadx(d)
            u = np.unique(v)
            ok = np.array([int(x) in P for x in u])[np.searchsorted(u, v)]
            v, i, ar, X = v[ok], i[ok], ar[ok], X[ok]
            c = np.array([P[int(x)].flat[j] for x, j in zip(v, i)])
            g = [lines(X, ar, v, v < 20250601, c >= l) for l in (1, 2)]
            for x in np.unique(v[v >= 20251001]):
                if (int(x), d) in maps:
                    m = np.flatnonzero(v == x)
                    R.append(np.column_stack([np.full(len(m), x), np.full(len(m), d), i[m], lgt(maps[int(x), d][1].ravel()[i[m]]), g[0][m], g[1][m], c[m]]))
        R = np.concatenate(R)
        win, mon, s, bar = R[:, 0] <= 20260531, R[:, 0] // 100, {}, {}
        for l in (1, 2):
            Z, y = np.column_stack([R[:, 3], R[:, 3 + l]] + [(R[:, 1] == d).astype(float) for d in grp[1:]]), R[:, 6] >= l
            s[l], bar[l] = np.zeros(len(R)), np.zeros(len(R))
            for m in np.unique(mon):
                te, b = mon == m, win & (mon != m)
                q = Logit(1.).fit(Z[b], y[b]).lin(Z)
                s[l][te], bar[l][te] = q[te], np.sort(q[b])[::-1][int(y[b].sum())]
        for k in sorted({(int(r[0]), int(r[1])) for r in R[:, :2]}):
            r, x = np.flatnonzero((R[:, 0] == k[0]) & (R[:, 1] == k[1])), maps[k][2].ravel().copy()
            c = R[r, 2].astype(int)
            z, mod = x[c], x[c] >= .40 - 1e-6
            s2, s1 = s[2][r] >= bar[2][r], s[1][r] >= bar[1][r]
            sl, mg = mod | s2, mod | s2 | s1
            q = np.where(sl, np.where(mod, z, np.clip(z, .15, .39)), np.minimum(z, .149))
            q = np.where(mg, np.maximum(q, .05), np.minimum(q, .049))
            cut = np.where(~sl, np.minimum(z, .149), z)
            cut = np.where(~mg, np.minimum(cut, .049), cut)
            x[c] = np.where(ca[c], q, cut)
            M[k] = x
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    for lab, lo, hi in (("Backtest Oct 2025 - May 2026", 20251001, 20260531), ("FALL 2026 (10/14 - 12/19)", 20261014, 20261219)):
        for grp in ((1, 2, 3), (4, 5)):
            ks = sorted(k for k in M if lo <= k[0] <= hi and k[1] in grp)
            days = np.unique([k[0] for k in ks])
            say(f"\n{lab}, Days {grp[0]}-{grp[-1]}: {len(ks)} maps, {len(days)} days")
            for gn, gm in [("CA: California", ca), ("OW: Oregon / Washington", ow)] + [("   " + AREAS[k], a == k) for k in range(1, 8)]:
                for l, th, nm in ((2, .15, "Slight+"), (1, .05, "Marginal+")):
                    T, lost = np.zeros((len(days), 2, 3)), set()
                    for k in ks:
                        j, p = np.searchsorted(days, k[0]), (P[k[0]].ravel() >= l) & gm
                        f0, f1 = ((x >= th - 1e-6) & gm for x in (maps[k][2].ravel(), M[k]))
                        T[j] += [[(f & p).sum(), f.sum(), p.sum()] for f in (f0, f1)]
                        if p.sum() >= 10 and (f0 & p).any() and not (f1 & p).any():
                            lost.add(k)
                    q, b = T.sum(0), T[np.random.default_rng(0).integers(0, len(days), (3000, len(days)))].sum(1)
                    lo_, hi_ = np.percentile(csi(b)[:, 1] - csi(b)[:, 0], [2.5, 97.5])
                    fa = q[:, 1] - q[:, 0]
                    say(f"  {gn:32s} {nm:9s} drawn {q[0, 1]:.0f} -> {q[1, 1]:.0f} (PP {q[0, 2]:.0f}) | false {fa[0]:.0f} -> {fa[1]:.0f} ({fa[1] / max(fa[0], 1) - 1:+.0%}) | right {q[0, 0] / max(q[0, 1], 1):.0%} -> {q[1, 0] / max(q[1, 1], 1):.0%} | CSI {csi(q)[0]:.3f} -> {csi(q)[1]:.3f} ({lo_:+.3f} to {hi_:+.3f})" + (f" | big days newly missed {len(lost)}" if lost else ""))
    np.savez_compressed(D / "split4b.npz", **{f"{v}_{d}": x.astype(np.float32) for (v, d), x in M.items()})
    (C.OUTPUT / "s251_split4b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")

def prepare(d, end=20250601, first=0):
    """Rows of lead d with our values and the per-area long-record value: dict v, i, a, cal, fin, La, y (PP MDT+ near); long record from first to end."""
    B, (F, PF), t = _bases(), _falls(), np.load(D / "truth.npz")
    P = {**{int(v): c for v, c in zip(t["dates"], t["cat"]) if v < 20261014}, **PF}
    maps = {**B, **F}
    v, i, a, X = loadx(d)
    u = np.unique(v)
    ok = np.array([int(x) in P for x in u])[np.searchsorted(u, v)]
    v, i, a, X = v[ok], i[ok], a[ok], X[ok]
    nr = {int(x): ndi.maximum_filter(P[int(x)] >= 3, 3).ravel() for x in np.unique(v)}
    y = np.array([nr[int(x)][j] for x, j in zip(v, i)])
    tr, La = (v < end) & (v >= first), np.full(len(v), -9.)
    for k in range(1, 8):
        m = a == k
        q = m if len(np.unique(v[m & tr & y])) >= 8 else ((a >= 6) if k == 7 else (a > 0))
        La[m] = Logit().fit(design(X[q & tr], a[q & tr], SETS["G2"][0], False), y[q & tr]).lin(design(X[m], a[m], SETS["G2"][0], False))
    cal, fin = np.full(len(v), np.nan), np.full(len(v), np.nan)
    for x in np.unique(v[v >= 20251001]):
        if (int(x), d) in maps:
            r = np.flatnonzero(v == x)
            cal[r], fin[r] = lgt(maps[int(x), d][1].ravel()[i[r]]), maps[int(x), d][2].ravel()[i[r]]
    return dict(v=v, i=i, a=a, cal=cal, fin=fin, La=La, y=y), {x: g for x, g in maps.items() if x[1] == d}, P


@functools.lru_cache(1)
def _bases():
    return baseline()


@functools.lru_cache(1)
def _falls():
    return fallbase()


def blend(T, maps, d, model, w=.5, keep=.7, drop=()):
    """The E rule on every map of lead d: s = (1-w) z(ours) + w z(long record), per area; the bar gives keep times the live Moderate cells of the other months
    (days in drop left out)."""
    ar = np.load(D / "area.npy").ravel()
    win = (T["v"] >= 20251001) & (T["v"] <= 20260531) & np.isfinite(T["cal"]) & ~np.isin(T["v"], list(drop))
    par, out = {}, {}
    for (x, _), g in maps.items():
        mm = x // 100 if x <= 20260531 else 0
        f0, r = g[2], np.flatnonzero(T["v"] == x)
        q = f0.copy().ravel()
        for k in range(1, 8):
            if (mm, k) not in par:
                b = win & (T["a"] == k) & (T["v"] // 100 != mm)
                st = [(np.mean(T[n][b]), np.std(T[n][b]) + 1e-6) for n in ("cal", "La")]
                f = lambda z, st=st: (1 - w) * (T["cal"][z] - st[0][0]) / st[0][1] + w * (T["La"][z] - st[1][0]) / st[1][1]
                n = int(round(keep * (T["fin"][b] >= .40 - 1e-6).sum()))
                pool = np.sort(f(np.flatnonzero(b & (T["fin"] >= .15 - 1e-6))))[::-1]
                par[mm, k] = (f, pool[min(n, len(pool)) - 1] if n and len(pool) else np.inf)
            f, bar = par[mm, k]
            q[(ar == k) & (f0.ravel() >= .40 - 1e-6) & (f0.ravel() < .70)] = .399
            z = r[T["a"][r] == k]
            if len(z):
                h = T["i"][z[(f(z) >= bar) & (T["fin"][z] >= .15 - 1e-6)]]
                q[h] = np.maximum(q[h], .40)
        out[x, d] = small(q.reshape(f0.shape), d, model, f0, x)
    return out


def robust():
    import json
    from scripts import impact_overlay as IO
    lines_ = []
    say = lambda s="": (print(s, flush=True), lines_.append(s))
    quiet = lambda s="": None
    model = json.loads(IO.MODEL.read_text())
    A = {n: {d: prepare(d, *q) for d in (1, 2, 3)} for n, q in (("full", (20250601, 0)), ("2007-2019", (20200101, 0)), ("2021-2025", (20250601, 20210101)))}
    P = A["full"][1][2]
    live = {x: g[2] for d in (1, 2, 3) for x, g in A["full"][d][1].items()}
    sel = {"winter": lambda x: x <= 20260531, "fall": lambda x: 20261014 <= x <= 20261219}

    def run(rec, **k):
        return {x: g for d in (1, 2, 3) for x, g in blend(A[rec][d][0], A[rec][d][1], d, model, **k).items()}

    def line(name, M):
        o = []
        for n, f in sel.items():
            EV, r = compare({"live": {x: g for x, g in live.items() if f(x[0])}, "c": {x: M[x] for x in live if f(x[0])}}, P, quiet, "")
            a, b = r["live"], r["c"]
            o.append(f"{n}: false {a['T'][1]:.0f}->{b['T'][1]:.0f}, PP cells caught {a['T'][3]:.0f}->{b['T'][3]:.0f} of {a['T'][2]:.0f}, skill {a['csi']:.3f}->{b['csi']:.3f}, events {sum(b['ev'])} (live {sum(a['ev'])}) of {len(EV)}, map-days {sum(map(len, b['evd']))} ({sum(map(len, a['evd']))})")
        say(f"  {name:44s} " + " | ".join(o))
    say("Days 1-3. Does the long record matter? (same number of Moderates asked for)")
    for w, n in ((0, "our value only, own bar per area"), (.5, "E: half our value, half long record"), (1, "long record only")):
        line(n, run("full", w=w, keep=.7))
    say("Share of live Moderate cells kept by the bar")
    for q in (.5, .6, .7, .8, .9, 1.):
        line(f"keep {q:.0%}", run("full", keep=q))
    say("Weight of the long record")
    for w in (.3, .4, .6, .7):
        line(f"weight {w:.1f}", run("full", w=w))
    say("Years used for the long record")
    for n in ("2007-2019", "2021-2025"):
        line(n, run(n))
    say("Bars set without one storm (that storm's days left out of every bar)")
    for n, dr in (("without 11/13-15/2025", (20251113, 20251114, 20251115)), ("without 12/8-18/2025", tuple(range(20251208, 20251219))), ("without 12/21-26/2025", tuple(range(20251221, 20251227))), ("without 1/3-5/2026", (20260103, 20260104, 20260105)), ("without 2/15-17/2026", (20260215, 20260216, 20260217))):
        line(n, run("full", drop=dr))
    M = run("full")
    np.savez_compressed(D / ("e2_nowet.npz" if os.environ.get("S251_NOWET") else "e2.npz"), **{f"{v}_{d}": x.astype(np.float32) for (v, d), x in M.items()})
    (C.OUTPUT / ("s251_robust_nowet.txt" if os.environ.get("S251_NOWET") else "s251_robust.txt")).write_text("\n".join(lines_) + "\n", encoding="utf-8")

def el():
    """Third design: Slight and Marginal per area."""
    from scripts.s200_score import truth
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    B, (F, PF), t = _bases(), _falls(), np.load(D / "truth.npz")
    P = {**{int(v): c for v, c in zip(t["dates"], t["cat"]) if v < 20261014}, **PF}
    a, maps, M = np.load(D / "area.npy").ravel(), {**B, **F}, {}
    for d in range(1, 6):
        v, i, ar, X = loadx(d)
        u = np.unique(v)
        ok = np.array([int(x) in P for x in u])[np.searchsorted(u, v)]
        v, i, ar, X = v[ok], i[ok], ar[ok], X[ok]
        c = np.array([P[int(x)].flat[j] for x, j in zip(v, i)])
        tr, cal, La = v < 20250601, np.full(len(v), np.nan), {}
        Z = design(X, ar, SETS["G2"][0], False)
        for l in (1, 2):
            La[l] = np.zeros(len(v))
            for k in range(1, 8):
                m = ar == k
                La[l][m] = Logit().fit(Z[m & tr], c[m & tr] >= l).lin(Z[m])
        for x in np.unique(v[v >= 20251001]):
            if (int(x), d) in maps:
                r = np.flatnonzero(v == x)
                cal[r] = lgt(maps[int(x), d][1].ravel()[i[r]])
        win, mon, par = (v >= 20251001) & (v <= 20260531) & np.isfinite(cal), v // 100, {}
        for (x, dd), g in maps.items():
            if dd != d:
                continue
            mm, f0 = (x // 100 if x <= 20260531 else 0), g[2].ravel()
            q, r = f0.copy(), np.flatnonzero(v == x)
            for k in range(1, 8):
                z = r[ar[r] == k]
                if not len(z):
                    continue
                hit = {}
                for l in (1, 2):
                    if (mm, k, l) not in par:
                        b = win & (ar == k) & (mon != mm)
                        st = [(np.mean(w[b]), np.std(w[b]) + 1e-6) for w in (cal, La[l])]
                        f = lambda j, st=st, l=l: ((cal[j] - st[0][0]) / st[0][1] + (La[l][j] - st[1][0]) / st[1][1]) / 2
                        n = int((c[b] >= l).sum())
                        par[mm, k, l] = (f, np.sort(f(np.flatnonzero(b)))[::-1][min(n, b.sum()) - 1] if n else np.inf)
                    f, bar = par[mm, k, l]
                    hit[l] = f(z) >= bar
                cc = i[z]
                p = q[cc]
                mod = p >= .40 - 1e-6
                sl = mod | hit[2]
                mg = sl | hit[1]
                w = np.where(sl, np.where(mod, p, np.clip(p, .15, .39) if k < 6 else p), np.minimum(p, .149))
                w = np.where(mg, np.maximum(w, .05) if k < 6 else w, np.minimum(w, .049))
                q[cc] = w
            M[x, d] = q
    U = truth()[0]
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    for lab, lo, hi in (("Backtest Oct 2025 - May 2026", 20251001, 20260531), ("FALL 2026 (10/14 - 12/19)", 20261014, 20261219)):
        for grp in ((1, 2, 3), (4, 5)):
            ks = sorted(k for k in M if lo <= k[0] <= hi and k[1] in grp)
            days = np.unique([k[0] for k in ks])
            say(f"\n{lab}, Days {grp[0]}-{grp[-1]}: {len(ks)} maps, {len(days)} days")
            for gn, gm in [("WEST COAST", a > 0), ("CALIFORNIA", (a >= 1) & (a <= 5)), ("OREGON / WASHINGTON", a >= 6)] + [("   " + AREAS[k], a == k) for k in range(1, 8)]:
                for l, th, nm in ((2, .15, "Slight+"), (1, .05, "Marginal+")):
                    T, lost = np.zeros((len(days), 2, 3)), set()
                    for k in ks:
                        j, p = np.searchsorted(days, k[0]), (P[k[0]].ravel() >= l) & gm
                        f0, f1 = ((x >= th - 1e-6) & gm for x in (maps[k][2].ravel(), M[k]))
                        T[j] += [[(f & p).sum(), f.sum(), p.sum()] for f in (f0, f1)]
                        if p.sum() >= 10 and (f0 & p).any() and not (f1 & p).any():
                            lost.add(k)
                    q, b = T.sum(0), T[np.random.default_rng(0).integers(0, len(days), (3000, len(days)))].sum(1)
                    lo_, hi_ = np.percentile(csi(b)[:, 1] - csi(b)[:, 0], [2.5, 97.5])
                    fa = q[:, 1] - q[:, 0]
                    say(f"  {gn:30s} {nm:9s} drawn {q[0, 1]:.0f} -> {q[1, 1]:.0f} (PP {q[0, 2]:.0f}) | false {fa[0]:.0f} -> {fa[1]:.0f} ({fa[1] / max(fa[0], 1) - 1:+.0%}) | CSI {csi(q)[0]:.3f} -> {csi(q)[1]:.3f} ({lo_:+.3f} to {hi_:+.3f})" + (f" | big days newly missed {len(lost)}" if lost else ""))
            e = np.zeros((3, 2))
            for k in ks:
                if k[0] in U:
                    y = np.asarray(U[k[0]]).ravel() > 0
                    for h, gm in enumerate((a > 0, (a >= 1) & (a <= 5), a >= 6)):
                        e[h] += [((x[gm] - y[gm]) ** 2).sum() for x in (maps[k][2].ravel(), M[k])]
            if e.any():
                say("  UFVS Brier error: West Coast %+.1f%%, California %+.1f%%, Oregon / Washington %+.1f%%" % tuple(100 * (e[:, 1] / e[:, 0] - 1)))
    np.savez_compressed(D / ("el_nowet.npz" if os.environ.get("S251_NOWET") else "el.npz"), **{f"{v}_{d}": x.astype(np.float32) for (v, d), x in M.items()})
    (C.OUTPUT / ("s251_el_nowet.txt" if os.environ.get("S251_NOWET") else "s251_el.txt")).write_text("\n".join(out) + "\n", encoding="utf-8")

if __name__ == "__main__":
    f = {"area": area, "table": table, "truth": truth_build, "long": long, "maps": maps2, "levels": levels, "fallpull": fallpull, "falltable": falltable, "mod2": moderates2, "split4b": split4b, "robust": robust, "el": el}[sys.argv[1]]
    f(*sys.argv[2:])
