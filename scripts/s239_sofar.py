"""Section 239: rain and warnings already seen by 14Z as a last step on the Day 1 update (VALIDATION.md 239, pre-registered).
    V2A_TAG=2run python -m scripts.s239_sofar rain PART OF     MRMS 3 / 6 / 12-h rain at 14Z, 95th percentile per cell -> data/processed/s239/rain
    V2A_TAG=2run python -m scripts.s239_sofar events           warnings (morning / after 15Z), tags and reports after 15Z -> events.npz
    V2A_TAG=2run python -m scripts.s239_sofar score main | check   -> output/s239_main.txt, s239_check.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import gzip
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C, grid

D = C.PROCESSED / "s239"
(D / "rain").mkdir(parents=True, exist_ok=True)
L, D0, D1, SPLIT = grid.land_mask(), dt.date(2025, 7, 2), dt.date(2026, 12, 23), 20260812
DAYS = [D0 + dt.timedelta(days=k) for k in range((D1 - D0).days + 1)]
MORNING, CUT = (dt.timedelta(hours=2), dt.timedelta(hours=14, minutes=15)), dt.timedelta(hours=15)


def _rain(d):
    import requests
    from ero import mrms
    from ero.gefs import _ECCODES_LOCK
    p = D / "rain" / f"{d:%Y%m%d}.npz"
    if p.exists():
        return 0
    o, k = {}, int(round(C.RES / mrms.D))
    r0 = int(round((mrms.LAT0 - (C.LAT_MAX + C.RES / 2 - mrms.D / 2)) / mrms.D))
    c0 = int(round(((C.LON_MIN - C.RES / 2 + mrms.D / 2) - mrms.LON0) / mrms.D))
    for h in ("03", "06", "12"):
        n = f"MultiSensor_QPE_{h}H_Pass1_00.00"
        for _ in range(3):
            try:
                r = requests.get(f"{mrms.BASE}/{n}/{d:%Y%m%d}/MRMS_{n}_{d:%Y%m%d}-140000.grib2.gz", timeout=60)
                break
            except requests.RequestException:
                r = None
        if r is None or r.status_code != 200:
            print(d, h, "missing", flush=True)
            continue
        with _ECCODES_LOCK:
            v = mrms._decode(gzip.decompress(r.content)).astype(np.float32)
        b = v[r0:r0 + grid.NY * k, c0:c0 + grid.NX * k].reshape(grid.NY, k, grid.NX, k).transpose(0, 2, 1, 3).reshape(grid.NY, grid.NX, -1)
        ok = (b >= 0).mean(-1) >= .5
        o[f"p95_{h}"] = np.where(ok, np.partition(np.maximum(b, 0), int(.95 * b.shape[-1]), -1)[..., int(.95 * b.shape[-1])], np.nan).astype(np.float32)
    if len(o) == 3:
        np.savez_compressed(p, **o)
    return 1


def rain(part, of):
    todo = DAYS[int(part)::int(of)]
    with ThreadPoolExecutor(3) as ex:
        n = sum(ex.map(_rain, todo))
    print(f"part {part}: {n} days read, {sum((D / 'rain' / f'{d:%Y%m%d}.npz').exists() for d in todo)} of {len(todo)} there", flush=True)


def events():
    """Per ERO day d: morning = cells warned from 02:00 to 14:15Z of d; after = flood warnings (con / cat tags) and reports first timed from 15Z of d to 12Z."""
    import json
    import pandas as pd
    from shapely import STRtree, box
    from shapely.geometry import shape
    from shapely.validation import make_valid
    from scripts.build_ffw_truth import records
    from scripts.pp_live import _lsr_rows
    from scripts.s124_lsr import REPS, classify
    tree = STRtree([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    G, n = {k: np.zeros((len(DAYS), *L.shape), bool) for k in ("morning", "warn", "con", "cat", "flash", "rep", "s2")}, {"morning": 0, "after": 0}
    noon, switch = dt.timedelta(hours=12), dt.datetime(2026, 10, 1, 12)
    only = lambda src, *y: type("Files", (), {"glob": lambda self, _: [src / f"ffw_{k}.zip" for k in y]})()
    for src, keep in ((only(C.RAW / "ffw_iem", 2025, 2026), lambda b: b < switch), (C.PROCESSED / "s200" / "ffw_iem", lambda b: b >= switch)):
        for rec, shp in records(src):
            b = dt.datetime.strptime(rec["POLY_BEG"], "%Y%m%d%H%M")
            if not keep(b) or b.date() < D0:
                continue
            c = tree.query(make_valid(shape(shp.__geo_interface__)), predicate="intersects")
            t0, k = dt.datetime.combine(b.date(), dt.time()), (b.date() - D0).days
            if k < len(DAYS) and MORNING[0] <= b - t0 <= MORNING[1]:
                G["morning"][k].flat[c], n["morning"] = True, n["morning"] + 1
            e = (b - noon).date()
            k = (e - D0).days
            if 0 <= k < len(DAYS) and b >= dt.datetime.combine(e, dt.time()) + CUT:
                tag, n["after"] = str(rec.get("DAMAGTAG") or "").upper(), n["after"] + 1
                for nm in ["warn"] + ["con"] * (tag == "CONSIDERABLE") + ["cat"] * (tag == "CATASTROPHIC"):
                    G[nm][k].flat[c] = True
    a, b, dec, missing = dt.date(2026, 11, 30), dt.date(2026, 12, 19), [], []
    for k in range((b - a).days + 1):                        # fetched one day at a time by `reports`
        f = D / f"lsr_{a + dt.timedelta(days=k):%Y%m%d}.json"
        dec, missing = (dec + json.loads(f.read_text()), missing) if f.exists() else (dec, missing + [int(f.stem[4:])])
    r = [x[["valid", "eroday", "cause", "sev", "lat", "lon"]] for x in [pd.read_parquet(REPS).query("eroday < 20261130")] + ([classify(dec, a, b)] if dec else [])]
    r = pd.concat(r)
    r["t"] = pd.to_datetime(r.valid, utc=True).dt.tz_localize(None)
    r["d0"] = pd.to_datetime(r.eroday.astype(str))
    r = r[(r.d0 >= pd.Timestamp(D0)) & (r.t >= r.d0 + pd.Timedelta(CUT))]
    for v, g in r.groupby("eroday"):
        k = (dt.datetime.strptime(str(v), "%Y%m%d").date() - D0).days
        rd = g[g.cause.isin(["flash_rain", "flood_rain"])]
        for nm, x in (("flash", g[g.cause == "flash_rain"]), ("rep", rd), ("s2", rd[rd.sev >= 2])):
            if len(x):
                G[nm][k] = grid.points_within(x.lat.values.astype(float), x.lon.values.astype(float))
    np.savez_compressed(D / "events.npz", dates=np.array([int(f"{d:%Y%m%d}") for d in DAYS]), no_reports=np.array(missing, int), **{k: x & L for k, x in G.items()})
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    i = {int(v): j for j, v in enumerate(f["dates"])}
    ks = [k for k, d in enumerate(DAYS) if d < dt.date(2026, 10, 1)]
    full = np.stack([f["obs"][i[int(f"{DAYS[k]:%Y%m%d}")]] for k in ks]).astype(bool) & L
    print(n, "warnings; days without the report file:", missing, "; warned cell-days after 15Z", int((G["warn"][ks] & L).sum()), "of", int(full.sum()), "in the full-day truth; not in the full-day truth:", int((G["warn"][ks] & L & ~full).sum()))


def reports():
    import json
    from scripts.pp_live import _lsr_rows
    for k in range(20):
        d = dt.date(2026, 11, 30) + dt.timedelta(days=k)
        f = D / f"lsr_{d:%Y%m%d}.json"
        if not f.exists():
            f.write_text(json.dumps(_lsr_rows([d])))
            print(d, "ok", flush=True)


def signals():
    """R = larger of 3-h rain / 3-h FFG, 6-h / 6-h, 12-h / 6-h FFG, capped at 2, 3x3 mean over cells with data; W = share of the 3x3 cells warned since 02Z."""
    from scipy import ndimage as ndi
    E, o = np.load(D / "events.npz"), {}
    morning = E["morning"]
    m3 = lambda x: ndi.uniform_filter(x.astype(float), 3, mode="nearest")
    for k, d in enumerate(DAYS):
        v, a, b = f"{d:%Y%m%d}", D / "rain" / f"{d:%Y%m%d}.npz", C.PROCESSED / "ffg" / f"ffg_{d:%Y%m%d}.npz"
        if not (a.exists() and b.exists()):
            continue
        with np.load(a) as r, np.load(b) as f, np.errstate(all="ignore"):
            q = [np.where(f[g] > 0, r[p] / f[g], np.nan) for p, g in (("p95_03", "ffg3"), ("p95_06", "ffg6"), ("p95_12", "ffg6"))]
        x = np.clip(np.fmax.reduce(q), 0, 2)
        ok = np.isfinite(x) & L
        w = m3(ok)
        o[f"R_{v}"] = np.where(w > .01, m3(np.where(ok, x, 0)) / np.maximum(w, .01), np.nan).astype(np.float32)
        o[f"W_{v}"] = m3(morning[k]).astype(np.float32)
    np.savez_compressed(D / "sig.npz", **o)
    print(len(o) // 2, "days with signals of", len(DAYS), "; cells without guidance or radar:", round(float(np.mean([np.isnan(x[L]).mean() for k, x in o.items() if k[0] == "R"])), 3))


def truths(V):
    """After-15Z truths on the 53 x 119 grid: (PP v5.3 rules, warnings or flash reports, warnings)."""
    from scripts.s124_pp import pp_v5
    E = np.load(D / "events.npz")
    G, i = {k: E[k] for k in E.files}, {int(v): j for j, v in enumerate(E["dates"])}
    assert not set(V) & set(E["no_reports"].tolist()), "reports missing for some of these days"
    P, Y, W = {}, {}, {}
    for v in V:
        w, con, cat, fl, rep, s2 = (G[k][i[v]] for k in ("warn", "con", "cat", "flash", "rep", "s2"))
        Y[v], W[v] = (w | fl) & L, w & L
        c = pp_v5(Y[v], Y[v], con, cat, rep, s2)[1]
        P[v] = np.where(c > 4, 0, c)
    return P, Y, W


LEV = np.array([.005, .01, .02, .05, .10, .15, .25, .40])


def parts(p):
    from scripts import s212_seats as S
    z = S.lgt(np.maximum(p, .002))
    return z, np.searchsorted(S.lgt(LEV), z)


def means(X, lev):
    """Mean signal per outlook level (9 x signals), 0 push where a level has 30 cells or fewer."""
    return np.array([[np.nanmean(x[lev == l]) if (lev == l).sum() > 30 else np.nan for x in X] for l in range(9)])


def centred(X, lev, mu):
    return np.stack([np.nan_to_num(x - mu[lev, j]) for j, x in enumerate(X)])


def fit(z, c, y):
    from scipy.optimize import minimize
    o, c, t = z.ravel(), c.reshape(len(c), -1), y.ravel()

    def f(b):
        e = o + b @ c
        return np.logaddexp(0, e).sum() - (t * e).sum() + .5 * (b ** 2).sum(), c @ (1 / (1 + np.exp(-e)) - t) + b
    return minimize(f, np.zeros(len(c)), jac=True, method="BFGS").x


def quant(x, n=200001):
    """np.quantile(x, linspace(0, 1, n)) by one sort: numpy's own takes minutes for this many quantiles."""
    x = np.sort(x, axis=None)
    return np.interp(np.linspace(0, 1, n) * (x.size - 1), np.arange(x.size), x)


def table(p, X, y):
    """Everything the step needs, learned on one set of days of one season."""
    z, lev = parts(p)
    mu = means(X, lev)
    c = centred(X, lev, mu)
    b = fit(z, c, y)
    e = np.where(p < .40, z + np.tensordot(b, c, 1) + 1e-6 * p, 50 + p)
    return mu, b, quant(e), quant(p)


def apply(p, X, t):
    mu, b, eq, pq = t
    z, lev = parts(p)
    e = z + np.tensordot(b, centred(X, lev, mu), 1) + 1e-6 * p
    return np.where(p < .40, np.minimum(np.interp(e, eq, pq), .399), p)


def score(what):
    from scripts.s225_scorecard import card
    from scripts.s226_hrrr_last import IX, IY, load, sea
    from scripts.s227_smooth import B23, smooth
    from scripts.s226_hrrr_last import step
    from scripts.s228_rest import data, grid_
    sg, out, seas = np.load(D / "sig.npz"), [], (("all", "wc"), ("warm", "w"), ("cool", "c"))
    B, Pf, UR, Wf, *_ = load(1)
    V = [v for v in sorted(B) if v <= SPLIT and f"R_{v}" in sg.files]
    P, Y, W = truths(V)
    p, y = np.stack([B[v] for v in V]), np.stack([Y[v][IY, IX] for v in V]).astype(float)
    XR, XW = (np.stack([sg[f"{n}_{v}"][IY, IX] for v in V]).astype(float) for n in "RW")
    se, mo = np.array([sea(v) for v in V]), np.array([v // 100 for v in V])
    out += [f"main test: {len(V)} days {V[0]}..{V[-1]} ({(se == 'w').sum()} warm, {(se == 'c').sum()} cool); flooded cells after 15Z {y.sum():.0f}, full-day {sum(int((UR[v] & L).sum()) for v in V)}"]
    a, Q = {v: grid_(x) for v, x in zip(V, p)}, {}
    for nm, X in (("R", np.stack([XR])), ("R+W", np.stack([XR, XW]))):
        q, bs = p.copy(), {"w": [], "c": []}
        for m in np.unique(mo):
            own = mo == m
            h = se[own][0]
            tr = (mo != m) & (se == h)
            t = table(p[tr], X[:, tr], y[tr])
            bs[h].append(np.round(t[1], 2).tolist())
            q[own] = apply(p[own], X[:, own], t)
        Q[nm] = q
        out += ["", f"=== {nm}: strengths by left-out month {bs}"]
        b = {v: grid_(x) for v, x in zip(V, q)}
        for h, k in seas:
            A = {v: a[v] for v in V if sea(v) in k}
            card(f"{nm} after 15Z, {h}", A, b, P, Y, W, out)
            card(f"{nm} full day, {h}", A, b, Pf, UR, Wf, out)
    if what == "main":
        np.savez_compressed(D / "maps_main.npz", V=V, p=p.astype(np.float32), **{k.replace("+", ""): x.astype(np.float32) for k, x in Q.items()})
        print("\n".join(out))
        (C.OUTPUT / "s239_main.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
        return
    out = []
    # the real update, with the REFS step already in; tables frozen from the main days
    u, arms, U, Pu, URu, Wu = data("u1")
    r = step(u, smooth(next(iter(arms.values())), U, 2), U, B23)[0]
    k = np.array([f"R_{v}" in sg.files and v > SPLIT for v in U])
    U, r = [v for v, x in zip(U, k) if x], r[k]
    PA, YA, WA = truths(U)
    su, a = np.array([sea(v) for v in U]), {v: grid_(x) for v, x in zip(U, r)}
    XR2, XW2 = (np.stack([sg[f"{n}_{v}"][IY, IX] for v in U]).astype(float) for n in "RW")
    out += ["", f"check on the real update (REFS step in): {len(U)} days {U[0]}..{U[-1]} ({(su == 'w').sum()} warm, {(su == 'c').sum()} cool)"]
    for nm, X, X2 in (("R", np.stack([XR]), np.stack([XR2])), ("R+W", np.stack([XR, XW]), np.stack([XR2, XW2]))):
        q = r.copy()
        for h in "wc":
            q[su == h] = apply(r[su == h], X2[:, su == h], table(p[se == h], X[:, se == h], y[se == h]))
        b = {v: grid_(x) for v, x in zip(U, q)}
        out += [f"{nm}: cells >= 5% {(r >= .05).sum()} -> {(q >= .05).sum()}, >= 15% {(r >= .15).sum()} -> {(q >= .15).sum()}"]
        for h, k in seas:
            A = {v: a[v] for v in U if sea(v) in k}
            card(f"update {nm} after 15Z, {h}", A, b, PA, YA, WA, out)
            card(f"update {nm} full day, {h}", A, b, Pu, URu, Wu, out)
        Q["u_" + nm] = q
    np.savez_compressed(D / "maps_check.npz", U=U, r=r.astype(np.float32), **{k.replace("+", ""): x.astype(np.float32) for k, x in Q.items() if k[0] == "u"})
    print("\n".join(out))
    (C.OUTPUT / "s239_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"rain": lambda: rain(*sys.argv[2:4]), "events": events, "reports": reports, "signals": signals, "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
