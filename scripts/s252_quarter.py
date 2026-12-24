"""Section 252: would quarter-degree boxes help the outlook? (VALIDATION.md 252). Research only, nothing live.
    python -m scripts.s252_quarter pull 2025-07-02 2026-10-10    HRRR 1-h rain of the 18Z, 00Z and 06Z runs per 0.25-degree box (mean, max) -> data/processed/s252/hrrr/
    python -m scripts.s252_quarter build          truths and inputs per valid day -> data/processed/s252/day/
    python -m scripts.s252_quarter fit 1 ufvs     one lead and truth (ufvs | flash) -> data/processed/s252/fit_1_ufvs.npz
    python -m scripts.s252_quarter score          -> output/s252_quarter.txt"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from ero import config as C

D = C.PROCESSED / "s252"
H = D / "hrrr"
LATS, LONS = 50 - .25 * np.arange(105), -125 + .25 * np.arange(237)      # every second box centre is a box centre of the 0.5-degree grid
NY, NX = len(LATS), len(LONS)
_I = {}


def _cells(h):
    import eccodes
    k = (eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj"))
    if k not in _I:
        la, lo = eccodes.codes_get_array(h, "latitudes"), eccodes.codes_get_array(h, "longitudes")
        lo = np.where(lo > 180, lo - 360, lo)
        i, j = np.rint((LATS[0] - la) / .25).astype(int), np.rint((lo - LONS[0]) / .25).astype(int)
        ok = (i >= 0) & (i < NY) & (j >= 0) & (j < NX)
        f = np.flatnonzero(ok)
        c = i[f] * NX + j[f]
        o = np.argsort(c, kind="stable")
        c, f = c[o], f[o]
        s = np.flatnonzero(np.r_[True, np.diff(c) > 0])
        _I[k] = f, c[s], s, np.diff(np.r_[s, len(c)])
    return _I[k]


def reduce(h):
    """(mean, max) per box of one GRIB message."""
    import eccodes
    f, c, s, n = _cells(h)
    v = eccodes.codes_get_values(h)[f]
    v = np.where(v < 9e20, v, np.nan)
    out = np.full((2, NY * NX), np.nan, np.float32)
    out[0, c], out[1, c] = np.add.reduceat(v, s) / n, np.maximum.reduceat(v, s)
    return out.reshape(2, NY, NX)


def one(d):
    import eccodes
    import requests
    from scripts.hrrr_pull import apcp_1h
    p = H / f"h_{d:%Y%m%d}.npz"
    if p.exists():
        return d, "exists", 0
    s, v0, o, miss = requests.Session(), dt.datetime(d.year, d.month, d.day, 12), {}, 0
    for lag in (18, 12, 6):
        run = v0 - dt.timedelta(hours=lag)
        with ThreadPoolExecutor(6) as ex:
            B = list(ex.map(lambda vh: apcp_1h(s, run, vh + lag), range(1, 25)))
        a = np.full((2, 24, NY, NX), np.nan, np.float32)
        for k, b in enumerate(B):
            if b is None:
                miss += 1
                continue
            g = eccodes.codes_new_from_message(b)
            try:
                a[:, k] = reduce(g)
            finally:
                eccodes.codes_release(g)
        o[f"{lag}_mean"], o[f"{lag}_max"] = a.astype(np.float16)
    if miss == 72:
        return d, "FAILED (no data)", miss
    t = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(t, missing=miss, **o)
    t.replace(p)
    return d, "ok", miss


def pull(a, b, workers=4):
    import shutil
    H.mkdir(parents=True, exist_ok=True)
    a, b = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    T = [d for d in (a + dt.timedelta(k) for k in range((b - a).days + 1)) if not (H / f"h_{d:%Y%m%d}.npz").exists()]
    t0, n = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        F = [ex.submit(one, d) for d in T]
        for f in as_completed(F):
            d, st, m = f.result()
            n += 1
            if st != "ok" or m:
                print(f"{d}: {st}, {m} hourly fields missing", flush=True)
            if n % 40 == 0:
                print(f"  {n}/{len(T)}, {(time.time() - t0) / n:.1f} s per day", flush=True)
            if shutil.disk_usage(C.PROCESSED).free < 103e9:          # never below 100 GB
                [x.cancel() for x in F]
                raise SystemExit("stopped: less than 103 GB free")
    print("== done", n, "days", flush=True)


# ---------------------------------------------------------------- build
DAY = D / "day"
AL = {1: (18, 24, 30, 36), 2: (42, 48, 54, 60), 3: (66, 72, 78, 84)}      # AIFS leads (6 h ending) of the ERO day, 00Z run
OWN1 = ("h1", "h3", "h6", "h24")
OWNA = ("a6", "a24")


def up(g):
    """0.5-degree grid -> 0.25-degree boxes, bilinear, over the finite neighbours."""
    ok = np.isfinite(g)
    z, w = np.zeros((2, NY, NX))
    for a, x in ((z, np.where(ok, g, 0.)), (w, ok.astype(float))):
        a[::2, ::2] = x
        a[1::2, ::2] = (x[:-1] + x[1:]) / 2
        a[::2, 1::2] = (x[:, :-1] + x[:, 1:]) / 2
        a[1::2, 1::2] = (x[:-1, :-1] + x[1:, :-1] + x[:-1, 1:] + x[1:, 1:]) / 4
    return np.where(w >= .5, z / np.maximum(w, 1e-9), np.nan)


def half(a):
    """Quarter-degree values -> average over each 0.5-degree box (weights 1/2, 1, 1/2)."""
    p = np.pad(a, 1, mode="edge")
    p = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    p = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    return p[::2, ::2]


def ffg_both(d):
    """{name: (quarter, half)} median 00Z FFG in mm per box."""
    import eccodes
    from ero import ffg
    p = ffg.raw_path(dt.datetime(d.year, d.month, d.day))
    if not p.exists():
        return None
    out = {}
    with open(p, "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            k = ffg.DURS.get(eccodes.codes_get(h, "stepRange"))
            if k:
                la, lo, v = eccodes.codes_get_array(h, "latitudes"), eccodes.codes_get_array(h, "longitudes"), eccodes.codes_get_values(h)
                lo, r = np.where(lo > 180, lo - 360, lo), []
                for res, ny, nx in ((.25, NY, NX), (.5, 53, 119)):
                    i, j = np.rint((50 - la) / res).astype(int), np.rint((lo + 125) / res).astype(int)
                    ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx) & (v > 0) & (v < 2000)
                    c, x = i[ok] * nx + j[ok], v[ok]
                    o = np.lexsort((x, c))
                    c, x = c[o], x[o]
                    s = np.flatnonzero(np.r_[True, np.diff(c) > 0])
                    n = np.diff(np.r_[s, len(c)])
                    g = np.full(ny * nx, np.nan)
                    g[c[s]] = (x[s + (n - 1) // 2] + x[s + n // 2]) / 2
                    r.append(g.reshape(ny, nx))
                out[k] = r
            eccodes.codes_release(h)
    return out


def peak(a, n):
    c = np.cumsum(np.concatenate([np.zeros((1, *a.shape[1:]), np.float32), a]), 0)
    return (c[n:] - c[:-n]).max(0)


def hr(z, keys):
    """h1 from the box maxima, h3 / h6 / h24 from the box means, averaged over the runs that are complete."""
    o = []
    for k in keys:
        m, x = z[k + "_mean"].astype(np.float32), z[k + "_max"].astype(np.float32)
        if np.isfinite(m).any((1, 2)).all():
            o.append(np.stack([x.max(0), peak(m, 3), peak(m, 6), m.sum(0)]))
    return np.mean(o, 0) if o else None


def truths(d):
    """(UFVS without frozen rain, or flash flood report within 40 km; flash flood report within 40 km or warning in the box) on the small boxes."""
    import json

    from scipy.spatial import cKDTree
    from shapely import contains_xy
    from shapely.geometry import shape
    from shapely.validation import make_valid

    from ero import grid, mrms, ptype, ufvs
    X, Y = np.meshgrid(LONS, LATS)
    global _T
    if "_T" not in globals():
        _T = cKDTree(grid.to_xyz(Y.ravel(), X.ravel()))

    def near(la, lo):
        g = np.zeros(NY * NX, bool)
        if len(la):
            for i in _T.query_ball_point(grid.to_xyz(np.asarray(la, float), np.asarray(lo, float)), 2 * np.sin(C.NEIGHBOR_KM / grid.R_EARTH_KM / 2)):
                g[i] = True
        return g.reshape(NY, NX)

    def layer(names):
        g, la, lo, seen = np.zeros((NY, NX), bool), [], [], False
        for n in names:
            p = ufvs.RAW_DIR / f"{n}_{d:%Y%m%d}.geojson"
            if not p.exists():
                continue
            seen = True
            for q, props in ufvs._geometries(json.loads(p.read_text())):
                if q["type"] in ("Point", "MultiPoint"):
                    for x, y in ([q["coordinates"]] if q["type"] == "Point" else q["coordinates"]):
                        if x or y:
                            lo.append(x), la.append(y)
                elif not str(props.get("title", "0.50-1.00")).strip().startswith("0.00"):
                    g |= contains_xy(make_valid(shape(q)), X, Y)
        return (g | near(la, lo)) if seen else None

    s, r = layer(("ST4gFFG", "ST4gARI")), layer(("LSRFLASH", "LSRREG", "USGS"))
    if s is None:
        return None
    fr = ptype.frozen_fraction(d)
    if fr is not None:
        i, j = np.rint((50 - mrms.BOX_LATS) / .25).astype(int), np.rint((mrms.BOX_LONS + 125) / .25).astype(int)
        I, J = np.meshgrid(i, j, indexing="ij")
        ok = (I >= 0) & (I < NY) & (J >= 0) & (J < NX) & np.isfinite(fr)
        n = np.bincount(I[ok] * NX + J[ok], minlength=NY * NX)
        f = np.bincount(I[ok] * NX + J[ok], fr[ok], NY * NX) / np.maximum(n, 1)
        s &= ~(f.reshape(NY, NX) > .5)
    k = int(f"{d:%Y%m%d}")
    q = _R.get(k)
    fl = near(q[0], q[1]) if q else np.zeros((NY, NX), bool)
    w = np.zeros(NY * NX, bool)
    w[list(_W.get(k, ()))] = True
    return s | (r if r is not None else False) | fl, fl | w.reshape(NY, NX)


def day(v):
    d = dt.datetime.strptime(str(v), "%Y%m%d").date()
    if (DAY / f"{v}.npz").exists():
        return v, "exists"
    t = truths(d)
    if t is None:
        return v, "no UFVS"
    o = {"ufvs": t[0], "flash": t[1]}
    p, q = H / f"h_{v}.npz", C.PROCESSED / "hrrr" / f"hrrr_d1_{v}.npz"
    for lead in (1, 2, 3):
        s = d - dt.timedelta(lead - 1)
        G = ffg_both(s)
        a = C.PROCESSED / "aifs_single" / f"aifs_{s:%Y%m%d}.npz"
        if G is None or not a.exists():
            continue
        with np.load(a) as z:
            L = list(z["lead_h"])
            if not all(h in L for h in AL[lead]):
                continue
            r = z["tp6"][[L.index(h) for h in AL[lead]]].astype(np.float32)
            i, j = int(round((float(z["lat"][0]) - 50) / .25)), int(round((-125 - float(z["lon"][0])) / .25))
            r = r[:, i:i + NY, j:j + NX]
        lr = lambda rain, g: np.log((rain + .5) / g)
        f6, c6 = G["ffg6"]
        c4 = np.stack([half(x) for x in r])
        fine, coarse, wet = [lr(r.max(0), f6), lr(r.sum(0), f6)], [lr(c4.max(0), c6), lr(c4.sum(0), c6)], c4.sum(0)
        if lead == 1:
            if not (p.exists() and q.exists()):
                continue
            with np.load(p) as z:
                x = hr(z, ("18", "12", "6"))
            with np.load(q) as z:
                y = hr(z, sorted(k[:-5] for k in z.files if k.endswith("_mean")))
            if x is None or y is None:
                continue
            for k, n in enumerate(("ffg1", "ffg3", "ffg6", "ffg6")):
                fine.append(lr(x[k], G[n][0]))
                coarse.append(lr(y[k], G[n][1]))
            wet = np.maximum(wet, y[3])
        from scipy import ndimage as ndi
        big = lambda g: np.where(np.isfinite(g), ndi.maximum_filter(np.nan_to_num(g, nan=-20.), 3), np.nan)
        o[f"F{lead}"] = np.stack(fine + [big(g) for g in fine]).astype(np.float16)
        o[f"K{lead}"] = np.stack([up(g) for g in coarse + [big(g) for g in coarse]]).astype(np.float16)
        o[f"wet{lead}"] = up(ndi.maximum_filter(np.nan_to_num(wet), 3)).astype(np.float16)
    t = DAY / f"{v}.partial.npz"
    np.savez_compressed(t, **o)
    t.replace(DAY / f"{v}.npz")
    return v, "ok"


def _init(R, W):
    global _R, _W
    _R, _W = R, W


def build(workers=4):
    import pandas as pd
    from shapely import STRtree, box
    from shapely.geometry import shape
    from shapely.validation import make_valid

    from scripts.build_ffw_truth import records
    DAY.mkdir(parents=True, exist_ok=True)
    V = sorted({int(k.split("_")[1]) for k in np.load(C.PROCESSED / "s251" / "stages.npz").files if k.startswith("fin_")})
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[r.cause == "flash_rain"]
    R = {int(k): (g.lat.values.astype(float), g.lon.values.astype(float)) for k, g in r.groupby("eroday")}
    X, Y = np.meshgrid(LONS, LATS)
    tree, W, n = STRtree(box(X.ravel() - .125, Y.ravel() - .125, X.ravel() + .125, Y.ravel() + .125)), {}, 0
    ts = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    for rec, shp in records():
        if not "20250630" < rec["POLY_BEG"][:8] < "20261015":
            continue
        b, e, n = ts(rec["POLY_BEG"]), ts(rec["POLY_END"]), n + 1
        i = tree.query(make_valid(shape(shp.__geo_interface__)), predicate="intersects").tolist()
        d = (b - dt.timedelta(hours=12)).date()
        while dt.datetime.combine(d, dt.time(12)) < e:
            if b < dt.datetime.combine(d, dt.time(12)) + dt.timedelta(1):
                W.setdefault(int(f"{d:%Y%m%d}"), set()).update(i)
            d += dt.timedelta(1)
    print(f"{len(V)} days, {n} warnings, {sum(len(x[0]) for x in R.values())} flash flood reports in the file", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(R, W)) as ex:
        for k, (v, st) in enumerate(ex.map(day, V, chunksize=4), 1):
            if st not in ("ok", "exists"):
                print(v, st, flush=True)
            if k % 60 == 0:
                print(f"  {k}/{len(V)}, {(time.time() - t0) / k:.2f} s per day", flush=True)
    print("== done", flush=True)


# ---------------------------------------------------------------- fit and score
ARMS = ("B1c", "K", "F", "F+")
RIDGE = 1.          # on standardised inputs, same for all arms


def rows(lead, truth):
    """Candidate boxes of every day: date, box, B1 log-odds, K and F inputs, truth; plus the daily Brier sums of the boxes outside."""
    from ero import grid
    S = np.load(C.PROCESSED / "s251" / "stages.npz")
    land = up(np.where(grid.land_mask(), 1., 0.)) >= .5
    V, I, Z, KX, FX, YY, B0, out = [], [], [], [], [], [], [], {}
    for v in sorted(int(p.stem) for p in DAY.glob("20*.npz") if "partial" not in p.stem):
        n = f"fin_{v}_{lead}"
        with np.load(DAY / f"{v}.npz") as q:
            if n not in S.files or f"F{lead}" not in q.files:
                continue
            y, k, f, w = q[truth], q[f"K{lead}"].astype(np.float32), q[f"F{lead}"].astype(np.float32), q[f"wet{lead}"]
        p = np.clip(S[n].astype(float), .001, .99)
        l = up(np.log(p / (1 - p)))
        ok = land & np.isfinite(l) & np.isfinite(k).all(0) & np.isfinite(f).all(0)
        b1 = 1 / (1 + np.exp(-l))
        c = ok & ((b1 >= .01) | (np.nan_to_num(w) >= 2.5))
        q = np.pad(p, ((0, 1), (0, 1)), mode="edge")
        ties = []
        for a in (0, 1):
            for b in (0, 1):
                i, j = (np.arange(NY) + a) // 2, (np.arange(NX) + b) // 2
                ties.append(q[np.ix_(i, j)])
        r = ok & ~c
        out[v] = (float(((b1[r] - y[r]) ** 2).sum()), int(r.sum()), int(y[r].sum()))
        m = np.flatnonzero(c)
        V.append(np.full(m.size, v)), I.append(m), Z.append(l.ravel()[m]), YY.append(y.ravel()[m])
        KX.append(k.reshape(len(k), -1)[:, m].T), FX.append(f.reshape(len(f), -1)[:, m].T), B0.append(np.stack(ties).reshape(4, -1)[:, m].T.astype(np.float32))
    return *map(np.concatenate, (V, I, Z, KX, FX, YY, B0)), out


def logit_fit(X, y, off, it=12):
    """Ridge logistic with an offset (Newton); X has the intercept in column 0."""
    b, R = np.zeros(X.shape[1]), np.full(X.shape[1], RIDGE)
    R[0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(off + X @ b, -30, 30)))
        w = (p * (1 - p)).astype(np.float32)
        s = np.linalg.solve((X.T * w) @ X + np.diag(R), X.T @ (y - p) - R * b)
        b += s
        if np.abs(s).max() < 1e-4:
            break
    return b


def fit(lead, truth):
    lead = int(lead)
    v, i, z, kx, fx, y, b0, out = rows(lead, truth)
    m = v // 100
    P = {"B1": 1 / (1 + np.exp(-z))}
    for arm in ARMS:
        X = np.column_stack([z] + {"B1c": [], "K": [kx], "F": [fx], "F+": [kx, fx]}[arm]).astype(np.float32)
        p = np.full(len(z), np.nan)
        for k in np.unique(m):
            tr = m != k
            a, s = X[tr].mean(0), X[tr].std(0) + 1e-6
            T = np.column_stack([np.ones(len(X), np.float32), (X - a) / s])
            b = logit_fit(T[tr], y[tr].astype(np.float32), z[tr])
            p[~tr] = 1 / (1 + np.exp(-(z[~tr] + T[~tr] @ b)))
        P[arm] = p
        print(arm, "done", flush=True)
    np.savez_compressed(D / f"fit_{lead}_{truth}.npz", v=v, i=i, y=y, b0=b0, out=np.array([[k, *o] for k, o in out.items()]), **{k.replace("+", "x"): x.astype(np.float32) for k, x in P.items()})


def score():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))
    N = ("B1", "B1c", "K", "F", "Fx")
    for lead in (1, 2, 3):
        for truth in ("ufvs", "flash"):
            q = np.load(D / f"fit_{lead}_{truth}.npz")
            v, y, o = q["v"], q["y"].astype(float), q["out"]
            days, d = np.unique(v, return_inverse=True)
            ob = dict(zip(o[:, 0].astype(int), o[:, 1:]))
            OUT, Nn = np.array([ob[int(k)][0] for k in days]), np.array([ob[int(k)][1] for k in days]) + np.bincount(d)
            br = {n: np.bincount(d, (q[n] - y) ** 2) + OUT for n in N}
            br["B0"] = np.bincount(d, ((q["b0"] - y[:, None]) ** 2).mean(1)) + OUT
            mon = days // 100 % 100
            warm = (mon >= 6) & (mon <= 9)
            t = np.array([dt.date(k // 10000, k // 100 % 100, k % 100).toordinal() for k in days]) // 3
            say(f"\nDay {lead}, truth {truth}: {len(days)} days ({warm.sum()} warm), {len(v)} boxes in the correction, {int(y.sum())} verified")
            for lab, s in (("all", np.ones(len(days), bool)), ("cool", ~warm), ("warm", warm)):
                say(f"  {lab:4s} Brier x1000: " + "  ".join(f"{n} {1000 * br[n][s].sum() / Nn[s].sum():.3f}" for n in ("B0", *N)))
                _, blk = np.unique(t[s], return_inverse=True)
                r = np.random.default_rng(0).integers(0, blk.max() + 1, (4000, blk.max() + 1))
                txt = []
                for a, b in (("F", "K"), ("Fx", "K"), ("F", "B1c"), ("K", "B1c"), ("B1", "B0")):
                    x, w = np.bincount(blk, (br[a] - br[b])[s]), np.bincount(blk, br[b][s])
                    g = -100 * x[r].sum(1) / w[r].sum(1)
                    txt.append(f"{a} vs {b} {-100 * x.sum() / w.sum():+.2f}% [{np.quantile(g, .025):+.2f}, {np.quantile(g, .975):+.2f}] P(worse) {np.mean(g < 0):.3f}")
                say("       gain: " + " | ".join(txt))
                k = s[d]
                for th in (.05, .15, .40):
                    c = []
                    for n in N:
                        g = q[n][k] >= th
                        h = (g & (y[k] > 0)).sum()
                        c.append(f"{n} {h / max(g.sum() + y[k].sum() + sum(ob[int(e)][2] for e in days[s]) - h, 1):.3f} ({int(g.sum())})")
                    say(f"       CSI at {th:.2f} (boxes): " + "  ".join(c))
    (C.OUTPUT / "s252_quarter.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"pull": pull, "build": build, "fit": fit, "score": score}[sys.argv[1]](*sys.argv[2:])
