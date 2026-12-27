"""Evidence the western rules of PP v5.5 need (VALIDATION 293), for the live builder (scripts/pp_live.py) and the archive (scripts/s293_pp_v55.py):
which serious reports stand by themselves, and which Pacific Northwest boxes were under a rain-caused areal flood warning. The rules are in s124_pp.pp_v5."""
import datetime as dt
import io
import os
import time
import zipfile

import numpy as np

from ero import config as C, grid
from scripts.lsr_serious import several

L = grid.land_mask()
D = C.PROCESSED / "s293"      # v5.5 on the archive: days.npz (s293_pp_v55 build), fall.npz (2026-10-14 on, s293_pp_v55 fall)
PNW = (grid.LAT2D >= 41.5) & (grid.LON2D <= -117) & L
CAUSES = ("ER", "RS")     # VTEC cause: excessive rainfall, rain and snowmelt
_T = {}


def archive():
    """{valid (int): PP v5.5 grid} for the archive days outside 2025-07-02 to 2026-09-30, whose maps come from s124_pp.pp_backtest (same rules, its own report layer).
    v5.6 (VALIDATION 299): the days of s299/high.npz replace theirs; PP_TRUTH=v55 leaves them out. PP_TRUTH=v54 or old: empty, so the scoring scripts fall back to v5.4."""
    if os.environ.get("PP_TRUTH") in ("v54", "old"):
        return {}
    out = {}
    for f, k in ((D / "days.npz", "new"), (D / "fall.npz", "cat"), (C.PROCESSED / "s299" / "high.npz", "cat")):
        if f.exists() and not (f.stem == "high" and os.environ.get("PP_TRUTH") == "v55"):
            with np.load(f) as z:
                out.update((v, c) for v, c in zip(z["v"].tolist(), z[k]) if not 20250702 <= v <= 20260930)
    return out


def evidence():
    """{valid (int): dict(firm, areal, spots)} for s124_pp.pp_v5 on the archive days of s293_pp_v55 build; empty with PP_TRUTH=v54 or old, no spots with v55."""
    f = D / "days.npz"
    if os.environ.get("PP_TRUTH") in ("v54", "old") or not f.exists():
        return {}
    P, new = {}, os.environ.get("PP_TRUTH") != "v55"
    if new:      # v5.6 (VALIDATION 299): where the serious reports were
        import pandas as pd
        r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet", columns=["eroday", "cause", "sev", "lat", "lon"])
        r = r[r.cause.isin(["flash_rain", "flood_rain"]) & (r.sev == 2)]
        P = {int(v): (g.lat.values.astype(float), g.lon.values.astype(float)) for v, g in r.groupby("eroday")}
    E = (np.zeros(0), np.zeros(0))
    with np.load(f) as z:
        return {v: dict(firm=a, areal=b, spots=P.get(v, E) if new else None) for v, a, b in zip(z["v"].tolist(), z["firm"].astype(bool), z["fa"].astype(bool))}


def pair_points(lat, lon):
    """True for each serious report with another one at a different spot 1.5 to 40 km away."""
    if len(lat) < 2:
        return np.zeros(len(lat), bool)
    x = grid.to_xyz(np.asarray(lat, float), np.asarray(lon, float)) * 6371.0
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    return ((d >= 1.5) & (d <= 40)).any(1)


def firm(lat, lon, remark):
    """Boxes of the serious reports that stand by themselves: another one near by, or several rescues / homes / an evacuation in the report."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    k = pair_points(lat, lon) | np.array([several(t) for t in remark], bool)
    return grid.points_within(lat[k], lon[k]) & L if k.any() else np.zeros_like(L)


def areal(records, d0, d1):
    """{ERO day (int): boxes} from (record, shape) pairs of FA.W polygons. A warning counts on the ERO day that holds most of it and on any other day with
    12 hours or more of it. Before the rain check."""
    from shapely import STRtree, box
    from shapely.geometry import shape
    from shapely.validation import make_valid
    t, idx, out = (lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")), np.flatnonzero(PNW.ravel()), {}
    if "boxes" not in _T:
        _T["boxes"] = STRtree([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel()[idx], grid.LON2D.ravel()[idx])])
    for r, s in records:
        if r["HV_CAUSE"] not in CAUSES:
            continue
        b, e = t(r["POLY_BEG"]), t(r["POLY_END"])
        d, ov = (b - dt.timedelta(hours=12)).date(), {}
        while dt.datetime.combine(d, dt.time(12)) < e:
            w = dt.datetime.combine(d, dt.time(12))
            ov[int(f"{d:%Y%m%d}")] = (min(e, w + dt.timedelta(days=1)) - max(b, w)).total_seconds() / 3600
            d += dt.timedelta(days=1)
        if not ov:
            continue
        hit = idx[_T["boxes"].query(make_valid(shape(s.__geo_interface__)), predicate="intersects")]
        for k, h in ov.items():
            if len(hit) and h > 0 and d0 <= k <= d1 and (h >= 12 or h == max(ov.values())):
                out.setdefault(k, np.zeros(L.shape, bool)).ravel()[hit] = True
    return out


def wet(day):
    """Pacific Northwest boxes with 1 inch or more of Stage IV within 25 km of the centre on an ERO day (int); None without the file."""
    from scipy.spatial import cKDTree
    from ero import stage4
    f = C.PROCESSED / "stage4" / f"st4_{day}.npz"
    if not f.exists():
        return None
    iy, ix = np.nonzero(PNW)
    if "near" not in _T:
        geo = np.load(stage4.GEO_PATH)
        lon = np.where(geo["lon"] > 180, geo["lon"] - 360, geo["lon"]).ravel()
        _T["near"] = cKDTree(grid.to_xyz(geo["lat"].ravel(), lon)).query_ball_point(grid.to_xyz(grid.LAT2D[iy, ix], grid.LON2D[iy, ix]), 25 / 6371.0)
    q, g = np.load(f)["q24"].astype(np.float32).ravel(), np.zeros(L.shape, bool)
    g[iy, ix] = [len(j) > 0 and np.nanmax(np.append(q[j], -1)) >= 25.4 for j in _T["near"]]
    return g


def fetch(valids):
    """{ERO day (int): boxes} for the given dates from IEM (areal flood warnings, storm-based polygons), rain check applied; a day without Stage IV gets none."""
    import requests
    import shapefile
    from scripts.live_twotruth import IEM
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    a = dt.datetime.combine(min(valids), dt.time(0)) - dt.timedelta(days=5)      # long warnings start days before
    b = min(now, dt.datetime.combine(max(valids), dt.time(12)) + dt.timedelta(days=1))
    for k in range(3):
        try:
            r = requests.get(IEM, params=dict(accept="shapefile", sts=f"{a:%Y-%m-%dT%H:%MZ}", ets=f"{b:%Y-%m-%dT%H:%MZ}", limitps=1, phenomena="FA", significance="W", limit1=1), timeout=(20, 600))
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            break
        except Exception as ex:
            print(f"IEM areal flood warnings attempt {k}: {ex}", flush=True)
            if k == 2:
                raise
            time.sleep(30 * (k + 1))
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    rd = shapefile.Reader(**{x: io.BytesIO(z.read(f"{stem}.{x}")) for x in ("shp", "dbf", "shx")})
    names = [f[0] for f in rd.fields[1:]]
    rec = ((dict(zip(names, s.record)), s.shape) for s in rd.iterShapeRecords())
    g = areal(((q, s) for q, s in rec if q["PHENOM"] == "FA" and q["SIG"] == "W" and q["GTYPE"] == "P"), *(int(f"{v:%Y%m%d}") for v in (min(valids), max(valids))))
    return {k: x & w for k, x in g.items() if (w := wet(k)) is not None}
