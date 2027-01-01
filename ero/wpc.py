"""WPC's issued Excessive Rainfall Outlooks (from the IEM archive), rasterized to our grid as a baseline."""
import zipfile

import numpy as np
import requests
import shapefile
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from . import config as C, grid

IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/outlooks.py"
WPC_PATH = C.PROCESSED / "wpc_ero.npz"


def download(years, days=(1, 2, 3)):
    paths = []
    for y in years:
        path = C.RAW / (f"wpc_ero_{y}.zip" if tuple(days) == (1, 2, 3) else f"wpc_ero_{y}_d{min(days)}{max(days)}.zip")
        if not path.exists():
            print(f"downloading WPC EROs {y}")
            params = dict(year1=y, month1=1, day1=1, hour1=0, minute1=0,
                          year2=y + 1, month2=1, day2=1, hour2=0, minute2=0,
                          type="E", d=list(days), geom="geom_layers")
            r = requests.get(IEM, params=params, timeout=900)
            r.raise_for_status()
            path.write_bytes(r.content)
        paths.append(path)
    return paths


def build(years, days=(1, 2, 3), out=None):
    """Grid of max ERO category (0 none .. 4 HIGH) for each (valid date, day) of the 08Z issuance."""
    grids = {}
    for path in download(years, days):
        z = zipfile.ZipFile(path)
        stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
        r = shapefile.Reader(shp=z.open(stem + ".shp"), dbf=z.open(stem + ".dbf"), shx=z.open(stem + ".shx"))
        for sr in r.iterShapeRecords():
            rec = sr.record
            if rec["CYCLE"] != C.WPC_CYCLE or rec["CATEGORY"] != "CATEGORICAL" or rec["THRESHOLD"] not in C.ERO_LEVELS:
                continue
            key = (int(rec["ISSUE"][:8]), int(rec["DAY"]))
            g = grids.setdefault(key, np.zeros((grid.NY, grid.NX), np.uint8))
            inside = contains_xy(make_valid(shape(sr.shape.__geo_interface__)), grid.LON2D, grid.LAT2D)
            g[inside] = np.maximum(g[inside], C.ERO_LEVELS[rec["THRESHOLD"]])
    keys = sorted(grids)
    np.savez_compressed(out or WPC_PATH, valid=np.array([k[0] for k in keys]), day=np.array([k[1] for k in keys]),
                        cat=np.stack([grids[k] for k in keys]), years=np.array(years))
    print(f"WPC EROs: {len(keys)} (valid date, day) outlooks rasterized")


WPC15_PATH = C.PROCESSED / "wpc_ero_d15.npz"


def load(path=None):
    import os
    z = np.load(path or os.environ.get("ERO_WPC_PATH") or WPC_PATH)
    return {(int(v), int(d)): g for v, d, g in zip(z["valid"], z["day"], z["cat"])}, set(z["years"].tolist())


def boxes_of(geom):
    """Boxes whose center is in the outlook area. A separate piece so small that it holds no center at all marks the land box
    nearest to its middle (at most half a degree away); the small High of 2026-12-31 was missing on the site without this."""
    g = make_valid(geom)
    inside = contains_xy(g, grid.LON2D, grid.LAT2D)
    for part in getattr(g, "geoms", [g]):
        if part.area > 0 and not contains_xy(part, grid.LON2D, grid.LAT2D).any():
            c = part.centroid
            far = np.where(grid.land_mask(), np.hypot(grid.LON2D - c.x, grid.LAT2D - c.y), np.inf)
            if far.min() <= 0.5:
                inside.flat[far.argmin()] = True
    return inside


def issued_all(init_date):
    """{(cycle, day): category grid} for every WPC issuance (08Z, 16Z, 20Z, 01Z, ... as IEM has them) dated init_date;
    the latest version of each (cycle, day) when WPC reissued it."""
    import datetime as dt
    import io
    nxt = init_date + dt.timedelta(days=1)
    r = requests.get(IEM, params=dict(year1=init_date.year, month1=init_date.month, day1=init_date.day, hour1=0, minute1=0,
                                      year2=nxt.year, month2=nxt.month, day2=nxt.day, hour2=0, minute2=0,
                                      type="E", d=[1, 2, 3, 4, 5], geom="geom_layers"), timeout=300)
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile:
        return None
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    rd = shapefile.Reader(shp=z.open(stem + ".shp"), dbf=z.open(stem + ".dbf"), shx=z.open(stem + ".shx"))
    latest = {}  # a reissued outlook (same cycle and day, later PRODISS) replaces the earlier version, never merged with it
    for rec in rd.iterRecords():
        k = (int(rec["CYCLE"]), int(rec["DAY"]))
        latest[k] = max(latest.get(k, ""), rec["PRODISS"])
    out = {}
    for sr in rd.iterShapeRecords():
        rec = sr.record
        key = (int(rec["CYCLE"]), int(rec["DAY"]))
        if rec["PRODISS"] != latest[key]:
            continue
        g = out.setdefault(key, np.zeros((grid.NY, grid.NX), np.uint8))
        if rec["THRESHOLD"] in C.ERO_LEVELS:
            inside = boxes_of(shape(sr.shape.__geo_interface__))
            g[inside] = np.maximum(g[inside], C.ERO_LEVELS[rec["THRESHOLD"]])
    return out


def archive_cycles(init_date):
    """Save every issuance of init_date to data/processed/wpc_cycles/wpc_<YYYYMMDD>.npz (keys c<cycle>_d<day>)."""
    d = C.PROCESSED / "wpc_cycles"
    d.mkdir(parents=True, exist_ok=True)
    got = issued_all(init_date)
    if not got:
        return None
    p = d / f"wpc_{init_date:%Y%m%d}.npz"
    np.savez_compressed(p, **{f"c{c:02d}_d{day}": g for (c, day), g in got.items()})
    return sorted({c for c, _ in got})


def issued_for(init_date, cycle=C.WPC_CYCLE):
    """{day: category grid} for WPC's issuance on init_date (fetched fresh from IEM; None if unavailable)."""
    import datetime as dt
    import io
    nxt = init_date + dt.timedelta(days=1)
    r = requests.get(IEM, params=dict(year1=init_date.year, month1=init_date.month, day1=init_date.day, hour1=0, minute1=0,
                                      year2=nxt.year, month2=nxt.month, day2=nxt.day, hour2=0, minute2=0,
                                      type="E", d=[1, 2, 3, 4, 5], geom="geom_layers"), timeout=300)
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile:
        return None
    out = {d: np.zeros((grid.NY, grid.NX), np.uint8) for d in (1, 2, 3, 4, 5)}
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    rd = shapefile.Reader(shp=z.open(stem + ".shp"), dbf=z.open(stem + ".dbf"), shx=z.open(stem + ".shx"))
    for sr in rd.iterShapeRecords():
        rec = sr.record
        if rec["CYCLE"] == cycle and rec["THRESHOLD"] in C.ERO_LEVELS and rec["DAY"] in out:
            inside = contains_xy(make_valid(shape(sr.shape.__geo_interface__)), grid.LON2D, grid.LAT2D)
            g = out[rec["DAY"]]
            g[inside] = np.maximum(g[inside], C.ERO_LEVELS[rec["THRESHOLD"]])
    return out  # a cycle with no polygons simply has no risk areas
