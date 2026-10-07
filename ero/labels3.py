"""v3 labels, consistent 2002 onward: Flood/Flash Flood reports OR Stage IV exceeding a scaled empirical 5-yr ARI
(6-h or 24-h), within 40 km. The per-region scale is calibrated so label coverage matches WPC's UFVS on a
calibration window (scripts/calibrate3.py); nothing from the test period is used.
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as C, grid, labels, stage4

LABELS3_PATH = C.PROCESSED / "labels3.npz"
RATIO_DIR = C.PROCESSED / "stage4_ratio"
RATIO_DIR.mkdir(parents=True, exist_ok=True)
BOX = 0.1  # degrees; exceedance pixels are aggregated to boxes before the 40-km neighborhood
MIN_RATIO = 0.4  # store boxes whose rain/ARI ratio is at least this (calibrated scales stay well above it)
DEFAULT_SCALE = {r: 1.0 for r in grid.REGIONS}


def _box_ratio(d):
    """Sparse (lat, lon, ratio) of 0.1-deg boxes: max over pixels of max(q24/ARI24, q6/ARI6) on ERO day d."""
    path = RATIO_DIR / f"r_{d:%Y%m%d}.npz"
    if path.exists():
        z = np.load(path)
        return z["lat"], z["lon"], z["ratio"]
    x = stage4.load_day(d)
    if x is None:
        return None
    a = np.load(stage4.ARI_PATH)
    geo = np.load(stage4.GEO_PATH)
    with np.errstate(all="ignore"):
        r = np.fmax(x[0] / np.maximum(a["q24"], 25.4), x[1] / np.maximum(a["q6"], 12.7))
    r = np.where(np.isfinite(r), r, 0)
    iy, ix = np.nonzero(r >= MIN_RATIO)
    lat = geo["lat"][iy, ix]
    lon = geo["lon"][iy, ix]
    lon = np.where(lon > 180, lon - 360, lon)
    bl, bo = np.round(lat / BOX) * BOX, np.round(lon / BOX) * BOX
    key = np.round(bl * 1000).astype(np.int64) * 10_000_000 + np.round(bo * 1000).astype(np.int64)
    order = np.argsort(-r[iy, ix])
    _, first = np.unique(key[order], return_index=True)
    sel = order[first]
    out = dict(lat=bl[sel].astype(np.float32), lon=bo[sel].astype(np.float32), ratio=r[iy, ix][sel].astype(np.float32))
    np.savez_compressed(path, **out)
    return out["lat"], out["lon"], out["ratio"]


def _ratio_job(d):
    _box_ratio(d)
    return d


def build_ratios(start, end, workers=10):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    days = [d for d in days if not (RATIO_DIR / f"r_{d:%Y%m%d}.npz").exists() and stage4.day_path(d).exists()]
    with ProcessPoolExecutor(workers) as pool:
        for k, _ in enumerate(pool.map(_ratio_job, days, chunksize=8), 1):
            if k % 500 == 0:
                print(f"  ratios {k}/{len(days)}", flush=True)


_REG_OF_BOX = {}


def st4_grid(d, scale):
    """(NY, NX) bool: within 40 km of a box whose ratio exceeds the region's scale; None if no Stage IV."""
    b = _box_ratio(d)
    if b is None:
        return None
    lat, lon, ratio = b
    reg = grid.region_of(lat, lon)
    thr = np.array([scale.get(r, 1.0) for r in reg]) if len(lat) else np.array([])
    hit = ratio > thr
    return grid.points_within(lat[hit], lon[hit])


def report_grids(years):
    paths = labels.download_storm_events(years)
    rep = labels.load_reports(paths)
    return {d.date(): g for d, g in rep.groupby("valid")}


def build(start, end, scale=None):
    scale = scale or DEFAULT_SCALE
    reps = report_grids(range(start.year, end.year + 1))
    dates, labs = [], []
    d = start
    while d <= end:
        st = st4_grid(d, scale)
        if st is not None:
            lab = st.astype(np.uint8) * 2
            g = reps.get(d)
            if g is not None:
                lab |= grid.points_within(g.lat.values, g.lon.values).astype(np.uint8)
            dates.append(int(d.strftime("%Y%m%d")))
            labs.append(lab)
        d += dt.timedelta(days=1)
    np.savez_compressed(LABELS3_PATH, dates=np.array(dates), labels=np.stack(labs), scale=str(scale))
    land = grid.land_mask()
    L = np.stack(labs)[:, land]
    print(f"labels3: {len(dates)} days, land rate any {(L > 0).mean():.4f} (reports {(L & 1 > 0).mean():.4f}, "
          f"Stage IV {(L & 2 > 0).mean():.4f})")


def load():
    z = np.load(LABELS3_PATH)
    return {int(d): (g > 0).astype(np.uint8) for d, g in zip(z["dates"], z["labels"])}
