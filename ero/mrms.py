"""MRMS FLASH QPE exceedance (ARI and flash flood guidance) per ERO day -> UFVS-style observation labels.

For each 12Z-12Z day we sample the 2-minute FLASH products every few hours. Each file already holds the
max over 30-min..24-h windows ending at that time, so 3-hourly samples catch most exceedances. We OR the
exceedance masks over the day, then count exceeding 1-km pixels in 0.1-degree (10x10) boxes.
"""
import datetime as dt
import json
import os
import gzip
import time

import eccodes
import numpy as np
import requests

from . import config as C

BASE = "http://noaa-mrms-pds.s3.amazonaws.com/CONUS"
PRODUCTS = {
    "ari": ("FLASH_QPE_ARIMAX_00.00", 5.0),    # max recurrence interval (years) >= 5
    "ffg": ("FLASH_QPE_FFGMAX_00.00", 100.0),  # max QPE / flash flood guidance (%) >= 100
}
SAMPLE_HOURS = 3
BOX = 10  # 1-km pixels per box side (0.1 degree)
MIN_PIXELS = 30  # exceeding 1-km pixels per 10x10-km box; UFVS-like: WPC MRGL/SLGT verify ~16%/~30% (50 -> ~11%/~23%)
NJ, NI = 3500, 7000
LAT0, LON0, D = 54.995, -129.995, 0.01
BOX_LATS = LAT0 - (np.arange(NJ // BOX) * BOX + (BOX - 1) / 2) * D
BOX_LONS = LON0 + (np.arange(NI // BOX) * BOX + (BOX - 1) / 2) * D
OUT = C.PROCESSED / "mrms"
OUT.mkdir(parents=True, exist_ok=True)


def day_path(d):
    return OUT / f"mrms_{d:%Y%m%d}.npz"


def _fetch(prod, t, session):
    # files are nominally every 2 min; fall back to neighbouring times if one is missing
    for off in (0, 2, -2, 4, -4, 6):
        tt = t + dt.timedelta(minutes=off)
        url = f"{BASE}/{prod}/{tt:%Y%m%d}/MRMS_{prod}_{tt:%Y%m%d-%H%M%S}.grib2.gz"
        for k in range(3):
            try:
                r = session.get(url, timeout=60)
                break
            except requests.RequestException:
                time.sleep(2 ** k)
        else:
            continue
        if r.status_code == 200:
            return gzip.decompress(r.content)
    return None


def _decode(msg):
    h = eccodes.codes_new_from_message(msg)
    try:
        v = eccodes.codes_get_values(h).reshape(eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni"))
        if eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees") < 0:
            v = v[::-1]
    finally:
        eccodes.codes_release(h)
    return v


def process_day(d):
    path = day_path(d)
    if path.exists():
        return path, None
    session = requests.Session()
    start = dt.datetime(d.year, d.month, d.day, 12)
    times = [start + dt.timedelta(hours=SAMPLE_HOURS * k) for k in range(1, 24 // SAMPLE_HOURS + 1)]
    out = {}
    for name, (prod, thr) in PRODUCTS.items():
        exceed = np.zeros((NJ, NI), bool)
        n = 0
        for t in times:
            msg = _fetch(prod, t, session)
            if msg is None:
                continue
            exceed |= _decode(msg) >= thr
            n += 1
        out[name] = exceed.reshape(NJ // BOX, BOX, NI // BOX, BOX).sum((1, 3)).astype(np.uint8)
        out[f"n_{name}"] = n
    if out["n_ari"] == 0 and out["n_ffg"] == 0:
        return path, "no files"
    np.savez_compressed(path, **out)
    return path, None


def download_range(start, end, workers=12):
    from concurrent.futures import ProcessPoolExecutor

    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    days = [d for d in days if not day_path(d).exists()]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for k, (path, err) in enumerate(pool.map(process_day, days), 1):
            if err:
                print(f"{path.stem}: {err}", flush=True)
            if k % 50 == 0:
                print(f"[{k}/{len(days)}] {time.time() - t0:.0f}s", flush=True)


# --- Antecedent observed rainfall (predictor): MRMS multi-sensor QPE ending 00Z on the init date ---
ANTE = {"q24": "MultiSensor_QPE_24H_Pass2_00.00", "q72": "MultiSensor_QPE_72H_Pass2_00.00"}
def ante_path(d):
    return OUT / f"ante_{d:%Y%m%d}.npz"


def process_antecedent(d):
    from . import grid

    path = ante_path(d)
    if path.exists():
        return path, None
    session = requests.Session()
    t = dt.datetime(d.year, d.month, d.day, 0)
    # 1-km pixels align with the 0.5-degree cells in 50x50 blocks: row/col 475 is the top-left edge of cell (0, 0)
    k = int(round(C.RES / D))
    r0 = int(round((LAT0 - (C.LAT_MAX + C.RES / 2 - D / 2)) / D))
    c0 = int(round(((C.LON_MIN - C.RES / 2 + D / 2) - LON0) / D))
    out = {}
    for name, prod in ANTE.items():
        msg = _fetch(prod, t, session)
        if msg is None:
            return path, f"missing {name}"
        v = _decode(msg)[r0:r0 + grid.NY * k, c0:c0 + grid.NX * k].astype(np.float32)
        v[v < 0] = np.nan
        b = v.reshape(grid.NY, k, grid.NX, k)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            out[f"{name}_mean"] = np.nanmean(b, axis=(1, 3)).astype(np.float32)
            out[f"{name}_max"] = np.nanmax(b, axis=(1, 3)).astype(np.float32)
    np.savez_compressed(path, **out)
    return path, None


def antecedent_range(start, end, workers=12):
    from concurrent.futures import ProcessPoolExecutor

    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    days = [d for d in days if not ante_path(d).exists()]
    with ProcessPoolExecutor(workers) as pool:
        for k, (path, err) in enumerate(pool.map(process_antecedent, days), 1):
            if err:
                print(f"{path.stem}: {err}", flush=True)
            if k % 100 == 0:
                print(f"[{k}/{len(days)}] antecedent", flush=True)


def load_antecedent(d):
    path = ante_path(d)
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def antecedent(d):
    """Live: (observed rain before the forecast, None), or (missing values, reason) when the files cannot be had. The trees take
    missing values; until 2026-12-24 one missing file stopped the whole overnight run."""
    from . import grid

    try:
        err = process_antecedent(d)[1]
    except Exception as e:
        err = str(e)[:150]
    a = load_antecedent(d)
    if a is not None:
        return a, None
    return {f"{n}_{s}": np.full((grid.NY, grid.NX), np.nan, np.float32) for n in ANTE for s in ("mean", "max")}, err or "no file"


# Per-region thresholds (scripts/calibrate_to_ufvs.py): label coverage matched to WPC's UFVS per region on 522
# overlapping days (Jun 2024-Dec 2025). Earlier version (calibrate_regions.py) matched WPC MRGL/SLGT hit rates
# rates in every region as CONUS-wide at MIN_PIXELS (post-2/11/2022 days, Flood+Flash Flood reports).
REGION_MIN_PIXELS = {"PCST": 40, "SW": 80, "ROCK": 65, "NGP": 65, "SGP": 30, "MDWST": 50, "SE": 30, "NE": 50}
if os.environ.get("ERO_MRMS_PIXELS_JSON"):  # experiment override
    REGION_MIN_PIXELS = json.loads(open(os.environ["ERO_MRMS_PIXELS_JSON"]).read())


def _box_thresholds():
    from . import grid
    lon2, lat2 = np.meshgrid(BOX_LONS, BOX_LATS)
    reg = grid.region_of(lat2, lon2)
    return np.vectorize(lambda r: REGION_MIN_PIXELS.get(r, MIN_PIXELS))(reg)


_BOX_THR = None


def load_day_boxes(d):
    """(lat, lon) of boxes exceeding ARI and FFG thresholds for valid date d, or None if no MRMS data."""
    path = day_path(d)
    if not path.exists():
        return None
    global _BOX_THR
    if _BOX_THR is None:
        _BOX_THR = _box_thresholds()
    z = np.load(path)
    res = {}
    for name in PRODUCTS:
        iy, ix = np.nonzero(z[name] >= _BOX_THR)
        res[name] = (BOX_LATS[iy], BOX_LONS[ix])
    return res
