"""Precipitation type per ERO day from MRMS: how much of each 0.1-degree box's precipitation fell as snow.

Stage IV counts melted snow and ice as liquid, so heavy snow can exceed FFG/ARI without any flooding. For each
12Z-12Z day we read the 24 hourly MRMS multi-sensor QPE files (Pass 2, gauge-corrected) and the PrecipFlag file at
the middle of each hour, and sum QPE over all pixels and over pixels flagged as snow, per 0.1-degree box.
MRMS archive on AWS: Oct 2020 onward. Earlier training years need a model-based phase estimate.
"""
import datetime as dt
import gzip
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import requests

from . import config as C
from .mrms import BOX, NI, NJ, _decode

BASE = "http://noaa-mrms-pds.s3.amazonaws.com/CONUS"
QPE = "MultiSensor_QPE_01H_Pass2_00.00"
FLAG = "PrecipFlag_00.00"
TSFC = "Model_SurfaceTemp_00.50"  # MRMS model (RAP) surface temperature, deg C; -999 missing
SNOW = 3  # PrecipFlag: 0 none, 1 warm stratiform rain, 3 snow, 6 convective rain, 7 rain + hail, 10 cool stratiform
OUT = C.PROCESSED / "ptype"
OUT.mkdir(parents=True, exist_ok=True)


def day_path(d):
    return OUT / f"ptype_{d:%Y%m%d}.npz"


def _get(prod, t, session, offsets=(0,)):
    for off in offsets:
        tt = t + dt.timedelta(minutes=off)
        url = f"{BASE}/{prod}/{tt:%Y%m%d}/MRMS_{prod}_{tt:%Y%m%d-%H%M%S}.grib2.gz"
        r = None
        for k in range(6):  # retry network errors and S3 throttling (503 "SlowDown") with backoff
            try:
                r = session.get(url, timeout=60)
                if r.status_code < 500:
                    break
            except requests.RequestException:
                pass
            time.sleep(min(30, 2 ** k))
        if r is not None and r.status_code == 200:
            try:
                return _decode(gzip.decompress(r.content))
            except Exception:  # a few archived files are corrupt: treat as missing and try the next time offset
                continue
    return None


def _boxsum(a):
    return a.reshape(NJ // BOX, BOX, NI // BOX, BOX).sum(axis=(1, 3), dtype=np.float64).astype(np.float32)


def process_day(d):
    """Returns (path, None) or (None, reason). Days with fewer than 20 usable hours are not written."""
    try:
        return _process_day(d)
    except Exception as e:  # never let one bad day kill the whole run
        return None, f"{type(e).__name__}: {e}"[:200]


def _process_day(d):
    path = day_path(d)
    if path.exists():
        return path, None
    session = requests.Session()
    start = dt.datetime(d.year, d.month, d.day, 12)
    tot = np.zeros((NJ // BOX, NI // BOX), np.float32)
    snow = np.zeros_like(tot)
    typed = np.zeros_like(tot)  # QPE where PrecipFlag gives a type (a flag of 0 under nonzero QPE = unknown)
    frozen = np.zeros_like(tot)  # snow, plus typed "rain" at a surface temperature <= 0 C (freezing rain / sleet)
    flag_counts = np.zeros(128, np.int64)
    n = 0
    for h in range(1, 25):
        t = start + dt.timedelta(hours=h)
        q = _get(QPE, t, session)
        f = _get(FLAG, t - dt.timedelta(minutes=30), session, offsets=(0, 2, -2, 4, -4))
        ts = _get(TSFC, t - dt.timedelta(minutes=30), session, offsets=(0, 30, -30))
        if q is None or f is None or ts is None:
            continue
        q = np.where(q > 0, q, 0).astype(np.float32)  # missing (-3) and no-coverage values -> 0
        fi = np.rint(f).astype(np.int64)
        flag_counts += np.bincount(np.clip(fi[q > 0], 0, 127), minlength=128)
        tot += _boxsum(q)
        snow += _boxsum(np.where(fi == SNOW, q, 0))
        typed += _boxsum(np.where(fi > 0, q, 0))
        frozen += _boxsum(np.where((fi == SNOW) | ((fi > 0) & (ts > -900) & (ts <= 0.0)), q, 0))
        n += 1
    if n < 20:
        return None, f"only {n}/24 hours"
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, qpe_mm=tot / BOX ** 2, snow_mm=snow / BOX ** 2, typed_mm=typed / BOX ** 2,
                        frozen_mm=frozen / BOX ** 2, hours=n,
                        flag_counts=flag_counts)
    tmp.replace(path)
    return path, None


def download_range(start, end, workers=6):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    days = [d for d in days if not day_path(d).exists()]
    print(f"ptype: {len(days)} days to process", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for k, (d, (p, err)) in enumerate(zip(days, ex.map(process_day, days)), 1):
            print(f"[{k}/{len(days)}] ptype {d} {'ok' if p else 'FAILED: ' + err}", flush=True)


def load(d):
    p = day_path(d)
    if not p.exists():
        return None
    with np.load(p) as z:
        return z["qpe_mm"], z["snow_mm"], z["typed_mm"], z["frozen_mm"]


def frozen_fraction(d, min_typed_mm=1.0):
    """(NJ/10, NI/10) share of typed precipitation that fell frozen (snow, sleet or freezing rain); NaN where there
    was too little typed precipitation to say."""
    x = load(d)
    if x is None:
        return None
    _, _, typed, frozen = x
    return np.where(typed >= min_typed_mm, frozen / np.maximum(typed, 1e-6), np.nan)
