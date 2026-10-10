"""WPC national 5-km flash flood guidance mosaic (6-hourly GRIB2, Oct 2024 onward) -> 0.5-degree cell summaries.

Source: https://ftp-wpc.ncep.noaa.gov/workoff/ffg/5kmffg_YYYYMMDDHH.grb2 (1-, 3-, 6- and partial 12-h FFG, mm).
The 00Z file posts ~05:30Z, before the 08Z ERO issuance. Per 0.5-degree cell: median and 25th percentile of the
5-km values inside the cell (land only), for 1-, 3- and 6-h guidance.
"""
import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor

import eccodes
import numpy as np
import requests

from . import config as C, grid

URL = "https://ftp-wpc.ncep.noaa.gov/workoff/ffg/5kmffg_{t:%Y%m%d%H}.grb2"
RAW = C.RAW / "ffg"
OUT = C.PROCESSED / "ffg"
RAW.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
DURS = {"0-1": "ffg1", "0-3": "ffg3", "0-6": "ffg6"}


def raw_path(t):
    return RAW / f"5kmffg_{t:%Y%m%d%H}.grb2"


def out_path(d):
    return OUT / f"ffg_{d:%Y%m%d}.npz"


def download(t):
    p = raw_path(t)
    if p.exists() and p.stat().st_size > 100_000:
        return p
    for k in range(4):
        try:
            r = requests.get(URL.format(t=t), timeout=120)
        except requests.RequestException:
            time.sleep(2 ** k)
            continue
        if r.status_code == 200 and len(r.content) > 100_000:
            tmp = p.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(p)
            return p
        if r.status_code == 404:
            return None
        time.sleep(2 ** k)
    return None


_IDX = {}


def _cell_index(h):
    key = (eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj"))
    if key not in _IDX:
        lats = eccodes.codes_get_array(h, "latitudes")
        lons = eccodes.codes_get_array(h, "longitudes")
        lons = np.where(lons > 180, lons - 360, lons)
        iy = np.rint((grid.LATS[0] - lats) / C.RES).astype(int)
        ix = np.rint((lons - grid.LONS[0]) / C.RES).astype(int)
        ok = (iy >= 0) & (iy < grid.NY) & (ix >= 0) & (ix < grid.NX)
        flat = np.where(ok, iy.clip(0, grid.NY - 1) * grid.NX + ix.clip(0, grid.NX - 1), -1)
        _IDX[key] = flat
    return _IDX[key]


def process_day(d, hour=0):
    """0.5-degree FFG summaries from the HHZ file of date d (default 00Z). Returns the output path or None."""
    p = out_path(d)
    if p.exists():
        return p
    raw = download(dt.datetime(d.year, d.month, d.day, hour))
    if raw is None:
        return None
    out = {}
    with open(raw, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                step = eccodes.codes_get(h, "stepRange")
                if step not in DURS:
                    continue
                v = eccodes.codes_get_values(h)
                flat = _cell_index(h)
                ok = (flat >= 0) & (v > 0) & (v < 2000)
                med = np.full(grid.NY * grid.NX, np.nan, np.float32)
                q25 = np.full(grid.NY * grid.NX, np.nan, np.float32)
                order = np.argsort(flat[ok], kind="stable")
                cells, vals = flat[ok][order], v[ok][order]
                bounds = np.flatnonzero(np.diff(cells)) + 1
                for c, chunk in zip(cells[np.r_[0, bounds]], np.split(vals, bounds)):
                    med[c] = np.median(chunk)
                    q25[c] = np.percentile(chunk, 25)
                out[DURS[step]] = med.reshape(grid.NY, grid.NX)
                out[DURS[step] + "_q25"] = q25.reshape(grid.NY, grid.NX)
            finally:
                eccodes.codes_release(h)
    if not out:
        return None
    tmp = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(p)
    return p


def process_range(start, end, workers=4):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    with ThreadPoolExecutor(workers) as ex:  # downloads in parallel; eccodes decoding is not thread-safe here
        list(ex.map(lambda d: download(dt.datetime(d.year, d.month, d.day)), [d for d in days if not out_path(d).exists()]))
    res = [process_day(d) for d in days]
    ok = sum(r is not None for r in res)
    print(f"FFG days processed: {ok}/{len(days)}; missing: {[str(d) for d, r in zip(days, res) if r is None][:20]}")
    return res


def load(d):
    p = out_path(d)
    return dict(np.load(p)) if p.exists() else None
