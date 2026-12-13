"""MRMS FLASH CREST maximum unit streamflow per ERO day on the 0.5-degree grid (VALIDATION.md 171; evaluation-only truth).
Hourly snapshots 13Z .. 12Z (next day) of each ERO day from the public AWS archive (noaa-mrms-pds, from 2020-10); each
cell = max over its 1-km pixels and the 24 hours (m3/s/km2). Raw files are streamed, never stored.
    python -m scripts.crest_usf_pull START END [--workers 8]   -> data/processed/crest_usf/usf_<yyyymmdd>.npz (usf, n)
"""
import argparse
import datetime as dt
import gzip
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from ero import config as C, grid, mrms
from ero.gefs import _ECCODES_LOCK

OUT = C.PROCESSED / "crest_usf"
PROD = "FLASH_CREST_MAXUNITSTREAMFLOW_00.00"


def _reduce(v):
    k = int(round(C.RES / mrms.D))
    r0 = int(round((mrms.LAT0 - (C.LAT_MAX + C.RES / 2 - mrms.D / 2)) / mrms.D))
    c0 = int(round(((C.LON_MIN - C.RES / 2 + mrms.D / 2) - mrms.LON0) / mrms.D))
    b = v[r0:r0 + grid.NY * k, c0:c0 + grid.NX * k].reshape(grid.NY, k, grid.NX, k)
    return b.max(axis=(1, 3))


def one(d):
    out = OUT / f"usf_{d:%Y%m%d}.npz"
    if out.exists():
        return d, "exists"
    s = requests.Session()
    acc = np.full((grid.NY, grid.NX), -1.0, np.float32)
    n = 0
    t0 = dt.datetime(d.year, d.month, d.day, 12)
    for h in range(1, 25):
        t = t0 + dt.timedelta(hours=h)
        url = f"{mrms.BASE}/{PROD}/{t:%Y%m%d}/MRMS_{PROD}_{t:%Y%m%d-%H%M%S}.grib2.gz"
        r = None
        for _ in range(3):
            try:
                r = s.get(url, timeout=60)
                break
            except requests.RequestException:
                r = None
        if r is None or r.status_code != 200:
            continue
        with _ECCODES_LOCK:
            v = mrms._decode(gzip.decompress(r.content)).astype(np.float32)
        v[~np.isfinite(v)] = -1
        acc = np.maximum(acc, _reduce(v))
        n += 1
    if n == 0:
        return d, "no files"
    acc[acc < 0] = np.nan
    np.savez_compressed(out, usf=acc, n=n)
    return d, f"ok {n}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=dt.date.fromisoformat)
    ap.add_argument("end", type=dt.date.fromisoformat)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    days = [a.start + dt.timedelta(days=k) for k in range((a.end - a.start).days + 1)]
    bad = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for k, (d, st) in enumerate(ex.map(one, days), 1):
            bad += st == "no files" or (st.startswith("ok") and int(st.split()[1]) < 20)
            if k % 25 == 0 or st == "no files":
                print(f"[{k}/{len(days)}] {d} {st}; problems {bad}", flush=True)
    print(f"== DONE crest_usf: {len(days)} days, problems {bad}", flush=True)
