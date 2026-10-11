"""HRRR feasibility sample: hourly APCP from the 18Z (day before), 00Z and 06Z extended runs covering one ERO Day 1
window (12Z D to 12Z D+1), fetched by byte range via the .idx files on AWS, reduced to 0.5-degree mean/max.
Prints bytes and seconds per day so the full 2014/2021+ pull can be estimated.  python -m scripts.hrrr_sample 2025-09-01 3
"""
import datetime as dt
import sys
import time

import eccodes
import numpy as np
import requests

from ero import config as C, grid
from scripts.href_capture import _cells, _reduce

BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{f:02d}.grib2"
OUT = C.PROCESSED / "hrrr_sample"
OUT.mkdir(parents=True, exist_ok=True)


def apcp_1h(session, t, f):
    """Bytes of the (f-1)-f hour APCP message, or None."""
    url = BASE.format(t=t, f=f)
    r = session.get(url + ".idx", timeout=60)
    if r.status_code != 200:
        return None
    lines = r.text.strip().splitlines()
    for k, ln in enumerate(lines):
        parts = ln.split(":")
        if parts[3] == "APCP" and parts[5].startswith(f"{f - 1}-{f} hour acc"):
            start = int(parts[1])
            end = int(lines[k + 1].split(":")[1]) - 1 if k + 1 < len(lines) else ""
            g = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            return g.content if g.status_code in (200, 206) else None
    return None


def day(d, session):
    v0 = dt.datetime(d.year, d.month, d.day, 12)
    out, nbytes, missing = {}, 0, 0
    for run in (v0 - dt.timedelta(hours=18), v0 - dt.timedelta(hours=12), v0 - dt.timedelta(hours=6)):
        hourly = []
        for vh in range(1, 25):
            f = int((v0 + dt.timedelta(hours=vh) - run).total_seconds() // 3600)
            b = apcp_1h(session, run, f)
            if b is None:
                missing += 1
                hourly.append(None)
                continue
            nbytes += len(b)
            g = eccodes.codes_new_from_message(b)
            try:
                flat, order = _cells(g)
                hourly.append(_reduce(eccodes.codes_get_values(g), flat, order))
            finally:
                eccodes.codes_release(g)
        ok = [h for h in hourly if h is not None]
        if ok:
            out[f"{run:%Y%m%d%H}_mean24"] = np.nansum([h[0] for h in ok], 0).astype(np.float32)
            out[f"{run:%Y%m%d%H}_max1h"] = np.nanmax([h[1] for h in ok], 0).astype(np.float32)
    np.savez_compressed(OUT / f"hrrr_{d:%Y%m%d}.npz", **out)
    return nbytes, missing


if __name__ == "__main__":
    d0, n = dt.date.fromisoformat(sys.argv[1]), int(sys.argv[2])
    s = requests.Session()
    tot_b, tot_t = 0, 0.0
    for k in range(n):
        d = d0 + dt.timedelta(days=k)
        t0 = time.time()
        b, miss = day(d, s)
        dtm = time.time() - t0
        tot_b += b
        tot_t += dtm
        print(f"{d}: {b / 1e6:.1f} MB in {dtm:.0f} s, {miss} hourly fields missing", flush=True)
    per = tot_b / n
    print(f"per day: {per / 1e6:.1f} MB, {tot_t / n:.0f} s -> 2021-09..2026-10 (~1850 d): {per * 1850 / 1e9:.0f} GB, "
          f"{tot_t / n * 1850 / 3600:.1f} h; 2014-08.. (~4450 d): {per * 4450 / 1e9:.0f} GB, {tot_t / n * 4450 / 3600:.1f} h")
