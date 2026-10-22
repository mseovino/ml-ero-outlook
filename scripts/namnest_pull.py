"""Poor man's HREF, data: NAM CONUS nest (3 km) time-lagged set for each ERO Day 1 window (12Z D to 12Z D+1), the
non-HRRR half of what HREF combines (HiResW ARW/FV3 are not archived publicly).

Runs: 00Z D, 18Z D-1, 12Z D-1 (12/18/24 h before 12Z D); the nest's APCP buckets reset every 3 h, so the 8 records
ending 15Z D .. 12Z D+1 are fetched by byte range via the AWS .idx files (s3://noaa-nam-pds, from 2021-09-16) and
reduced to 0.5-degree cell mean and max as scripts.hrrr_pull. Output data/processed/namnest/nam_d1_<D>.npz:
  "<run>_mean", "<run>_max": (8, NY, NX) float16, 3-hourly; "missing": 3-h fields not found.
Resumable (skips existing days), atomic writes.
    python -m scripts.namnest_pull 2021-09-16 2026-10-10 [workers]
"""
import datetime as dt
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from ero import config as C, grid

OUT = C.PROCESSED / "namnest"
LAGS = tuple(int(x) for x in os.environ.get("NAMNEST_LAGS", "12,18,24").split(","))
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://noaa-nam-pds.s3.amazonaws.com/nam.{t:%Y%m%d}/nam.t{t:%H}z.conusnest.hiresf{f:02d}.tm00.grib2"


def out_path(d):
    return OUT / f"nam_d1_{d:%Y%m%d}.npz"


def apcp_3h(session, t, f):
    from scripts.hrrr_pull import _get
    url = BASE.format(t=t, f=f)
    r = _get(session, url + ".idx")
    if r is None:
        return None
    lines = r.text.strip().splitlines()
    for k, ln in enumerate(lines):
        parts = ln.split(":")
        if len(parts) > 5 and parts[3] == "APCP" and parts[5].startswith(f"{f - 3}-{f} hour acc"):
            start = int(parts[1])
            end = int(lines[k + 1].split(":")[1]) - 1 if k + 1 < len(lines) else ""
            g = _get(session, url, {"Range": f"bytes={start}-{end}"})
            return g.content if g is not None else None
    return None


def one_day(d):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    p = out_path(d)
    if p.exists():
        return d, "exists", 0
    s = requests.Session()
    v0 = dt.datetime(d.year, d.month, d.day, 12)
    out, missing = {}, 0
    for run in (v0 - dt.timedelta(hours=h) for h in LAGS):
        mean = np.full((8, grid.NY, grid.NX), np.nan, np.float32)
        mx = np.full((8, grid.NY, grid.NX), np.nan, np.float32)
        for k in range(8):
            f = int((v0 + dt.timedelta(hours=3 * (k + 1)) - run).total_seconds() // 3600)
            b = apcp_3h(s, run, f)
            if b is None:
                missing += 1
                continue
            g = eccodes.codes_new_from_message(b)
            try:
                flat, order = _cells(g)
                mean[k], mx[k] = _reduce(eccodes.codes_get_values(g), flat, order)
            finally:
                eccodes.codes_release(g)
        out[f"{run:%Y%m%d%H}_mean"] = mean.astype(np.float16)
        out[f"{run:%Y%m%d%H}_max"] = mx.astype(np.float16)
    if missing == 8 * len(LAGS):
        return d, "FAILED (no data)", missing
    part = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(part, missing=missing, **out)
    part.replace(p)
    return d, "ok", missing


def main(days, workers=8):
    todo = [d for d in days if not out_path(d).exists()]
    print(f"NAM nest pull: {len(days)} days, {len(todo)} to do", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(one_day, d) for d in todo]
        for fu in as_completed(futs):
            try:
                d, st, miss = fu.result()
            except Exception as e:
                print(f"FAILED worker error: {e}", flush=True)
                continue
            n += 1
            if st != "ok" or miss:
                print(f"{d}: {st} ({miss} 3-h fields missing)", flush=True)
            if n % 50 == 0:
                rate = (time.time() - t0) / n
                print(f"  {n}/{len(todo)} done, {rate:.1f} s/day, ETA {rate * (len(todo) - n) / 3600:.1f} h", flush=True)
    print("== NAM NEST DONE", flush=True)


if __name__ == "__main__":
    a, b = dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2])
    main([a + dt.timedelta(days=k) for k in range((b - a).days + 1)], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
