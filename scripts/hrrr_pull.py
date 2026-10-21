"""v2.0 data: HRRR time-lagged set for each ERO Day 1 window (12Z D to 12Z D+1).

Runs: 18Z (D-1), 00Z (D), 06Z (D) extended runs; hourly APCP (each 1-h increment) fetched by byte range via the AWS
.idx files and reduced to 0.5-degree cell mean and max (float16). Output data/processed/hrrr/hrrr_d1_<D>.npz:
  "<run>_mean", "<run>_max": (24, NY, NX) for valid hours 13Z D .. 12Z D+1; "missing": hourly fields not found.
Resumable (skips existing days), atomic writes, 4 worker processes.
    python -m scripts.hrrr_pull 2021-09-16 2026-10-10
"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from ero import config as C, grid

import os as _os
OUT = C.PROCESSED / _os.environ.get("HRRR_PULL_DIR", "hrrr")
# runs used, hours before 12Z D (18Z D-1, 00Z D, 06Z D); the informal 16Z update uses (6, 0); HRRR_PULL_LAGS="0" = 12Z only
LAGS = tuple(int(x) for x in _os.environ.get("HRRR_PULL_LAGS", "18,12,6").split(","))
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{f:02d}.grib2"


def out_path(d):
    return OUT / f"hrrr_d1_{d:%Y%m%d}.npz"


def _get(session, url, headers=None, tries=4):
    import requests
    for k in range(tries):
        try:
            r = session.get(url, headers=headers or {}, timeout=120)
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None


def apcp_1h(session, t, f):
    url = BASE.format(t=t, f=f)
    r = _get(session, url + ".idx")
    if r is None:
        return None
    lines = r.text.strip().splitlines()
    for k, ln in enumerate(lines):
        parts = ln.split(":")
        if len(parts) > 5 and parts[3] == "APCP" and parts[5].startswith(f"{f - 1}-{f} hour acc"):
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
        mean = np.full((24, grid.NY, grid.NX), np.nan, np.float32)
        mx = np.full((24, grid.NY, grid.NX), np.nan, np.float32)
        for vh in range(1, 25):
            f = int((v0 + dt.timedelta(hours=vh) - run).total_seconds() // 3600)
            b = apcp_1h(s, run, f)
            if b is None:
                missing += 1
                continue
            g = eccodes.codes_new_from_message(b)
            try:
                flat, order = _cells(g)
                mean[vh - 1], mx[vh - 1] = _reduce(eccodes.codes_get_values(g), flat, order)
            finally:
                eccodes.codes_release(g)
        out[f"{run:%Y%m%d%H}_mean"] = mean.astype(np.float16)
        out[f"{run:%Y%m%d%H}_max"] = mx.astype(np.float16)
    if missing == 72:
        return d, "FAILED (no data)", missing
    part = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(part, missing=missing, **out)
    part.replace(p)
    return d, "ok", missing


def main(a, b, workers=4):
    days = [a + dt.timedelta(days=k) for k in range((b - a).days + 1)]
    todo = [d for d in days if not out_path(d).exists()]
    print(f"HRRR pull: {len(days)} days, {len(todo)} to do", flush=True)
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
                print(f"{d}: {st} ({miss} hourly fields missing)", flush=True)
            if n % 50 == 0:
                rate = (time.time() - t0) / n
                print(f"  {n}/{len(todo)} done, {rate:.1f} s/day, ETA {rate * (len(todo) - n) / 3600:.1f} h", flush=True)
    print("== HRRR DONE", flush=True)


if __name__ == "__main__":
    main(dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]))
