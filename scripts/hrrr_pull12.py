"""v2.1 data (Day 1 16Z update first guess): the 12Z HRRR run (D) for each ERO Day 1 window (12Z D to 12Z D+1).

Same method as scripts/hrrr_pull.py (hourly APCP by byte range from NOAA's AWS archive, reduced to 0.5-degree cell mean
and max, float16); separate output so the 18Z/00Z/06Z set is untouched: data/processed/hrrr12/hrrr_d1_12z_<D>.npz with
"<run>_mean", "<run>_max" (24, NY, NX) for valid hours 13Z D .. 12Z D+1 and "missing". Resumable, atomic writes.
    python -m scripts.hrrr_pull12 2021-09-16 2026-10-15
"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from ero import config as C, grid

OUT = C.PROCESSED / "hrrr12"
OUT.mkdir(parents=True, exist_ok=True)


def out_path(d):
    return OUT / f"hrrr_d1_12z_{d:%Y%m%d}.npz"


def one_day(d):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    from scripts.hrrr_pull import apcp_1h
    p = out_path(d)
    if p.exists():
        return d, "exists", 0
    s = requests.Session()
    run = dt.datetime(d.year, d.month, d.day, 12)
    mean = np.full((24, grid.NY, grid.NX), np.nan, np.float32)
    mx = np.full((24, grid.NY, grid.NX), np.nan, np.float32)
    missing = 0
    for f in range(1, 25):
        b = apcp_1h(s, run, f)
        if b is None:
            missing += 1
            continue
        g = eccodes.codes_new_from_message(b)
        try:
            flat, order = _cells(g)
            mean[f - 1], mx[f - 1] = _reduce(eccodes.codes_get_values(g), flat, order)
        finally:
            eccodes.codes_release(g)
    if missing == 24:
        return d, "FAILED (no data)", missing
    part = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(part, missing=missing, **{f"{run:%Y%m%d%H}_mean": mean.astype(np.float16),
                                                 f"{run:%Y%m%d%H}_max": mx.astype(np.float16)})
    part.replace(p)
    return d, "ok", missing


def main(a, b, workers=4):
    days = [a + dt.timedelta(days=k) for k in range((b - a).days + 1)]
    todo = [d for d in days if not out_path(d).exists()]
    print(f"HRRR 12Z pull: {len(days)} days, {len(todo)} to do", flush=True)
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
    print("== HRRR 12Z DONE", flush=True)


if __name__ == "__main__":
    main(dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]))
