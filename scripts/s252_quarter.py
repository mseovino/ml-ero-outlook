"""Section 252: would quarter-degree boxes help the outlook? (VALIDATION.md 252). Research only, nothing live.
    python -m scripts.s252_quarter pull 2025-07-02 2026-10-10    HRRR 1-h rain of the 18Z, 00Z and 06Z runs per 0.25-degree box (mean, max) -> data/processed/s252/hrrr/"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from ero import config as C

D = C.PROCESSED / "s252"
H = D / "hrrr"
LATS, LONS = 50 - .25 * np.arange(105), -125 + .25 * np.arange(237)      # every second box centre is a box centre of the 0.5-degree grid
NY, NX = len(LATS), len(LONS)
_I = {}


def _cells(h):
    import eccodes
    k = (eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj"))
    if k not in _I:
        la, lo = eccodes.codes_get_array(h, "latitudes"), eccodes.codes_get_array(h, "longitudes")
        lo = np.where(lo > 180, lo - 360, lo)
        i, j = np.rint((LATS[0] - la) / .25).astype(int), np.rint((lo - LONS[0]) / .25).astype(int)
        ok = (i >= 0) & (i < NY) & (j >= 0) & (j < NX)
        f = np.flatnonzero(ok)
        c = i[f] * NX + j[f]
        o = np.argsort(c, kind="stable")
        c, f = c[o], f[o]
        s = np.flatnonzero(np.r_[True, np.diff(c) > 0])
        _I[k] = f, c[s], s, np.diff(np.r_[s, len(c)])
    return _I[k]


def reduce(h):
    """(mean, max) per box of one GRIB message."""
    import eccodes
    f, c, s, n = _cells(h)
    v = eccodes.codes_get_values(h)[f]
    v = np.where(v < 9e20, v, np.nan)
    out = np.full((2, NY * NX), np.nan, np.float32)
    out[0, c], out[1, c] = np.add.reduceat(v, s) / n, np.maximum.reduceat(v, s)
    return out.reshape(2, NY, NX)


def one(d):
    import eccodes
    import requests
    from scripts.hrrr_pull import apcp_1h
    p = H / f"h_{d:%Y%m%d}.npz"
    if p.exists():
        return d, "exists", 0
    s, v0, o, miss = requests.Session(), dt.datetime(d.year, d.month, d.day, 12), {}, 0
    for lag in (18, 12, 6):
        run = v0 - dt.timedelta(hours=lag)
        with ThreadPoolExecutor(6) as ex:
            B = list(ex.map(lambda vh: apcp_1h(s, run, vh + lag), range(1, 25)))
        a = np.full((2, 24, NY, NX), np.nan, np.float32)
        for k, b in enumerate(B):
            if b is None:
                miss += 1
                continue
            g = eccodes.codes_new_from_message(b)
            try:
                a[:, k] = reduce(g)
            finally:
                eccodes.codes_release(g)
        o[f"{lag}_mean"], o[f"{lag}_max"] = a.astype(np.float16)
    if miss == 72:
        return d, "FAILED (no data)", miss
    t = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(t, missing=miss, **o)
    t.replace(p)
    return d, "ok", miss


def pull(a, b, workers=4):
    import shutil
    H.mkdir(parents=True, exist_ok=True)
    a, b = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    T = [d for d in (a + dt.timedelta(k) for k in range((b - a).days + 1)) if not (H / f"h_{d:%Y%m%d}.npz").exists()]
    t0, n = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        F = [ex.submit(one, d) for d in T]
        for f in as_completed(F):
            d, st, m = f.result()
            n += 1
            if st != "ok" or m:
                print(f"{d}: {st}, {m} hourly fields missing", flush=True)
            if n % 40 == 0:
                print(f"  {n}/{len(T)}, {(time.time() - t0) / n:.1f} s per day", flush=True)
            if shutil.disk_usage(C.PROCESSED).free < 103e9:          # never below 100 GB
                [x.cancel() for x in F]
                raise SystemExit("stopped: less than 103 GB free")
    print("== done", n, "days", flush=True)


if __name__ == "__main__":
    {"pull": pull}[sys.argv[1]](*sys.argv[2:])
