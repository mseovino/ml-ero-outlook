"""Section 220 data: observed rain against flash flood guidance, NOAA MRMS FLASH QPE_FFGMAX (largest of the 1 / 3 / 6-h ratios, %), every 3 h of the ERO day, reduced to the 0.5-deg grid
-> data/processed/s220/ffg_<valid>.npz: p99 = 99th percentile of the cell's 1-km pixels (day maximum), f50 / f75 / f100 = share of pixels at or above that % of FFG. Resumable; 4 workers.
    python -m scripts.s220_flash_pull 20251014 20260430 [more pairs]"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyproj  # noqa: F401
import numpy as np

from ero import config as C, grid

OUT = C.PROCESSED / "s220"


def one(s):
    import requests
    from ero import mrms as M
    p = OUT / f"ffg_{s}.npz"
    if p.exists():
        return s, 8
    t0, ses, a, n = dt.datetime.strptime(s, "%Y%m%d") + dt.timedelta(hours=12), requests.Session(), None, 0
    for k in range(1, 9):
        b = M._fetch(M.PRODUCTS["ffg"][0], t0 + dt.timedelta(hours=3 * k), ses)
        if b is None:
            continue
        v = np.maximum(M._decode(b), 0).astype(np.float32)
        a = v if a is None else np.maximum(a, v)
        n += 1
    if a is None:
        return s, 0
    la, lo = M.LAT0 - np.arange(M.NJ) * M.D, M.LON0 + np.arange(M.NI) * M.D
    out = {k: np.full((grid.NY, grid.NX), np.nan, np.float32) for k in ("p99", "f50", "f75", "f100")}
    J = [np.flatnonzero(np.abs(la - y) <= .25) for y in grid.LAT2D[:, 0]]
    Q = [np.flatnonzero(np.abs(lo - x) <= .25) for x in grid.LON2D[0]]
    for i, r in enumerate(J):
        for j, c in enumerate(Q):
            if len(r) and len(c):
                x = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
                out["p99"][i, j] = np.partition(x.ravel(), int(.99 * (x.size - 1)))[int(.99 * (x.size - 1))]
                for q in (50, 75, 100):
                    out[f"f{q}"][i, j] = (x >= q).mean()
    np.savez_compressed(p, n=n, **out)
    return s, n


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    D, a = [], sys.argv[1:]
    for x, y in zip(a[::2], a[1::2]):
        x, y = (dt.datetime.strptime(q, "%Y%m%d") for q in (x, y))
        D += [f"{x + dt.timedelta(k):%Y%m%d}" for k in range((y - x).days + 1)]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, s) for s in D]), 1):
            s, n = f.result()
            if n < 8 or k % 40 == 0:
                print(f"{k}/{len(D)} {s} hours {n}/8 ({(time.time() - t0) / 60:.1f} min)", flush=True)
