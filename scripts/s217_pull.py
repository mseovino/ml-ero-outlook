"""Section 217 data, for the ~17Z Days 2-3 update: 12Z RRFS hourly rain f025-f072 (d2 = f25-48, d3 = f49-72) -> data/processed/rrfs_12z/rrfs_<init>.npz, and the 12Z REFS FFG / ARI
exceedance fields for days the full archive does not hold -> data/processed/refs_s215/refs_<init>12.npz. Resumable; 4 workers.
    python -m scripts.s217_pull 20260814 20261219"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import pyproj  # noqa: F401
import numpy as np

from ero import config as C, grid
from scripts import s200_pull as P

OUT, RP = C.PROCESSED / "rrfs_12z", C.PROCESSED / "refs_s215"


def rrfs(s):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    p = OUT / f"rrfs_{s}.npz"
    if p.exists():
        return s, 0
    t, ses, miss = dt.datetime.strptime(s, "%Y%m%d") + dt.timedelta(hours=12), requests.Session(), 0
    a = np.full((2, 48, grid.NY, grid.NX), np.nan, np.float32)
    with ThreadPoolExecutor(6) as ex:
        for k, b in enumerate(ex.map(lambda f: P.fetch(ses, P.RR.format(t=t, f=f), f), range(25, 73))):
            if b is None:
                miss += 1
                continue
            g = eccodes.codes_new_from_message(b)
            a[0, k], a[1, k] = _reduce(eccodes.codes_get_values(g), *_cells(g))
            eccodes.codes_release(g)
    if miss < 48:
        np.savez_compressed(p.with_suffix(".partial.npz"), missing=miss, **{f"d{d}_{n}": a[i, 24 * (d - 2):24 * (d - 1)].astype(np.float16) for d in (2, 3) for i, n in enumerate(("mean", "max"))})
        p.with_suffix(".partial.npz").replace(p)
    return s, miss


def refs(s):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _messages, _reduce
    from scripts.refs_backfill import fetch
    p = RP / f"refs_{s}12.npz"
    if p.exists() or (C.PROCESSED / "refs" / p.name).exists():
        return s, 0
    out, miss, ses, d = {}, 0, requests.Session(), dt.datetime.strptime(s, "%Y%m%d")
    for f in range(27, 61, 3):
        buf = fetch(ses, d, 12, "ffri", f)
        miss += not buf
        for msg in _messages(buf or b""):
            g = eccodes.codes_new_from_message(msg)
            sn = eccodes.codes_get(g, "shortName")
            if sn in ("tp", "ppffg"):
                lo = eccodes.codes_get(g, "scaledValueOfUpperLimit" if eccodes.codes_get(g, "probabilityType") == 1 else "scaledValueOfLowerLimit")
                m, x = _reduce(eccodes.codes_get_values(g), *_cells(g))
                k = f"ffri|{sn}|{eccodes.codes_get(g, 'stepRange')}|{lo}"
                out[k + "|mean"], out[k + "|max"] = m, x
            eccodes.codes_release(g)
    if out:
        np.savez_compressed(p, **out)
    return s, miss


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    RP.mkdir(exist_ok=True)
    a, b = (dt.datetime.strptime(x, "%Y%m%d") for x in sys.argv[1:3])
    D, t0 = [f"{a + dt.timedelta(k):%Y%m%d}" for k in range((b - a).days + 1)], time.time()
    with ProcessPoolExecutor(4) as ex:
        for n, fn in (("rrfs", rrfs), ("refs", refs)):
            for k, f in enumerate(as_completed([ex.submit(fn, s) for s in D]), 1):
                s, m = f.result()
                if m or k % 20 == 0:
                    print(f"{n} {k}/{len(D)} {s} missing {m} ({(time.time() - t0) / 60:.1f} min)", flush=True)
