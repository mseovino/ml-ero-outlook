"""Observed rain so far for the 16Z Day 1 update (VALIDATION.md section 49): MRMS MultiSensor QPE 01H Pass1 for the
hours ending 13Z and 14Z of each valid day, reduced to 0.5-deg cell mean and max (mm) -> data/processed/mrms_sofar/
sofar_<D>.npz (h13_mean, h13_max, h14_mean, h14_max; NaN where a file is missing). Pass1 is what exists by 14:30Z live.
    python -m scripts.mrms_sofar START END
"""
import datetime as dt
import gzip
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from ero import config as C, grid, mrms
from ero.gefs import _ECCODES_LOCK  # eccodes' definitions parser is not thread-safe

OUT = C.PROCESSED / "mrms_sofar"
OUT.mkdir(parents=True, exist_ok=True)
PROD = "MultiSensor_QPE_01H_Pass1_00.00"


def hour(d, h, s):
    url = f"{mrms.BASE}/{PROD}/{d:%Y%m%d}/MRMS_{PROD}_{d:%Y%m%d}-{h:02d}0000.grib2.gz"
    for _ in range(3):
        try:
            r = s.get(url, timeout=60)
            break
        except requests.RequestException:
            r = None
    if r is None or r.status_code != 200:
        return None, None
    blob = gzip.decompress(r.content)
    with _ECCODES_LOCK:
        v = mrms._decode(blob).astype(np.float32)
    v[v < 0] = np.nan
    k = int(round(C.RES / mrms.D))
    r0 = int(round((mrms.LAT0 - (C.LAT_MAX + C.RES / 2 - mrms.D / 2)) / mrms.D))
    c0 = int(round(((C.LON_MIN - C.RES / 2 + mrms.D / 2) - mrms.LON0) / mrms.D))
    b = v[r0:r0 + grid.NY * k, c0:c0 + grid.NX * k].reshape(grid.NY, k, grid.NX, k)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        return np.nanmean(b, axis=(1, 3)).astype(np.float32), np.nanmax(b, axis=(1, 3)).astype(np.float32)


def one(d):
    out = OUT / f"sofar_{d:%Y%m%d}.npz"
    if out.exists():
        return d, "exists"
    s = requests.Session()
    res = {}
    for h in (13, 14):
        mean, mx = hour(d, h, s)
        nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
        res[f"h{h}_mean"], res[f"h{h}_max"] = (mean if mean is not None else nan), (mx if mx is not None else nan)
    np.savez_compressed(out, **res)
    return d, "ok"


if __name__ == "__main__":
    a, b = (dt.date.fromisoformat(x) for x in sys.argv[1:3])
    days = [a + dt.timedelta(days=k) for k in range((b - a).days + 1)]
    with ThreadPoolExecutor(8) as ex:
        for k, (d, st) in enumerate(ex.map(one, days), 1):
            if k % 100 == 0:
                print(f"[{k}/{len(days)}] {d} {st}", flush=True)
    print("== DONE mrms_sofar", flush=True)
