"""Section 200 data: hourly convection-allowing rain reduced to the 0.5-deg grid (cell mean and max, mm, float16).
  rrfs   : 00Z RRFS f013-f084 (Days 1-3) -> data/processed/rrfs_hourly/rrfs_<init>.npz   (d1/d2/d3 _mean/_max: 24, NY, NX)
  hrrr48 : 12Z HRRR f25-f48 -> data/processed/hrrr_d2/hrrr_d2_<valid>.npz (valid = the day after the run; the Day 2 stand-in)
Byte ranges from the public AWS .idx files. Resumable, atomic writes; at most 4 worker processes.
    python -m scripts.s200_pull rrfs 20260814 20261221        python -m scripts.s200_pull hrrr48 20250702 20261220"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from ero import config as C, grid

RR = "https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{t:%Y%m%d}/{t:%H}/rrfs.t{t:%H}z.2dfld.3km.f{f:03d}.conus.grib2"
HR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{f:02d}.grib2"
DIRS = {"rrfs": C.PROCESSED / "rrfs_hourly", "hrrr48": C.PROCESSED / "hrrr_d2"}


def path(kind, d):
    return DIRS[kind] / (f"rrfs_{d:%Y%m%d}.npz" if kind == "rrfs" else f"hrrr_d2_{d:%Y%m%d}.npz")


def fetch(s, url, f):
    """The 1-h APCP message ending at forecast hour f, or None."""
    from scripts.hrrr_pull import _get
    r = _get(s, url + ".idx")
    if r is None:
        return None
    ln = r.text.strip().splitlines()
    for k, x in enumerate(ln):
        p = x.split(":")
        if len(p) > 5 and p[3] == "APCP" and p[5].startswith(f"{f - 1}-{f} hour acc"):
            a, b = int(p[1]), int(ln[k + 1].split(":")[1]) - 1 if k + 1 < len(ln) else ""
            g = _get(s, url, {"Range": f"bytes={a}-{b}"})
            return g.content if g is not None else None
    return None


def one(kind, d):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    p = path(kind, d)
    if p.exists():
        return d, "exists", 0
    t = dt.datetime(d.year, d.month, d.day) if kind == "rrfs" else dt.datetime(d.year, d.month, d.day, 12) - dt.timedelta(days=1)
    hrs = range(13, 85) if kind == "rrfs" else range(25, 49)
    url = RR if kind == "rrfs" else HR
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=6))
    n = len(hrs)
    mean, mx = (np.full((n, grid.NY, grid.NX), np.nan, np.float32) for _ in range(2))
    miss = 0
    with ThreadPoolExecutor(6) as ex:
        for k, b in enumerate(ex.map(lambda f: fetch(s, url.format(t=t, f=f), f), hrs)):
            if b is None:
                miss += 1
                continue
            g = eccodes.codes_new_from_message(b)
            try:
                flat, order = _cells(g)
                mean[k], mx[k] = _reduce(eccodes.codes_get_values(g), flat, order)
            finally:
                eccodes.codes_release(g)
    if miss == n:
        return d, "no data", miss
    o = {"missing": miss}
    for q in range(n // 24):
        nm = f"d{q + 1}" if kind == "rrfs" else "d2"
        o[nm + "_mean"], o[nm + "_max"] = (a[24 * q:24 * q + 24].astype(np.float16) for a in (mean, mx))
    part = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(part, **o)
    part.replace(p)
    return d, "ok", miss


def main(kind, a, b, workers=4):
    DIRS[kind].mkdir(parents=True, exist_ok=True)
    a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (a, b))
    todo = [d for d in (a + dt.timedelta(days=k) for k in range((b - a).days + 1)) if not path(kind, d).exists()]
    t0 = time.time()
    print(f"{kind}: {len(todo)} days to fetch", flush=True)
    with ProcessPoolExecutor(min(workers, 4)) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, kind, d) for d in todo]), 1):
            d, st, m = f.result()
            if st != "ok" or m or k % 20 == 0:
                print(f"{k}/{len(todo)} {d} {st} missing {m} ({(time.time() - t0) / k:.1f} s/day)", flush=True)
    print(f"{kind}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
