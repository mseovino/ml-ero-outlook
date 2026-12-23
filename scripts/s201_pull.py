"""Section 201 data: NBM 24-h rain probabilities (18Z cycle before each 00Z run, Days 1-5) on the 0.5-deg grid.
Day d of the 00Z run = NBM f(18+24d), the same 12Z-12Z window; the 18Z cycle posts about 02:25Z.
Fields: P(>1, 2, 3, 5 in) in percent and the 90th percentile (mm); cell mean and max -> data/processed/nbm/nbm_<init>.npz
(key "x": day, field, mean/max, NY, NX; float16). Byte ranges from the public AWS .idx files; nothing else is stored.
    python -m scripts.s201_pull 20250630 20261218"""
import datetime as dt
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from ero import config as C, grid

URL = "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{t:%Y%m%d}/18/qmd/blend.t18z.qmd.f{f:03d}.co.grib2"
FIELDS = ("prob >25.4", "prob >50.8", "prob >76.2", "prob >127", "90% level")
OUT = C.PROCESSED / "nbm"


def one(d):
    import pyproj  # noqa: F401
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    from scripts.hrrr_pull import _get
    p = OUT / f"nbm_{d:%Y%m%d}.npz"
    if p.exists():
        return d, 0
    if shutil.disk_usage("C:/").free < 100.3e9:
        raise SystemExit("disk floor")
    t = d - dt.timedelta(days=1)
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=10))
    x = np.full((5, len(FIELDS), 2, grid.NY, grid.NX), np.nan, np.float32)

    def idx(k):
        f = 18 + 24 * k
        r = _get(s, URL.format(t=t, f=f) + ".idx")
        if r is None:
            return []
        ln = [q.split(":") for q in r.text.strip().splitlines()]
        return [(k - 1, FIELDS.index(q[6]), URL.format(t=t, f=f), int(q[1]), int(ln[i + 1][1]) - 1 if i + 1 < len(ln) else "")
                for i, q in enumerate(ln) if len(q) > 6 and q[3] == "APCP" and q[5].startswith(f"{f - 24}-{f} hour acc") and q[6] in FIELDS]

    def get(j):
        g = _get(s, j[2], {"Range": f"bytes={j[3]}-{j[4]}"})
        return j, None if g is None else g.content
    n = 0
    with ThreadPoolExecutor(8) as ex:
        jobs = [j for q in ex.map(idx, range(1, 6)) for j in q]
        for j, b in ex.map(get, jobs):
            if b is None:
                continue
            g = eccodes.codes_new_from_message(b)
            try:
                eccodes.codes_set(g, "missingValue", 1e21)
                flat, order = _cells(g)
                x[j[0], j[1], 0], x[j[0], j[1], 1] = _reduce(eccodes.codes_get_values(g), flat, order)
                n += 1
            finally:
                eccodes.codes_release(g)
    if n:
        part = p.with_name(p.stem + ".partial.npz")
        np.savez_compressed(part, x=x.astype(np.float16))
        part.replace(p)
    return d, 5 * len(FIELDS) - n


def main(a, b, workers=4):
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = (dt.datetime.strptime(q, "%Y%m%d") for q in (a, b))
    todo = [d for d in (a + dt.timedelta(days=k) for k in range((b - a).days + 1)) if not (OUT / f"nbm_{d:%Y%m%d}.npz").exists()]
    t0 = time.time()
    print(f"{len(todo)} runs to fetch", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, d) for d in todo]), 1):
            d, m = f.result()
            if m or k % 40 == 0:
                print(f"{k}/{len(todo)} {d:%Y%m%d} missing {m} ({(time.time() - t0) / k:.1f} s/run)", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
