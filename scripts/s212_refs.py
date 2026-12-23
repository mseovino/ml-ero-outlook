"""Section 212 data: 00Z REFS rain amounts from the operational bucket -> data/processed/refs_qpf/refs_<init>.npz
  mean6 (8, NY, NX)  ensemble-mean 6-h rain ending f18, f24 .. f60 (cell mean);   lp_mean / lp_max (24, NY, NX)  LPMM 1-h rain ending f13 .. f36.
    python -m scripts.s212_refs 20260814 20261219      (resumable; 4 workers)"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from ero import config as C, grid

OUT = C.PROCESSED / "refs_qpf"
U = "https://noaa-rrfs-ops-pds.s3.amazonaws.com/refs.{d:%Y%m%d}/00/ensprod/refs.t00z.{k}.f{f:02d}.conus.grib2"


def fetch(s, d, k, f, n):
    from scripts.hrrr_pull import _get
    url = U.format(d=d, k=k, f=f)
    r = _get(s, url + ".idx")
    if r is None:
        return None
    ln = r.text.strip().splitlines()
    for i, x in enumerate(ln):
        p = x.split(":")
        if len(p) > 5 and p[3] == "APCP" and p[5].startswith(f"{f - n}-{f} hour acc"):
            b = int(ln[i + 1].split(":")[1]) - 1 if i + 1 < len(ln) else ""
            g = _get(s, url, {"Range": f"bytes={p[1]}-{b}"})
            return g.content if g is not None else None


def one(d):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    p = OUT / f"refs_{d:%Y%m%d}.npz"
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=8))
    J = [("mean", f, 6) for f in range(18, 61, 6)] + [("lpmm", f, 1) for f in range(13, 37)]
    A = np.full((len(J), 2, grid.NY, grid.NX), np.nan, np.float32)
    with ThreadPoolExecutor(6) as ex:
        for i, b in enumerate(ex.map(lambda j: fetch(s, d, *j), J)):
            if b is not None:
                g = eccodes.codes_new_from_message(b)
                try:
                    A[i] = _reduce(eccodes.codes_get_values(g), *_cells(g))
                finally:
                    eccodes.codes_release(g)
    miss = int(np.isnan(A).all((1, 2, 3)).sum())
    if miss < len(J):
        q = p.with_name(p.stem + ".partial.npz")
        np.savez_compressed(q, mean6=A[:8, 0].astype(np.float16), lp_mean=A[8:, 0].astype(np.float16), lp_max=A[8:, 1].astype(np.float16), missing=miss)
        q.replace(p)
    return d, miss


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in sys.argv[1:3])
    todo = [d for d in (a + dt.timedelta(k) for k in range((b - a).days + 1)) if not (OUT / f"refs_{d:%Y%m%d}.npz").exists()]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, d) for d in todo]), 1):
            d, m = f.result()
            if m or k % 20 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} {d} missing {m} ({(time.time() - t0) / k:.1f} s/day)", flush=True)
