"""Section 209 data: 00Z HRRR f37-48 (first half of Day 2) -> Step A of section 200 (VALIDATION.md 209).
    python -m scripts.s209_night_hrrr pull A B      V2A_TAG=2run python -m scripts.s209_night_hrrr stepa
Scoring: S207_ARM=night V2A_TAG=2run python -m scripts.s207_update_hrrr"""
import datetime as dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from ero import config as C, grid

O = C.PROCESSED / "s209"


def one(v):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    from scripts.s200_pull import HR, fetch
    p = O / f"h37_{v:%Y%m%d}.npz"
    if p.exists():
        return v, 0
    t, s = dt.datetime(v.year, v.month, v.day) - dt.timedelta(days=1), requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=6))
    mean, mx = (np.full((12, grid.NY, grid.NX), np.nan, np.float32) for _ in range(2))
    miss = 0
    with ThreadPoolExecutor(6) as ex:
        for k, b in enumerate(ex.map(lambda f: fetch(s, HR.format(t=t, f=f), f), range(37, 49))):
            if b is None:
                miss += 1
                continue
            g = eccodes.codes_new_from_message(b)
            try:
                mean[k], mx[k] = _reduce(eccodes.codes_get_values(g), *_cells(g))
            finally:
                eccodes.codes_release(g)
    if miss < 12:
        part = p.with_name(p.stem + ".partial.npz")
        np.savez_compressed(part, mean=mean.astype(np.float16), max=mx.astype(np.float16), missing=miss)
        part.replace(p)
    return v, miss


def pull(a, b):
    O.mkdir(exist_ok=True)
    a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (a, b))
    todo = [v for v in (a + dt.timedelta(days=k) for k in range((b - a).days + 1)) if v.month in (6, 7, 8, 9)]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, v) for v in todo]), 1):
            v, m = f.result()
            if m or k % 40 == 0:
                print(f"{k}/{len(todo)} {v} missing {m} ({(time.time() - t0) / k:.1f} s/day)", flush=True)


def stepa():
    import lightgbm as lgb
    from scripts.s200_rrfs_d2 import S, matrix, rain
    from scripts.s200_score import IX, IY, L
    m, out = lgb.Booster(model_file=str(S / "stepa.txt")), {}
    for p in sorted(O.glob("h37_????????.npz")):
        with np.load(p) as z:
            f = rain(z["mean"], z["max"])
        if f is None:
            continue
        v, g = int(p.stem[-8:]), np.zeros(L.shape, np.float32)
        g[IY, IX] = m.predict(matrix(f, v), num_threads=4)
        out[f"H_p_{v}"], out[f"H_pk1_{v}"], out[f"H_pk3_{v}"] = g, f["pk1"].astype(np.float32), f["pk3"].astype(np.float32)
    np.savez(O / "pred.npz", **out)
    print("Step A on", len(out) // 3, "days")


if __name__ == "__main__":
    pull(*sys.argv[2:4]) if sys.argv[1] == "pull" else stepa()
