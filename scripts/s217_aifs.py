"""Section 217: 06Z AIFS Single for the archived midday updates (Nov-Dec), added to data/processed/s217/cloud.npz as the update's own total and 6-h peak.
    python -m scripts.s217_aifs"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C


def get(s):
    from ero import aifs_single
    i = dt.datetime.strptime(s, "%Y%m%d").replace(hour=6)
    for lag in (0, 6, 12):
        try:
            aifs_single.download(i, lag=lag)
            return s, lag
        except Exception as e:
            err = str(e)[:80]
    return s, err


if __name__ == "__main__":
    from scripts.update20_inputs import _aifs
    p = C.PROCESSED / "s217" / "cloud.npz"
    with np.load(p) as z:
        o = {k: z[k] for k in z.files}
    R = sorted({k.split("_")[1] for k in o if k.startswith("raw")})
    with ProcessPoolExecutor(4) as ex:
        st = [x for x in ex.map(get, R) if x[1]]
    for s in R:
        for d, (a, b) in _aifs(dt.datetime.strptime(s, "%Y%m%d").replace(hour=6), (2, 3)).items():
            o[f"aifs_tot_t1_{s}_{d}"], o[f"aifs_pk6_t1_{s}_{d}"] = a.astype(np.float32), b.astype(np.float32)
    np.savez_compressed(p, **o)
    print(len(R), "runs; not fresh or missing:", st or "none", "| with totals", sum(k.startswith("aifs_tot") for k in o))
