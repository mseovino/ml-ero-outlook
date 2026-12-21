"""Section 191 input: GEFS-mean 0-10 cm soil moisture at the start of the valid day, Days 1-5, for valid days without it in dataset_d15m.
    python -m scripts.s191_soil_pull 20260101 20260531   -> data/processed/s191_soil/<yyyymm>.npz (keys <valid>_<day>; resumable by month)"""
import datetime as dt
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import gefs

OUT = "data/processed/s191_soil"


def job(a):
    v, d = a
    t0 = dt.datetime.combine(v - dt.timedelta(days=d - 1), dt.time(0))
    for _ in range(4):
        try:
            return a, gefs.fetch_fields(t0, "geavg", (d - 1) * 24 + 12, {"soilw": gefs.MEAN_FIELDS["soilw"]})["soilw"]
        except Exception as e:
            err = str(e)[:80]
    return a, err


def main(a, b):
    os.makedirs(OUT, exist_ok=True)
    a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (a, b))
    D = [a + dt.timedelta(days=k) for k in range((b - a).days + 1)]
    with ThreadPoolExecutor(20) as ex:
        for mo in sorted({f"{x:%Y%m}" for x in D}):
            f = f"{OUT}/{mo}.npz"
            if os.path.exists(f):
                continue
            R = list(ex.map(job, [(x, d) for x in D if f"{x:%Y%m}" == mo for d in range(1, 6)]))
            bad = [r for r in R if isinstance(r[1], str)]
            np.savez_compressed(f, **{f"{v:%Y%m%d}_{d}": np.asarray(g, np.float32) for (v, d), g in R if not isinstance(g, str)})
            print(mo, len(R) - len(bad), "ok", len(bad), "failed", bad[:1], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
