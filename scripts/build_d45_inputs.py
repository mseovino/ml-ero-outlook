"""Section 44 inputs: Days 4-5 GEFS day-max CAPE (ensemble mean, extended cycle) per 00Z init, plus the AIGEFS / GEFS
peak 6-h QPF copied from the v1.4 inputs -> data/processed/d45_inputs/<init>.npz ("<day>_cape_max", "<day>_ag_peak6",
"<day>_gf_peak6"). Live: one(init_int) builds a single init.
    python -m scripts.build_d45_inputs
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C

OUT = C.PROCESSED / "d45_inputs"


def one(init_int, v14_dir=None):
    from ero import gefs
    OUT.mkdir(exist_ok=True)
    p = OUT / f"{init_int}.npz"
    if p.exists():
        return "exists"
    init = dt.datetime.strptime(str(init_int), "%Y%m%d")
    try:
        c = gefs.load_cycle(init, ext=True)
    except FileNotFoundError:
        return "no cycle"
    fh = list(c["fhrs"])
    out = {}
    v14 = (v14_dir or C.PROCESSED / "v14_inputs") / f"{init_int}.npz"
    z = np.load(v14) if v14.exists() else None
    for day in (4, 5):
        ii = [fh.index(h) for h in C.day_fhrs(day) if h in fh]
        out[f"{day}_cape_max"] = (np.nan_to_num(c["mean_cape"][ii]).max(0) if ii else np.full(c["mean_cape"].shape[1:], np.nan)).astype(np.float32)
        for k in ("ag_peak6", "gf_peak6"):
            key = f"{day}_{k}"
            out[key] = z[key].astype(np.float32) if z is not None and key in z.files else np.full(out[f"{day}_cape_max"].shape, np.nan, np.float32)
    np.savez_compressed(p, **out)
    return "ok"


def main():
    d0, d1 = dt.date(2025, 7, 2), dt.date(2026, 10, 6)
    inits = [int(f"{d0 + dt.timedelta(days=k):%Y%m%d}") for k in range((d1 - d0).days + 1)]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, inits, chunksize=8))
    print({r: res.count(r) for r in set(res)})


if __name__ == "__main__":
    main()
