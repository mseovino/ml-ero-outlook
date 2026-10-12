"""Model B v0.3 severity inputs (VALIDATION.md section 30): GEFS 5-member features, identical for history and live.

Members c00/p01-p04 (reforecast 2002-07..2019-12, data/processed/gefs_refcst) = gec00/gep01-04 (operational 2021+,
GEFS cache). Same definitions as build_sev_inputs.py (section 27) with prefix g5: p50_24, p100_24, p50_6, p100_6,
rmax24, rmax6, mean24_in, and 5x5 maxima rmax24_n5, rmax6_n5. Output data/processed/sev5_inputs/<init>.npz,
keys "<day>_g5_<name>". Resumable, 4 processes.
    python -m scripts.build_sev5_inputs
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, gefs, grid
from scripts import build_sev_inputs as B
from scripts.refcst_pull import path as refc_path

OUT = C.PROCESSED / "sev5_inputs"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["p50_24", "p100_24", "p50_6", "p100_6", "rmax24", "rmax6", "mean24_in"]
OPS_START = dt.date(2021, 1, 1)


def source(d):
    if d < OPS_START:
        p = refc_path(d)
        if not p.exists():
            return None, "no_refcst"
        z = np.load(p)
        return (z["mem_apcp"], list(z["fhrs"])), "refcst"
    try:
        c = gefs.load_cycle(dt.datetime(d.year, d.month, d.day), ext=True)
    except FileNotFoundError:
        return None, "no_ops"
    if [str(m) for m in c["members"][:5]] != ["gec00", "gep01", "gep02", "gep03", "gep04"]:
        raise ValueError(f"unexpected member order {c['members'][:5]}")
    return (c["mem_apcp"][:5], list(c["fhrs"])), "ops"


def one(d):
    p = OUT / f"{d:%Y%m%d}.npz"
    if p.exists():
        return "exists"
    src, kind = source(d)
    if src is None:
        return kind
    arr, fhrs = src
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    out = {}
    for day in (1, 2, 3, 4, 5):
        w = B.window(arr, fhrs, day)
        F = B.ens_stats(w, "g5") if w is not None else {f"g5_{n}": nan for n in NAMES}
        for k in ("g5_rmax24", "g5_rmax6"):
            F[k + "_n5"] = np.where(np.isnan(F[k]), np.nan,
                                    ndi.maximum_filter(np.nan_to_num(F[k], nan=-1), 5, mode="nearest"))
        for k, v in F.items():
            out[f"{day}_{k}"] = np.asarray(v, np.float32)
    part = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(part, **out)
    part.replace(p)
    return kind


def main():
    days = [dt.date(2002, 7, 1) + dt.timedelta(days=k) for k in range((dt.date(2019, 12, 31) - dt.date(2002, 7, 1)).days + 1)]
    days += [OPS_START + dt.timedelta(days=k) for k in range((dt.date(2026, 10, 10) - OPS_START).days + 1)]
    with ProcessPoolExecutor(4, initializer=B._init) as ex:
        res = list(ex.map(one, days, chunksize=16))
    print({r: res.count(r) for r in sorted(set(res))})
    print("== DONE sev5 inputs", flush=True)


if __name__ == "__main__":
    main()
