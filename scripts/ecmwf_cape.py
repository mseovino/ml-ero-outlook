"""ECMWF IFS HRES MU CAPE per ERO day (VALIDATION.md section 48).

The 00Z HRES reaches ECMWF open data at ~07:34Z (all mirrors), after the 07:05Z run, so (section 48 deployment rule)
init D uses the 12Z HRES of D-1: Day d window 12Z(D+d-1)..12Z(D+d) = steps 24+24(d-1) .. 48+24(d-1) of that run,
3-hourly. Per 0.25-deg point the day max over those steps; per 0.5-deg cell of our grid the max / mean over the 3x3
points within +-0.25 deg of the cell centre -> data/processed/ec_cape/<init>.npz keys "<d>_ec_cape_max",
"<d>_ec_cape_mean" (J/kg, float32, NaN where any step is missing).
    python -m scripts.ecmwf_cape START END [workers]     (init dates YYYYMMDD, inclusive)
"""
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C, grid
from ero.aiens import ECMWF_BASE, _get
from ero.gefs import _ECCODES_LOCK  # eccodes' definitions parser is not thread-safe

OUT = C.PROCESSED / "ec_cape"
OUT.mkdir(parents=True, exist_ok=True)
STEPS = {d: list(range(24 + 24 * (d - 1), 48 + 24 * (d - 1) + 1, 3)) for d in (1, 2, 3, 4, 5)}


def _mucape(run, step):
    """Global 0.25-deg mucape rolled to lon 0..359.75 (721 x 1440, lat 90..-90), or None."""
    import eccodes
    base = f"{ECMWF_BASE}/{run:%Y%m%d}/{run:%H}z/ifs/0p25/oper/{run:%Y%m%d%H}0000-{step}h-oper-fc"
    try:
        idx = [json.loads(ln) for ln in _get(base + ".index").decode().splitlines()]
    except Exception:
        return None
    m = [r for r in idx if r.get("param") == "mucape"]
    if not m:
        return None
    off, n = m[0]["_offset"], m[0]["_length"]
    blob = _get(base + ".grib2", headers={"Range": f"bytes={off}-{off + n - 1}"})
    with _ECCODES_LOCK:
        return _decode(blob)


def _decode(blob):
    import eccodes
    h = eccodes.codes_new_from_message(blob)
    try:
        nj, ni = eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni")
        v = eccodes.codes_get_values(h).astype(np.float32).reshape(nj, ni)
        assert abs(eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees") - 90) < 1e-6
        lon0 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
    finally:
        eccodes.codes_release(h)
    return np.roll(v, int(round((lon0 % 360) / 0.25)), axis=1)  # column j -> longitude 0.25 j (open data starts at 180)


def _to_cells(g):
    """(max, mean) per 0.5-deg cell over the 3x3 0.25-deg points within +-0.25 deg of the centre."""
    iy = np.rint((90 - grid.LAT2D) / 0.25).astype(int)
    ix = np.rint((grid.LON2D % 360) / 0.25).astype(int)
    stack = np.stack([g[iy + a, (ix + b) % 1440] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    return stack.max(0), stack.mean(0)


def one(init):
    out = OUT / f"{init:%Y%m%d}.npz"
    if out.exists():
        return init, "exists"
    run = dt.datetime.combine(init - dt.timedelta(days=1), dt.time(12))
    res, missing = {}, 0
    for d, steps in STEPS.items():
        day = None
        for s in steps:
            v = _mucape(run, s)
            if v is None:
                missing += 1
                day = None
                break
            day = v if day is None else np.maximum(day, v)
        if day is None:
            res[f"{d}_ec_cape_max"] = res[f"{d}_ec_cape_mean"] = np.full((grid.NY, grid.NX), np.nan, np.float32)
        else:
            mx, mn = _to_cells(day)
            res[f"{d}_ec_cape_max"], res[f"{d}_ec_cape_mean"] = mx.astype(np.float32), mn.astype(np.float32)
    np.savez_compressed(out, **res)
    return init, f"ok (missing steps {missing})"


def main(start, end, workers=6):
    d0, d1 = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (start, end))
    inits = [d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1)]
    with ThreadPoolExecutor(int(workers)) as ex:
        for k, (i, st) in enumerate(ex.map(one, inits), 1):
            if st != "exists" and ("missing steps 0" not in st or k % 25 == 0):
                print(f"[{k}/{len(inits)}] {i:%Y%m%d}: {st}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
