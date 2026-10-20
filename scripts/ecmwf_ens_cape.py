"""ECMWF IFS ENS MU CAPE per ERO day (VALIDATION.md section 48b). Same window rule as scripts/ecmwf_cape.py (init D
uses the 12Z run of D-1), 6-hourly steps, all 51 members (control + 50 perturbed). Each member field is reduced on
arrival to our 0.5-deg cells (max over the 3x3 0.25-deg points), so nothing large is stored.
-> data/processed/ec_ens_cape/<init>.npz: "<d>_ens_mean" (member mean of the day max, J/kg), "<d>_ens_p500",
"<d>_ens_p1000" (fraction of members with day max >= 500 / >= 1000 J/kg), "<d>_n_members"; NaN where a step is missing.
    python -m scripts.ecmwf_ens_cape START END [inits_in_parallel]
"""
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C, grid
from ero.aiens import ECMWF_BASE, _get
from ero.gefs import _ECCODES_LOCK  # eccodes' definitions parser is not thread-safe
from scripts.ecmwf_cape import _to_cells

OUT = C.PROCESSED / "ec_ens_cape"
OUT.mkdir(parents=True, exist_ok=True)
STEPS = {d: list(range(24 + 24 * (d - 1), 48 + 24 * (d - 1) + 1, 6)) for d in (1, 2, 3, 4, 5)}
POOL = ThreadPoolExecutor(24)


def _member_cells(base, m):
    import eccodes
    blob = _get(base + ".grib2", headers={"Range": f"bytes={m['_offset']}-{m['_offset'] + m['_length'] - 1}"})
    with _ECCODES_LOCK:
        h = eccodes.codes_new_from_message(blob)
        try:
            v = eccodes.codes_get_values(h).astype(np.float32).reshape(eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni"))
            lon0 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        finally:
            eccodes.codes_release(h)
    v = np.roll(v, int(round((lon0 % 360) / 0.25)), axis=1)
    return int(m.get("number") or 0), _to_cells(v)[0]


def _step(run, step):
    """{member: cell-max grid} for one step, or None if the step is missing."""
    base = f"{ECMWF_BASE}/{run:%Y%m%d}/{run:%H}z/ifs/0p25/enfo/{run:%Y%m%d%H}0000-{step}h-enfo-ef"
    try:
        idx = [json.loads(ln) for ln in _get(base + ".index").decode().splitlines()]
    except Exception:
        return None
    ms = [r for r in idx if r.get("param") == "mucape"]
    if len(ms) < 40:
        return None
    return dict(POOL.map(lambda m: _member_cells(base, m), ms))


def one(init):
    out = OUT / f"{init:%Y%m%d}.npz"
    if out.exists():
        return init, "exists"
    run = dt.datetime.combine(init - dt.timedelta(days=1), dt.time(12))
    cache, res, miss = {}, {}, 0
    for d, steps in STEPS.items():
        day = None
        for s in steps:
            if s not in cache:
                cache[s] = _step(run, s)
            g = cache[s]
            if g is None:
                miss += 1
                day = None
                break
            mem = sorted(g)
            arr = np.stack([g[k] for k in mem])
            day = arr if day is None else np.maximum(day, arr)
        if day is None:
            nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
            res.update({f"{d}_ens_mean": nan, f"{d}_ens_p500": nan, f"{d}_ens_p1000": nan, f"{d}_n_members": np.int16(0)})
        else:
            res.update({f"{d}_ens_mean": day.mean(0).astype(np.float32), f"{d}_ens_p500": (day >= 500).mean(0).astype(np.float32),
                        f"{d}_ens_p1000": (day >= 1000).mean(0).astype(np.float32), f"{d}_n_members": np.int16(len(day))})
        for s in [s for s in cache if s < steps[-1]]:
            cache.pop(s, None)  # keep only the shared boundary step
    np.savez_compressed(out, **res)
    return init, f"ok (missing steps {miss})"


def main(start, end, par=2):
    d0, d1 = (dt.datetime.strptime(x, "%Y%m%d").date() for x in (start, end))
    inits = [d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1)]
    with ThreadPoolExecutor(int(par)) as ex:
        for k, (i, st) in enumerate(ex.map(one, inits), 1):
            if st != "exists" and ("missing steps 0" not in st or k % 10 == 0):
                print(f"[{k}/{len(inits)}] {i:%Y%m%d}: {st}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
