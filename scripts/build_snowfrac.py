"""Section 40 input S (snow fraction): per lead day, the share of each 0.5-deg cell's ETOPO1 area above the snow level
(GEFS-control freezing level MSL - 300 m). Freezing level AGL from the precip-type add-on (ero.stack.ptype_fields,
cached in data/processed/v12_addons for 2025-07-02 .. 2026-10-06), plus the psfc-based model elevation of the same
cycle and window (standard atmosphere, as in ptype_fields). Terrain quantiles: data/processed/terrain_hyps.npz.
    python -m scripts.build_snowfrac   -> data/processed/snowfrac/<init>.npz ("<day>_snow_frac", Days 1-3)
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, gefs3, stack

OUT = C.PROCESSED / "snowfrac"
SNOW_OFFSET = 300.0


def _elev(init, day):
    with np.load(gefs3.cycle_path(init)) as z:
        fh, ps = list(z["fhrs"]), z["ctl_psfc"]
        ii = [fh.index(h) for h in C.day_fhrs(day) if h in fh]
        if not ii:
            return None
        return 44330.8 * (1 - (ps[ii].mean(0) / 101325.0) ** 0.190263)


def snow_frac(init, day, fzl_agl_km=None):
    """Fraction of cell area above the snow level for one init/day (NaN where inputs are missing)."""
    from scripts.build_terrain import frac_above
    q = np.load(C.PROCESSED / "terrain_hyps.npz")["q"]
    if fzl_agl_km is None:
        fzl_agl_km = stack.ptype_fields(init, day)["ptype_fzl_agl_km"]
    elev = _elev(init, day)
    if elev is None:
        return np.full(q.shape[1:], np.nan, np.float32)
    level = np.asarray(fzl_agl_km, float) * 1000.0 + elev - SNOW_OFFSET
    f = frac_above(q, np.nan_to_num(level, nan=1e5))
    return np.where(np.isfinite(fzl_agl_km), f, np.nan).astype(np.float32)


def one(init_int):
    p = OUT / f"{init_int}.npz"
    if p.exists():
        return "exists"
    init = dt.datetime.strptime(str(init_int), "%Y%m%d")
    if not gefs3.cycle_path(init).exists():
        return "no cycle"
    a = C.PROCESSED / "v12_addons" / f"{init_int}.npz"
    out = {}
    for day in (1, 2, 3):
        fz = None
        if a.exists():
            with np.load(a) as z:
                k = f"{day}_ptype_fzl_agl_km"
                fz = z[k] if k in z.files else None
        out[f"{day}_snow_frac"] = snow_frac(init, day, fz)
    np.savez_compressed(p, **out)
    return "ok"


def main():
    OUT.mkdir(exist_ok=True)
    d0, d1 = dt.date(2025, 7, 2), dt.date(2026, 10, 15)
    inits = [int(f"{d0 + dt.timedelta(days=k):%Y%m%d}") for k in range((d1 - d0).days + 1)]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, inits, chunksize=8))
    print({r: res.count(r) for r in set(res)})
    from ero import grid
    L = grid.land_mask()
    z = np.load(OUT / "20261014.npz")
    m = (grid.LAT2D >= 39) & (grid.LAT2D <= 41.2) & (grid.LON2D >= -109.1) & (grid.LON2D <= -105.5) & L
    print("2026-10-14 Day 1 NW CO snow fraction p10/50/90:", np.nanpercentile(z["1_snow_frac"][m], [10, 50, 90]).round(2),
          "| CONUS land share > 0.5:", round(float(np.nanmean(z["1_snow_frac"][L] > 0.5)), 3))


if __name__ == "__main__":
    main()
