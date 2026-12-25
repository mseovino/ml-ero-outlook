"""Live: no Day 1 outlook in the East where no model has rain (VALIDATION.md 295 / 295b; approved by the forecaster 2026-12-25).
Last step of the impact-scale outlook, overnight Day 1 and the Day 1 update ("16z"), October-April, east of 95W: a Marginal or Slight box gets .049 when the
GEFS mean, the HRRR (mean of its two runs) and the AIFS all have less than LIMIT in the box and its eight neighbors. Moderate and High are never touched.
Without the GEFS or a complete HRRR the map stays as it is; without the AIFS the other two decide (as in half of the test).
Off switch: an empty file models/DRY_DAY_OFF, or START in the future."""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

START, OFF = "20261226", C.MODELS / "DRY_DAY_OFF"
LIMIT, MONTHS, WEST_EDGE = .30, (10, 11, 12, 1, 2, 3, 4), -95.0
V20 = {None: "v20_inputs_live_2run", "16z": "v20_inputs_live_2run_u16"}
RUNS = {None: ("18", "00"), "16z": ("06", "12")}


def wettest(gefs, hrrr, aifs=None):
    """Largest amount (inches) of any model in the box and its eight neighbors; a land box without a value counts as wet."""
    L = grid.land_mask()
    x = [np.where(np.isfinite(a), a, np.where(L, np.inf, 0.)) for a in (np.asarray(gefs, float), np.asarray(hrrr, float))]
    if aifs is not None and np.isfinite(np.asarray(aifs, float)[L]).any():
        a = np.asarray(aifs, float)
        x.append(np.where(L, np.where(np.isfinite(a), a, np.inf), 0.))
    return ndi.maximum_filter(np.max(x, 0), 3)


def clear(g, wet, limit=LIMIT):
    """(grid with the dry Marginal / Slight boxes set to .049, the boxes changed)."""
    v = np.nan_to_num(np.asarray(g, float))
    m = (v >= .05 - 1e-6) & (v < .40 - 1e-6) & (wet < limit) & grid.land_mask() & (grid.LON2D >= WEST_EDGE)
    return np.where(m, np.float32(.049), g).astype(np.float32), m


def rain(init, kind=None, v20=None):
    """(wettest grid, models used) of a run from its saved inputs; raises when the GEFS or the HRRR is not there."""
    with np.load(C.PROCESSED / "sev5_inputs" / f"{init}.npz") as z:
        g = z["1_g5_mean24_in"].astype(float)
    with np.load((v20 or C.PROCESSED / V20[kind]) / f"{init}.npz") as z:
        h, a = z["1_hrrr_tot"].astype(float) / 25.4, z["1_aifs_tot"].astype(float) / 25.4 if "1_aifs_tot" in z.files else None
    L = grid.land_mask()
    for n, x in (("GEFS", g), ("HRRR", h)):
        if np.isnan(x[L]).mean() > .02:
            raise ValueError(f"{n} rain missing on {np.isnan(x[L]).mean():.0%} of land")
    return wettest(g, h, a), ["GEFS", "HRRR"] + (["AIFS"] if a is not None and np.isfinite(a[L]).any() else [])


def step(init, sh, valid, kind=None, out=None):
    """(final grids, Day 1 before the step, wettest grid or None, meta record)."""
    if kind not in V20 or 1 not in sh:
        return sh, {}, None, {}
    why = "before the start date" if init < START else "switched off (models/DRY_DAY_OFF)" if OFF.exists() else None if valid[1] // 100 % 100 in MONTHS else "May-September"
    if why is None and out is not None and (out / "meta_v20.json").exists():
        miss = json.loads((out / "meta_v20.json").read_text()).get("hrrr_missing_hours_by_run") or {}
        bad = [f"{r}Z" for r in RUNS[kind] if miss.get(r, 0)]
        why = f"HRRR hours missing ({', '.join(bad)})" if bad else None
    if why:
        return sh, {}, None, {"applied": False, "reason": why}
    wet, models = rain(init, kind)
    new, m = clear(sh[1], wet)
    a, b = np.nan_to_num(sh[1]), np.nan_to_num(new)
    if new.shape != np.shape(sh[1]) or (b > a + 1e-6).any() or not np.array_equal(a[~m], b[~m]) or (a[m] >= .40).any():
        raise ValueError("safety check failed; map unchanged")
    return {**sh, 1: new}, {1: sh[1]}, wet, {"applied": True, "limit_in": LIMIT, "models": models, "marginal_cleared": int((m & (a < .15 - 1e-6)).sum()), "slight_cleared": int((m & (a >= .15 - 1e-6)).sum())}
