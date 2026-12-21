"""West, Oct-May, Days 4-5 (VALIDATION.md 191a, 192b, 193, 194). Last step of the live impact layer, after scripts/east_cool.py.
  Pacific Northwest box (land, lat >= 45N, lon <= 120W): the calibrated value and the issued first guess are multiplied by .35 on dry ground and
      .85 on wet ground (GEFS-mean 0-10 cm soil at the start of the valid day at or above the cell's Oct-May 70th percentile, scripts/pnw_soil_q70.npz)
      and the area rules are run again; only cells in the box change, and only downward. Missing soil -> unchanged.
  OFF, not approved: rest of the West (regions Pacific and WEST other): final values in [.05, .40) times 1.5, kept in [.05, .39]. The Marginal area and every MDT stay as they are.
Values before this step are kept in day*_impactov.npz as pre_wc. Rollback: ENABLED = False (all), PNW = False or REST = False."""
from pathlib import Path

import numpy as np

from scripts.impact_overlay import COOL, day_rules, mdt_remap, rules

ENABLED = True
PNW, K_DRY, K_WET = True, .35, .85
REST, K_REST = False, 1.5   # rest of the West (194): offered 2026-12-21, not approved, off
SOIL_Q70 = Path(__file__).with_name("pnw_soil_q70.npz")


def applies(day, valid):
    return ENABLED and day in (4, 5) and valid // 100 % 100 in COOL


def rest(g, model, box):
    reg = np.array(model["cell_region"], object).reshape(g.shape).astype(str)
    q = np.nan_to_num(g)
    m = np.isin(reg, ("Pacific", "WEST other")) & ~box & (q >= .05) & (q < .40)
    return np.where(m, np.clip(q * K_REST, .05, .39), g)


def pnw(g, cal, raw, soil, q70, box, day, model):
    """g = final grid, cal = calibrated grid, raw = issued first guess. Days 4-5 have no remap, so cal is the calibrated value itself."""
    t, _ = day_rules(model, day)
    k = np.where(box, np.where(soil >= q70, K_WET, K_DRY), 1.)
    new = rules(mdt_remap(cal * k, t), model, raw * k, None, day)
    m = box & np.isfinite(soil) & np.isfinite(q70) & (np.nan_to_num(new) < np.nan_to_num(g))
    return np.where(m, new, g)


def step(init, sh, cal, raw, valid, model, inputs=None):
    """(final grids, grids before the step, meta record). Any failure -> unchanged for that part."""
    sh, before, rec = dict(sh), {}, {}
    days = [d for d in sorted(sh) if applies(d, valid[d])]
    if not days:
        return sh, before, rec
    with np.load(SOIL_Q70) as z:
        q70, box = z["q70"].astype(float), z["box"]
    reg = np.array(model["cell_region"], object).reshape(box.shape).astype(str)
    other = np.isin(reg, ("Pacific", "WEST other")) & ~box
    slgt = lambda g: [int((np.nan_to_num(g)[m] >= .15).sum()) for m in (box, other)]   # Pacific Northwest box, rest of the West
    inp = {}
    if PNW:
        try:
            if inputs is None:
                from scripts.east_cool import gate_inputs as inputs
            inp = inputs(init, days)
        except Exception as e:
            rec["pnw_error"] = str(e)[:150]
    for d in days:
        g0 = g = sh[d]
        r = {"slgt_before": slgt(g0)}
        try:
            if PNW and d in inp:
                g = pnw(g, cal[d], raw[d], inp[d][1], q70, box, d, model)
            elif PNW:
                r["pnw"] = "soil missing; unchanged"
        except Exception as e:
            g, r["pnw_error"] = g0, str(e)[:150]
        if REST:
            g = rest(g, model, box)
        before[d], sh[d] = g0, g
        r["slgt_after"] = slgt(g)
        rec[str(d)] = r
    return sh, before, rec
