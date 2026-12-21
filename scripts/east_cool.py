"""East cool-season limits on the impact-scale MDT (VALIDATION.md 185 / 187; forecaster decision 2026-12-21).
Last step of the live impact layer, valid months Oct-May, all regions except Pacific and WEST other:
  Day 3    : MDT that exists only because of the .30 -> .40 remap is shown at .39 (section 185, candidate R).
  Days 4-5 : each connected area of values >= .25 is judged as a whole. If more than half of its cells are in the
             Northeast, the whole area is shown at .24 (plain SLGT), on both sides of the region line. Other areas are
             unchanged. Forecaster judgment, not a skill result.
Cells that lose MDT are returned as the "higher-end potential" mask (hatched on the map).
Rollback: ENABLED = False. Values before this step are kept in day*_impactov.npz as pre_ec."""
import numpy as np
from scipy import ndimage as ndi

from scripts.impact_overlay import COOL, day_rules, mdt_remap

ENABLED = True
WEST = ("Pacific", "WEST other", "")
NE_TOP, NE_SHOW = 0.25, 0.24


def apply(g, cal, day, valid, model):
    """(new grid, hatch mask) or None where the step does not apply. g = final grid; cal = calibrated grid after the remap."""
    if not ENABLED or day < 3 or valid // 100 % 100 not in COOL:
        return None
    reg = np.array(model["cell_region"], object).reshape(g.shape).astype(str)
    east = ~np.isin(reg, WEST)
    q = np.nan_to_num(g)
    mdt = east & (q >= 0.40)
    if day == 3:
        edge = float(mdt_remap(np.array([0.40]), day_rules(model, 3)[0])[0])   # calibrated .40 on the remapped scale
        hatch = mdt & (q < 0.70) & (np.nan_to_num(cal) < edge - 1e-6)
        return np.where(hatch, 0.39, g), hatch
    lab, n = ndi.label(east & (q >= NE_TOP), structure=np.ones((3, 3)))
    cap = np.zeros(g.shape, bool)
    for i in range(1, n + 1):
        a = lab == i
        if (reg[a] == "NE").mean() > 0.5:
            cap |= a
    return np.where(cap, NE_SHOW, g), cap & mdt
