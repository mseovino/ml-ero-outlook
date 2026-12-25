"""East cool-season limits on the impact-scale MDT (VALIDATION.md 185 / 187; forecaster decision 2026-12-21).
Last step of the live impact layer, valid months Oct-May, all regions except Pacific and WEST other:
  Day 3    : MDT that exists only because of the .30 -> .40 remap is shown at .39 (section 185, candidate R).
  Days 4-5 : each connected area of values >= .25 is judged as a whole. If more than half of its cells are in the
             Northeast, the whole area is shown at .24 (plain SLGT), on both sides of the region line. Other areas are
             unchanged. Forecaster judgment, not a skill result.
  Days 3-5 : then (section 189) a remaining MDT needs instability or wet ground: GEFS-mean CAPE >= 150 J/kg (max of the valid
             day) or 0-10 cm soil moisture at the start of the valid day at or above the cell's Oct-May 80th percentile
             (scripts/east_soil_q80.npz, 2021-2026); else .39. In the Northeast only CAPE counts (189b).
             Day 3 outside the Northeast: >= 3 in of GEFS-mean rain on wet ground keeps, or gives back, an MDT (189c). HIGH is unchanged. Missing inputs -> unchanged.
Since 281 scripts/east_long.py redraws Day 3 outside the Northeast after this step; there these rules are only the fallback.
Cells that lose MDT are returned as the "higher-end potential" mask (hatched on the map).
Rollback: ENABLED = False (all) or GATE = False (section 189 only). Values before this step are kept in day*_impactov.npz as pre_ec."""
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from scripts.impact_overlay import COOL, day_rules, mdt_remap

ENABLED = True
GATE, CAPE_MIN = True, 150.0   # section 189
SOIL_Q80 = Path(__file__).with_name("east_soil_q80.npz")   # in git, not in models/: the static bundle and its manifest stay as they are
RAIN_KEEP = 3.0   # section 189c, in; None = off
NE_WET_OK = False   # section 189b: in the Northeast wet ground alone does not keep an MDT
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


def gate_inputs(init, days):
    """{day: (CAPE max, soil moisture at the start of the valid day, 24-h rain in inches)} from the run's own 00Z GEFS mean: the cached cycle, else
    a direct fetch. Days that cannot be read are left out."""
    import datetime as dt

    from ero import gefs
    t0 = dt.datetime.strptime(str(init), "%Y%m%d")
    out, cyc = {}, None
    try:
        cyc = gefs.load_cycle(t0, ext=True)
    except Exception:
        pass
    for d in days:
        f0 = (d - 1) * 24 + 12
        want = [f0 + h for h in (0, 6, 12, 18, 24)]
        try:
            if cyc is not None and set(want) <= {int(f) for f in cyc["fhrs"]}:
                fh = [int(f) for f in cyc["fhrs"]]
                cape, soil = cyc["mean_cape"][[fh.index(f) for f in want]], cyc["mean_soilw"][fh.index(f0)]
                rain = cyc["mean_apcp"][[fh.index(f) for f in want[1:]]].sum(0)
            else:
                key = {k: gefs.MEAN_FIELDS[k] for k in ("cape", "soilw", "apcp")}
                got = [gefs.fetch_fields(t0, "geavg", f, {k: key[k] for k in (("cape", "soilw") if f == f0 else ("cape", "apcp"))}) for f in want]
                cape, soil, rain = np.stack([g["cape"] for g in got]), got[0]["soilw"], sum(g["apcp"] for g in got[1:])
            out[d] = (np.nanmax(np.asarray(cape, float), 0), np.asarray(soil, float), np.asarray(rain, float) / 25.4)
        except Exception as e:
            print(f"east_cool gate day {d}: {str(e)[:120]}")
    return out


def gate(g, cape, soil, rain, q80, valid, model, before=None):
    """Section 189: (new grid, cells lowered from MDT to .39, cells given back). before = the grid ahead of the 187 step (Day 3 only)."""
    reg = np.array(model["cell_region"], object).reshape(g.shape).astype(str)
    q = np.nan_to_num(g)
    cut = ~np.isin(reg, WEST) & (q >= 0.40) & (q < 0.70) & (cape < CAPE_MIN) & ((soil < q80) | ((reg == "NE") & (not NE_WET_OK)))   # NaN CAPE or soil -> unchanged (NE: NaN CAPE)
    if valid // 100 % 100 not in COOL:
        cut[:] = False
    back = np.zeros(g.shape, bool)
    if RAIN_KEEP is not None and before is not None and valid // 100 % 100 in COOL:   # 189c: long-duration heavy rain, e.g. upslope
        b = np.nan_to_num(before)
        strong = ~np.isin(reg, WEST + ("NE",)) & (rain >= RAIN_KEEP) & (soil >= q80) & (b >= 0.40) & (b < 0.70)
        back, cut = strong & (q < 0.40), cut & ~strong
        g = np.where(back, before, g)
    return np.where(cut, 0.39, g), cut, back
