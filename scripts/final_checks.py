"""Live: the last checks on the impact-scale outlook, Days 1-3, overnight and updates (VALIDATION.md 311). Three parts, each with its own switch.
HIGH_NE (forecaster's decision, 2026-12-27): October-May, a High area that lies mostly in the Northeast (38.5N and up, 80.5W and east) is drawn as Moderate (.69).
    Whole areas, so none is cut at the border; Highs elsewhere, the Southeast above all, are never touched.
HOLD (rule C of 305, forecaster's yes on 2026-12-27): all year, a box the low-instability rule held at Slight (.39 in the coverage first guess) that a later step made
    Moderate is a Slight again (.399). Not in the areas of the West Coast rule (251), which decides there. October-May a Moderate area this leaves with fewer than 4 boxes goes too.
NORTH_CAP (320b, forecaster's yes on 2026-12-27): October-May, Days 2-3, at most this many Moderate boxes in the Bay Area + rest of N California (areas 2 and 3 of 251). The boxes
    where PP has most often been a Moderate stay (table north_place.npz, PP 2007-2024), the others are Slights (.399). Highs stay and count. 0 switches it off.
Runs after every other step. START in the future, or False below, switches it off."""
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.refs_moderates import small

HIGH_NE, HOLD, NORTH_CAP = True, True, 18
START, MONTHS, E6 = "20261228", (10, 11, 12, 1, 2, 3, 4, 5), 1e-6
L = grid.land_mask()
NE = L & (grid.LAT2D >= 38.5) & (grid.LON2D >= -80.5)
with np.load(C.ROOT / "scripts" / "west_area.npz") as _z:
    _a = np.asarray(_z["area"]).reshape(L.shape)
    COAST, NORTH = _a > 0, np.isin(_a, (2, 3)) & L
with np.load(C.ROOT / "scripts" / "north_place.npz") as _z:
    PLACE = _z["place"].astype(float)


def high_ne(g):
    """Boxes of High areas (touching boxes, corners included) with more than half of their boxes in the Northeast."""
    h = (np.nan_to_num(g) >= .70 - E6) & L
    o = np.zeros_like(h)
    if (h & NE).any():
        lab, n = ndi.label(h, np.ones((3, 3)))
        for k in range(1, n + 1):
            a = lab == k
            if (a & NE).sum() * 2 > a.sum():
                o |= a
    return o


def held(g, raw):
    """Boxes at Moderate or above whose coverage first guess was held at .39, outside the West Coast areas."""
    return (np.abs(np.nan_to_num(raw) - .39) < 1e-5) & (np.nan_to_num(g) >= .40 - E6) & L & ~COAST


def north_cut(g, cap=None):
    """Moderate boxes of northern California that become Slights: all but the `cap` with the highest place value (the higher value on the map decides a tie)."""
    v, o = np.nan_to_num(np.asarray(g, float)), np.zeros(L.shape, bool)
    m = NORTH & (v >= .40 - E6) & (v < .70 - E6)
    room = max((NORTH_CAP if cap is None else cap) - int((NORTH & (v >= .70 - E6)).sum()), 0)
    if m.sum() > room:
        i = np.argwhere(m)
        o[tuple(i[np.argsort(-(PLACE[m] + 1e-6 * v[m]), kind="stable")[room:]].T)] = True
    return o


def step(init, sh, raw, valid):
    """(final grids, the grids before for the days it changed, meta record)."""
    if init < START or not (HIGH_NE or HOLD or NORTH_CAP):
        return sh, {}, {"applied": False, "reason": "before the start date" if init < START else "switched off"}
    new, pre, rec = dict(sh), {}, {}
    for d in sorted(sh):
        if d > 3:
            continue
        g, r = np.asarray(sh[d], np.float32), {}
        x = g.copy()
        if HOLD and d in raw:
            m = held(x, raw[d])
            x[m] = .399
            r["held_at_slight"] = int(m.sum())
            if m.any() and valid[d] // 100 % 100 in MONTHS:
                q = small(np.nan_to_num(x)) & ~small(np.nan_to_num(g))
                x[q] = .399
                r["left_too_small"] = int(q.sum())
        if NORTH_CAP and d in (2, 3) and valid[d] // 100 % 100 in MONTHS:
            m = north_cut(x)
            x[m] = .399
            r["north_california_cut"] = int(m.sum())
        if HIGH_NE and valid[d] // 100 % 100 in MONTHS:
            m = high_ne(x)
            x[m] = .69
            r["high_to_moderate"] = int(m.sum())
        if any(r.values()):
            new[d], pre[d] = x, g
        rec[str(d)] = r
    return new, pre, rec
