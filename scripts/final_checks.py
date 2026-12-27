"""Live: the last checks on the impact-scale outlook, Days 1-3, overnight and updates (VALIDATION.md 311). Two parts, each with its own switch.
HIGH_NE (forecaster's decision, 2026-12-27): October-May, a High area that lies mostly in the Northeast (38.5N and up, 80.5W and east) is drawn as Moderate (.69).
    Whole areas, so none is cut at the border; Highs elsewhere, the Southeast above all, are never touched.
HOLD (rule C of 305, forecaster's yes on 2026-12-27): all year, a box the low-instability rule held at Slight (.39 in the coverage first guess) that a later step made
    Moderate is a Slight again (.399). Not in the areas of the West Coast rule (251), which decides there. October-May a Moderate area this leaves with fewer than 4 boxes goes too.
Runs after every other step. START in the future, or False below, switches it off."""
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.refs_moderates import small

HIGH_NE, HOLD = True, True
START, MONTHS, E6 = "20261228", (10, 11, 12, 1, 2, 3, 4, 5), 1e-6
L = grid.land_mask()
NE = L & (grid.LAT2D >= 38.5) & (grid.LON2D >= -80.5)
with np.load(C.ROOT / "scripts" / "west_area.npz") as _z:
    COAST = np.asarray(_z["area"]).reshape(L.shape) > 0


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


def step(init, sh, raw, valid):
    """(final grids, the grids before for the days it changed, meta record)."""
    if init < START or not (HIGH_NE or HOLD):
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
        if HIGH_NE and valid[d] // 100 % 100 in MONTHS:
            m = high_ne(x)
            x[m] = .69
            r["high_to_moderate"] = int(m.sum())
        if any(r.values()):
            new[d], pre[d] = x, g
        rec[str(d)] = r
    return new, pre, rec
