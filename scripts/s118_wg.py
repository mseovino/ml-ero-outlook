"""Section 118: the deployed Days 4-5 W + G fixes (scripts/d45_base.wg) with an optional exemption mask for G."""
import numpy as np

from ero import grid
from scripts.d45_base import COOL


def wg(fr, p, exempt=None):
    """As d45_base.wg; cells where exempt is True are not capped by G (W unchanged)."""
    from scripts.lowrate_cal import apply_map, fit_map
    q = p.copy()
    mo = (fr.valid // 100).to_numpy()
    for day in (4, 5):
        dm = (fr.day == day).to_numpy() & (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & (p >= 0.05) & (fr.cape_max.to_numpy() < 500)
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a, b = fit_map(p[tr], fr.label.values[tr], fr.valid.values[tr])
            q[te] = apply_map(p[te], a, b, True)
    rate = np.fmax(fr.ag_peak6.to_numpy(float), fr.gf_peak6.to_numpy(float))
    pac = (fr.region == "WEST").to_numpy() & (grid.LON2D[fr.iy, fr.ix] < -117)
    with np.errstate(invalid="ignore"):
        m = (q >= 0.15) & (fr.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
    if exempt is not None:
        m &= ~exempt
    q[m] = 0.14
    return q
