"""Redraw archived live forecasts with WPC's internal levels (5/15/25/40/55/70%) from the stored probability grids.

    python -m scripts.internal_maps YYYYMMDD [YYYYMMDD ...]
Writes output/live_internal/<init>/day{N}[_v11]_internal.png; the archive itself is never modified.
"""
import datetime as dt
import sys

import numpy as np

from ero import config as C, grid, plot

LIVE = C.OUTPUT / "live"


def draw(init):
    src = LIVE / init
    out = C.OUTPUT / "live_internal" / init
    out.mkdir(parents=True, exist_ok=True)
    d0 = dt.datetime.strptime(init, "%Y%m%d")
    for f in sorted(src.glob("day*.npz")):
        day = int(f.stem[3:])
        z = np.load(f)
        valid = d0 + dt.timedelta(days=day - 1)
        when = f"12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d %Y}  (GEFS {init} 00Z)"
        for key, tag, name in (("prob", "", f"Day {day}: "), ("prob_v11", "_v11", f"v1.1 (experimental) Day {day}: ")):
            if key in z.files:
                prob = np.where(grid.land_mask(), z[key], 0)
                plot.ero_map(prob, name + when, out / f"day{day}{tag}_internal.png", internal=True)
    print(out)


if __name__ == "__main__":
    for i in sys.argv[1:]:
        draw(i)
