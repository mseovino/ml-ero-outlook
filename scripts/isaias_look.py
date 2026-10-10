"""Isaias so far (look only; nothing written to project caches): MRMS FLASH ARI/FFG exceedance since 12Z Oct 9 and
radar 12-h QPE ending 00Z Oct 10, vs our 00Z Oct 9 Day 1 forecasts in three areas."""
import datetime as dt

import numpy as np
import requests

from ero import grid, mrms

L = grid.land_mask()
LA, LO = grid.LAT2D, grid.LON2D
REGS = {"core Pensacola-Tyndall": (LA >= 30) & (LA <= 31.5) & (LO >= -87.5) & (LO <= -85.5),
        "Big Bend / Nature Coast": (LA >= 28.5) & (LA <= 30.5) & (LO >= -84.5) & (LO <= -82.5),
        "inland north of 31.5N": (LA > 31.5) & (LA <= 33) & (LO >= -88) & (LO <= -84)}
from shapely.geometry import Polygon
from shapely import contains_xy


def _poly(txt):
    return contains_xy(Polygon([(-int(x[4:]) / 100, int(x[:4]) / 100) for x in txt.split()]), LO, LA)


REGS["MPD1465 Big Bend-S GA"] = _poly("31708495 31708377 31438297 30938261 30198248 29148264 29118300 29458338 29908383 "
                                      "29988416 29748453 29618496 30138504 30768545 31118563 31508546")
REGS["MPD1466 inland AL-W GA"] = _poly("33738506 33408422 32598376 31858404 31518556 31118593 31078684 31778756 32428791 "
                                       "33238768 33728683")
from ero import wpc
_c = wpc.issued_for(dt.date(2026, 10, 10), cycle=1)
if _c is not None:
    REGS["WPC 01Z HIGH"] = _c[1] >= 4
    REGS["WPC 01Z MDT (not HIGH)"] = _c[1] == 3
s = requests.Session()
import sys
END = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # hour on Oct 10 (0 = the 00:36Z look)
times = [dt.datetime(2026, 10, 9, h) for h in (15, 18, 21)] +     ([dt.datetime(2026, 10, 10, 0, 36)] if END == 0 else [dt.datetime(2026, 10, 10, h) for h in range(0, END + 1, 3)])
thr = mrms._box_thresholds()
lat_b, lon_b, nfiles = [], [], 0
for name, (prod, t_ex) in mrms.PRODUCTS.items():
    ex = np.zeros((mrms.NJ, mrms.NI), bool)
    for t in times:
        msg = mrms._fetch(prod, t, s)
        if msg is None:
            print("missing", prod, t)
            continue
        nfiles += 1
        ex |= mrms._decode(msg) >= t_ex
    box = ex.reshape(mrms.NJ // mrms.BOX, mrms.BOX, mrms.NI // mrms.BOX, mrms.BOX).sum((1, 3))
    iy, ix = np.nonzero(box >= thr)
    lat_b += list(mrms.BOX_LATS[iy]); lon_b += list(mrms.BOX_LONS[ix])
obs = grid.points_within(np.array(lat_b), np.array(lon_b)) & L if lat_b else np.zeros(L.shape, bool)
print(f"FLASH files used: {nfiles}; exceeding boxes: {len(lat_b)}; 0.5-deg cells verified so far (CONUS): {obs.sum()}")
msg = mrms._fetch("RadarOnly_QPE_12H_00.00", dt.datetime(2026, 10, 10, 0), s)
q = mrms._decode(msg) / 25.4 if msg is not None else None
if END and q is not None:
    m2 = mrms._fetch(f"RadarOnly_QPE_{END:02d}H_00.00", dt.datetime(2026, 10, 10, END), s)
    q = q + np.maximum(mrms._decode(m2), 0) / 25.4 if m2 is not None else q
print(f"window so far: 12Z Oct 9 -> {times[-1]:%H:%MZ} Oct 10")
for name, R in REGS.items():
    R = R & L
    line = f"{name:24s}: {int(obs[R].sum())}/{int(R.sum())} cells verified so far ({obs[R].mean() * 100:.0f}%)"
    if q is not None:
        la0, lo0 = LA[R].min() - .25, LO[R].min() - .25
        la1, lo1 = LA[R].max() + .25, LO[R].max() + .25
        j0, j1 = int((mrms.LAT0 - la1) / mrms.D), int((mrms.LAT0 - la0) / mrms.D)
        i0, i1 = int((lo0 - mrms.LON0) / mrms.D), int((lo1 - mrms.LON0) / mrms.D)
        sub = q[j0:j1, i0:i1]
        sub = sub[sub >= 0]
        line += f" | radar QPE since 12Z: max {sub.max():.1f} in, 99th pct {np.percentile(sub, 99):.1f} in"
    for k, f, key in (("v1.0", "day1.npz", "prob"), ("v1.2", "day1_v12.npz", "prob"), ("v1.4c", "day1_v14.npz", "prob")):
        p = np.load(f"output/live/20261009/{f}")[key]
        line += f" | {k} mean {p[R].mean() * 100:.0f}%"
    print(line)
