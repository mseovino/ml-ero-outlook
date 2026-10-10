"""Isaias Day 1 (12Z Oct 9 - 12Z Oct 10 2026) against WPC's provisional UFVS, by zone and by verification layer.
Informal case-study numbers (final UFVS ~Oct 14-15). Uses ero/provisional.py copies (data/raw/ufvs_prelim)."""
import datetime as dt

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

from ero import grid, provisional, ufvs, wpc
from ero.verify import WPC_NOMINAL

V = dt.date(2026, 10, 9)
L = grid.land_mask()
LA, LO = grid.LAT2D, grid.LON2D


def poly(txt):
    return contains_xy(Polygon([(-int(x[4:]) / 100, int(x[:4]) / 100) for x in txt.split()]), LO, LA)


provisional.truth(V)  # refresh the provisional copies
saved, ufvs.RAW_DIR = ufvs.RAW_DIR, provisional.PRELIM_UFVS
try:
    lay = {k: ufvs._rasterize_day(V, [k]) for k in ufvs.LAYERS}
finally:
    ufvs.RAW_DIR = saved
lay = {k: (v if v is not None else np.zeros(L.shape, bool)) & L for k, v in lay.items()}
obs = lay["ST4gFFG"] | lay["ST4gARI"] | lay["LSRFLASH"] | lay["LSRREG"] | lay["USGS"]
c01 = wpc.issued_for(dt.date(2026, 10, 10), cycle=1)
c08 = wpc.issued_for(V)
c16 = wpc.issued_for(V, cycle=16)
Z = {"core Pensacola-Tyndall": (LA >= 30) & (LA <= 31.5) & (LO >= -87.5) & (LO <= -85.5),
     "MPD1465 Big Bend-S GA": poly("31708495 31708377 31438297 30938261 30198248 29148264 29118300 29458338 29908383 "
                                   "29988416 29748453 29618496 30138504 30768545 31118563 31508546"),
     "MPD1466 inland AL-W GA": poly("33738506 33408422 32598376 31858404 31518556 31118593 31078684 31778756 32428791 "
                                    "33238768 33728683"),
     "WPC 01Z HIGH": c01[1] >= 4,
     "WPC 01Z MDT (not HIGH)": c01[1] == 3}
P = {k: np.load(f"output/live/20261009/{f}")["prob"] for k, f in
     (("v1.0", "day1.npz"), ("v1.2", "day1_v12.npz"), ("v1.4c", "day1_v14.npz"))}
print(f"verified land cells (CONUS): {obs.sum()} | by layer: " +
      ", ".join(f"{k} {v.sum()}" for k, v in lay.items()))
for name, R in Z.items():
    R = R & L
    src = {k: int((v & R).sum()) for k, v in lay.items()}
    print(f"{name:24s}: {obs[R].sum()}/{R.sum()} verified ({obs[R].mean() * 100:.0f}%) | layers {src} | " +
          " | ".join(f"{k} mean {p[R].mean() * 100:.0f}%" for k, p in P.items()))
rest = L & ~(Z["core Pensacola-Tyndall"] | Z["MPD1465 Big Bend-S GA"] | Z["MPD1466 inland AL-W GA"])
for k, p in P.items():
    print(f"{k} false alarms outside the three zones: {int((rest & (p >= .4)).sum())} cells >= 40%, "
          f"{int((rest & (p >= .4) & obs).sum())} verified")
    for lo, hi in ((0.40, 0.55), (0.55, 0.70), (0.70, 1.01)):
        m = L & (p >= lo) & (p < hi)
        print(f"   {int(lo * 100)}-{int(min(hi, 1) * 100)}%: {m.sum()} cells, verified {obs[m].mean() * 100:.0f}%" if m.any() else "")
y = obs[L].astype(float)
bs = {k: float(np.mean((p[L] - y) ** 2)) for k, p in P.items()}
bw = {nm: float(np.mean((WPC_NOMINAL[c[1][L]] - y) ** 2)) for nm, c in (("WPC 08Z", c08), ("WPC 16Z", c16)) if c is not None}
print("CONUS Brier: " + ", ".join(f"{k} {v:.5f}" for k, v in {**bs, **bw}.items()))
print("vs WPC 08Z: " + ", ".join(f"{k} {100 * (1 - v / bw['WPC 08Z']):+.0f}%" for k, v in bs.items()))
