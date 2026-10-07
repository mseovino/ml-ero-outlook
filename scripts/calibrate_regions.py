"""Pick a per-region MRMS pixel threshold so WPC's Day 1 MRGL/SLGT areas verify at the same rates in every region.

Reference: CONUS-wide rates at the 30-pixel threshold. Assumes a WPC category means the same risk everywhere.
Prints a table and the dict to paste into ero/mrms.py.
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import grid, mrms, wpc
from ero import labels as L

THRESHOLDS = [1, 3, 5, 10, 15, 20, 30, 50]
REF = 30

z = np.load(L.LABELS_PATH)
reports = {d: (g & L.REPORT) > 0 for d, g, h in zip(z["dates"], z["labels"], z["has_mrms"]) if h}
W, _ = wpc.load()
rng = np.random.default_rng(1)
days = sorted(rng.choice([d for d in reports if (int(d), 1) in W and d >= 20220211], size=300, replace=False))  # current ERO definitions only
land = grid.land_mask()
reg = grid.region_of(grid.LAT2D, grid.LON2D)

rows = []
for d in days:
    dd = dt.date(d // 10000, d // 100 % 100, d % 100)
    counts = np.load(mrms.day_path(dd))
    w = W[(int(d), 1)]
    for t in THRESHOLDS:
        obs = reports[d].copy()
        for name in ("ari", "ffg"):
            iy, ix = np.nonzero(counts[name] >= t)
            obs |= grid.points_within(mrms.BOX_LATS[iy], mrms.BOX_LONS[ix])
        for r in grid.REGIONS + ["CONUS"]:
            m = land if r == "CONUS" else land & (reg == r)
            for lvl, name in ((1, "MRGL"), (2, "SLGT")):
                sel = m & (w >= lvl)
                rows.append((r, t, name, obs[sel].sum(), sel.sum()))

df = pd.DataFrame(rows, columns=["region", "t", "cat", "hits", "n"]).groupby(["region", "t", "cat"]).sum()
df["freq"] = df.hits / df.n.clip(lower=1)
freq = df.freq.unstack("cat")
target = freq.loc[("CONUS", REF)]
print(f"target (CONUS @ {REF} px): MRGL {target.MRGL:.3f}  SLGT {target.SLGT:.3f}\n")
print(freq.unstack("t").round(3).to_string())

choice = {}
for r in grid.REGIONS:
    n_mrgl = df.loc[(r, REF, "MRGL"), "n"]
    if n_mrgl < 2000:  # too little WPC coverage in this region to calibrate
        choice[r] = REF
        continue
    err = ((freq.loc[r] - target) ** 2).sum(axis=1)
    choice[r] = int(err.idxmin())
print("\nREGION_MIN_PIXELS =", choice)
