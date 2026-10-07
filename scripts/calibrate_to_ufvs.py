"""Per-region MRMS pixel thresholds chosen so our label coverage matches WPC's UFVS on overlapping days.

For each region, pick the threshold whose label coverage is closest to UFVS coverage (ties broken by CSI).
Prints the table and the dict for ero/mrms.py REGION_MIN_PIXELS.
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import grid, mrms, ufvs
from ero import labels as L

THRESHOLDS = [10, 20, 30, 40, 50, 65, 80, 100]

z = np.load(L.LABELS_PATH)
reports = {d: (g & L.REPORT) > 0 for d, g, h in zip(z["dates"], z["labels"], z["has_mrms"]) if h}
U = ufvs.load()
import os, json
END = int(os.environ.get("CAL_END", "99999999"))
days = sorted(d for d in set(U) & set(reports) if d <= END)
land = grid.land_mask()
reg = grid.region_of(grid.LAT2D, grid.LON2D)
masks = {r: land & (reg == r) for r in grid.REGIONS}

acc = {(r, t): [0, 0, 0] for r in grid.REGIONS for t in THRESHOLDS}  # ours, ufvs, both
ufvs_cov = {r: 0 for r in grid.REGIONS}
for d in days:
    dd = dt.date(d // 10000, d // 100 % 100, d % 100)
    counts = np.load(mrms.day_path(dd))
    u = U[d]
    for t in THRESHOLDS:
        obs = reports[d].copy()
        for name in ("ari", "ffg"):
            iy, ix = np.nonzero(counts[name] >= t)
            obs |= grid.points_within(mrms.BOX_LATS[iy], mrms.BOX_LONS[ix])
        for r, m in masks.items():
            a = acc[(r, t)]
            a[0] += obs[m].sum()
            a[1] += u[m].sum()
            a[2] += (obs[m] & u[m]).sum()

rows = []
for (r, t), (o, u, b) in acc.items():
    rows.append(dict(region=r, t=t, ratio=o / max(u, 1), csi=b / max(o + u - b, 1)))
df = pd.DataFrame(rows)
print(f"{len(days)} overlap days")
print(df.pivot(index="region", columns="t", values="ratio").round(2).to_string())
print(df.pivot(index="region", columns="t", values="csi").round(3).to_string())

choice = {}
for r, g in df.groupby("region"):
    g = g.assign(err=(np.log(g.ratio.clip(lower=1e-3))) ** 2)
    choice[r] = int(g.sort_values(["err", "csi"], ascending=[True, False]).iloc[0].t)
print("\nREGION_MIN_PIXELS =", {r: choice[r] for r in grid.REGIONS})
if os.environ.get("CAL_OUT"):
    open(os.environ["CAL_OUT"], "w").write(json.dumps({r: choice[r] for r in grid.REGIONS}))
    print("wrote", os.environ["CAL_OUT"])
