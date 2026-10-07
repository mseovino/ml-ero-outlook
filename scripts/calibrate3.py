"""Per-region scale on the Stage IV empirical 5-yr ARI so v3 label coverage matches WPC's UFVS.

Calibration window: 2024-06-15 .. 2024-12-31 only (the 2025 test year is never used). Prints the table and writes
models/labels3_scale.json, which run_v3.ps1 passes to labels3.build.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ero import config as C, grid, labels3, ufvs

import os
START = dt.date.fromisoformat(os.environ.get("CAL3_START", "2024-06-15"))
END = dt.date.fromisoformat(os.environ.get("CAL3_END", "2024-12-31"))
SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5]
OUT = Path(os.environ.get("CAL3_OUT", C.MODELS / "labels3_scale.json"))

U = ufvs.load()
reps = labels3.report_grids(range(START.year, END.year + 1))
land = grid.land_mask()
reg = grid.region_of(grid.LAT2D, grid.LON2D)
masks = {r: land & (reg == r) for r in grid.REGIONS}
acc = {(r, s): [0, 0, 0] for r in grid.REGIONS for s in SCALES}
n_days = 0
d = START
while d <= END:
    key = int(d.strftime("%Y%m%d"))
    if key in U:
        rep = reps.get(d)
        rep_g = grid.points_within(rep.lat.values, rep.lon.values) if rep is not None else np.zeros_like(land)
        ok = True
        for s in SCALES:
            st = labels3.st4_grid(d, {r: s for r in grid.REGIONS})
            if st is None:
                ok = False
                break
            obs = st | rep_g
            for r, m in masks.items():
                a = acc[(r, s)]
                a[0] += obs[m].sum()
                a[1] += U[key][m].sum()
                a[2] += (obs[m] & U[key][m]).sum()
        n_days += ok
    d += dt.timedelta(days=1)

rows = [dict(region=r, scale=s, ratio=o / max(u, 1), csi=b / max(o + u - b, 1)) for (r, s), (o, u, b) in acc.items()]
df = pd.DataFrame(rows)
print(f"{n_days} calibration days with Stage IV + UFVS")
print(df.pivot(index="region", columns="scale", values="ratio").round(2).to_string())
print(df.pivot(index="region", columns="scale", values="csi").round(3).to_string())
choice = {}
for r, g in df.groupby("region"):
    g = g.assign(err=np.log(g.ratio.clip(lower=1e-3)) ** 2)
    choice[r] = float(g.sort_values(["err", "csi"], ascending=[True, False]).iloc[0].scale)
OUT.write_text(json.dumps(choice, indent=1))
print("scale:", choice, "->", OUT)
