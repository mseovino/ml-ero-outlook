"""How much of the UFVS truth falls where it was below freezing (GEFS control 2-m temperature, weighted by when its Day 1 precipitation fell)?

Stage IV counts melted snow and ice as liquid, so heavy snow or freezing rain can exceed FFG/ARI with no flooding.
"""
import datetime as dt
import sys

import numpy as np
import pandas as pd

from ero import config as C, gefs3, grid, ufvs

TMAX_F = float(sys.argv[1]) if len(sys.argv) > 1 else 32.0
U = ufvs.load()
land = grid.land_mask()
rows = []
for v, g in sorted(U.items()):
    g = g & land
    if not g.any():
        continue
    init = dt.datetime.strptime(str(v), "%Y%m%d")
    p = gefs3.cycle_path(init)
    if not p.exists():
        continue
    with np.load(p) as z:
        fh = list(z["fhrs"])
        ii = [fh.index(f) for f in C.day_fhrs(1)]
        # temperature weighted by when the control member's precipitation fell (6-h buckets ending at each hour)
        w = np.nan_to_num(z["mem5_apcp"][0][ii].astype(np.float32)) + 1e-3
        t = 0.5 * (z["ctl_t2m"][ii] + z["ctl_t2m"][[fh.index(f - 6) if f - 6 in fh else fh.index(f) for f in C.day_fhrs(1)]])
        tmin = ((w * t).sum(0) / w.sum(0) - 273.15) * 9 / 5 + 32
    cold = g & (tmin <= TMAX_F)
    rows.append(dict(valid=v, month=v // 100 % 100, obs=int(g.sum()), cold=int(cold.sum())))
df = pd.DataFrame(rows)
print(f"{len(df)} days with observations; threshold: GEFS precip-weighted 2-m temp <= {TMAX_F:.0f}F")
print(f"share of all observed cells that were below the threshold: {df.cold.sum() / df.obs.sum():.1%}")
print(f"days where >= half the observed cells were cold: {(df.cold >= 0.5 * df.obs).sum()}")
print(df.groupby("month")[["obs", "cold"]].sum().assign(share=lambda t: (t.cold / t.obs).round(3)).T.to_string())
print("\nworst days:\n", df.assign(share=df.cold / df.obs).query("cold >= 10").sort_values("cold", ascending=False)
      .head(15).to_string(index=False))
