"""Is the truth more lenient in the West? WPC's own 08Z categories: observed frequency West vs East (informal)."""
import numpy as np

from ero import grid
from scripts.fit_v12 import HOLD_START, load

df, _ = load("v10")
west = grid.LONS[df.ix.values] < -105
warm = (df.valid // 100 % 100).isin([6, 7, 8, 9]).to_numpy()
for per, P in (("all 2025-07..2026-10", np.ones(len(df), bool)), ("Jun-Sep", warm), ("Oct-May", ~warm)):
    for day in (1, 3):
        s = P & (df.day == day).to_numpy()
        txt = []
        for reg, R in (("West", west), ("East", ~west)):
            parts = []
            for c, nm in ((1, "MRGL"), (2, "SLGT"), (3, "MDT")):
                k = s & R & (df.wpc_cat.values == c)
                parts.append(f"{nm} {df.label.values[k].mean():.2f} (n={k.sum()})" if k.sum() else f"{nm} -")
            txt.append(f"{reg}: " + ", ".join(parts))
        print(f"{per} Day {day}: " + " | ".join(txt), flush=True)
