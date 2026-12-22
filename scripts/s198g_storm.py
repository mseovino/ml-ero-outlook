"""Section 198: the live models and B3 on the 12/19-12/21 runs (cloud diag output, data/processed/s198/storm.npz).
    python -m scripts.s198g_storm OUT.png"""
import json
import sys

import cartopy.crs as ccrs
import cartopy.feature as cf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from ero import config as C, grid

z = np.load(C.PROCESSED / "s198" / "storm.npz")
L, LAT, LON = grid.land_mask(), grid.LAT2D, grid.LON2D
REG = np.array(json.loads((C.MODELS / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)
BOX = {r: L & (REG == r) for r in np.unique(REG) if r}
BOX["I-95 DC-Boston"] = L & (LAT >= 38.5) & (LAT <= 42.5) & (LON >= -77.8) & (LON <= -70.5)
BOX["PNW"] = L & (LAT >= 45) & (LON <= -120)
for s in ("20261219", "20261220", "20261221"):
    for d in range(1, 6):
        a, b = z[f"LIVE_{s}_{d}"], z[f"B3_{s}_{d}"]
        fa, fb = z[f"LIVE_{s}_{d}_fg"], z[f"B3_{s}_{d}_fg"]
        for n, m in BOX.items():
            if max((a[m] >= .05).sum(), (b[m] >= .05).sum()) < 5:
                continue
            c = lambda g: "/".join(str(int((g[m] >= t).sum())) for t in (.05, .15, .25, .40))
            print(f"{s} D{d} {n:15s} impact M/S/25/MDT {c(a):>16s} -> {c(b):>16s} max {a[m].max():.2f} -> {b[m].max():.2f} | first guess {c(fa):>16s} -> {c(fb):>16s} mean {fa[m].mean():.3f} -> {fb[m].mean():.3f}")
a, b, fa, fb = (z[f"{n}_20261221_2{x}"] for x in ("", "_fg") for n in ("LIVE", "B3"))
i = np.argwhere(L & (a >= .15))
print("Day 2 live Slight cells (lat, lon, live, new, first guess live, new):")
print("\n".join(f"  {LAT[y, x]:.1f} {LON[y, x]:.1f} {a[y, x]:.3f} {b[y, x]:.3f} {fa[y, x]:.3f} {fb[y, x]:.3f}" for y, x in i))
cm, nm = ListedColormap(["#ffffff", "#7fce7f", "#ffe34d", "#ffa64d", "#ff5a5a", "#ff66ff"]), BoundaryNorm([0, .05, .15, .25, .40, .70, 1.01], 6)
fig, ax = plt.subplots(3, 2, figsize=(12, 11), subplot_kw=dict(projection=ccrs.LambertConformal(-96, 38)))
V = {2: "Tue 12/22", 3: "Wed 12/23", 4: "Thu 12/24"}
for r, d in enumerate((2, 3, 4)):
    for c, (n, t) in enumerate((("LIVE", "LIVE model"), ("B3", "NEW model"))):
        x = ax[r, c]
        x.set_extent([-124, -67, 24.5, 49.5])
        x.pcolormesh(LON, LAT, np.where(L, z[f"{n}_20261221_{d}"], 0), cmap=cm, norm=nm, transform=ccrs.PlateCarree(), shading="nearest")
        x.add_feature(cf.STATES, lw=.4, edgecolor="#555555")
        x.coastlines(lw=.6)
        x.set_title(f"{t}: Day {d}, from 12Z {V[d]} (12/21 00Z run)", fontsize=11)
fig.legend([plt.Rectangle((0, 0), 1, 1, fc=cm(k)) for k in range(1, 5)], ["Marginal", "Slight", "25%", "Moderate"], loc="lower center", ncol=4, fontsize=12, frameon=False)
fig.subplots_adjust(left=.01, right=.99, top=.96, bottom=.05, wspace=.03, hspace=.12)
fig.savefig(sys.argv[1], dpi=90)
