"""Map MRMS frozen-precipitation fraction and liquid precipitation for one ERO day, with UFVS observations."""
import datetime as dt
import sys

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

from ero import config as C, grid, mrms, ptype, ufvs

d = dt.datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
ext = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [-100, -75, 28, 42]
qpe, snow, typed, frozen = ptype.load(d)
fr = ptype.frozen_fraction(d)
g = ufvs.load().get(int(d.strftime("%Y%m%d")))
iy, ix = np.nonzero(g & grid.land_mask())
PC = ccrs.PlateCarree()
fig, axs = plt.subplots(1, 2, figsize=(15, 6.5), subplot_kw={"projection": ccrs.LambertConformal(-88, 35)})
for ax, f, title, cmap, lev in (
        (axs[0], qpe / 25.4, "MRMS 24-h precipitation (in, liquid equivalent)", "YlGnBu", [0.25, 0.5, 1, 1.5, 2, 3, 4]),
        (axs[1], fr, "Share that fell frozen (snow, sleet, freezing rain)", "RdPu", [0.1, 0.25, 0.5, 0.75, 0.9, 1.01])):
    ax.set_extent(ext, PC)
    m = ax.contourf(mrms.BOX_LONS, mrms.BOX_LATS, f, levels=lev, cmap=cmap, transform=PC, extend="max" if lev[-1] < 1 else "neither")
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="0.4", linewidth=0.5)
    ax.scatter(grid.LONS[ix], grid.LATS[iy], s=14, marker="s", facecolors="none", edgecolors="k", transform=PC, linewidths=0.8)
    ax.set_title(f"{title}\n12Z {d:%b %d %Y}; squares = UFVS observed cells", fontsize=10, loc="left")
    plt.colorbar(m, ax=ax, orientation="horizontal", pad=0.04, fraction=0.05)
out = C.OUTPUT / f"ptype_{d:%Y%m%d}.png"
fig.tight_layout(); fig.savefig(out, dpi=110); print(out)
