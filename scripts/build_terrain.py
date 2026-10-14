"""Sub-cell terrain per 0.5-deg grid cell from NOAA ETOPO1 (1 arc-min; NOAA ERDDAP etopo180, CONUS subset).

Source file (downloaded 2026-10-14 from upwell.pfeg.noaa.gov/erddap/griddap/etopo180.nc, 23.5-50.5N, 125.5-65.5W):
data/raw/dem_etopo1/etopo1_conus.nc. For each cell (center +/- 0.25 deg) the elevation quantiles 0, 5, ..., 100% of
land pixels (ocean pixels set to 0 m) -> data/processed/terrain_hyps.npz (q: [21, NY, NX] metres). The fraction of a
cell above a level z is then frac_above(z) by interpolating the quantiles.
    python -m scripts.build_terrain [path]
"""
import sys

import numpy as np
from scipy.io import netcdf_file

from ero import config as C, grid

SRC = C.RAW / "dem_etopo1" / "etopo1_conus.nc"
OUT = C.PROCESSED / "terrain_hyps.npz"
QS = np.linspace(0, 100, 21)


def frac_above(q, z):
    """Fraction of each cell's area above level z (metres, array broadcastable to the grid)."""
    z = np.broadcast_to(z, q.shape[1:])
    below = np.array([(q[k] <= z) for k in range(len(QS))]).sum(0)  # quantiles at or below z
    lo_i = np.clip(below - 1, 0, len(QS) - 2)
    ql, qh = np.take_along_axis(q, lo_i[None], 0)[0], np.take_along_axis(q, lo_i[None] + 1, 0)[0]
    t = np.clip((z - ql) / np.maximum(qh - ql, 1e-3), 0, 1)
    pct = (QS[lo_i] + t * (QS[lo_i + 1] - QS[lo_i])) / 100
    pct = np.where(below == 0, 0.0, np.where(below == len(QS), 1.0, pct))
    return 1 - pct


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    with netcdf_file(src, "r", mmap=False) as f:
        lat = f.variables["latitude"][:].astype(float)
        lon = f.variables["longitude"][:].astype(float)
        z = np.maximum(f.variables["altitude"][:].astype(np.float32), 0.0)
    q = np.zeros((len(QS), grid.NY, grid.NX), np.float32)
    for j in range(grid.NY):
        for i in range(grid.NX):
            la, lo = grid.LAT2D[j, i], grid.LON2D[j, i]
            sub = z[(lat >= la - 0.25) & (lat < la + 0.25)][:, (lon >= lo - 0.25) & (lon < lo + 0.25)]
            if sub.size:
                q[:, j, i] = np.percentile(sub, QS)
    np.savez_compressed(OUT, q=q, qs=QS)
    L = grid.land_mask()
    print(f"{OUT}: {grid.NY}x{grid.NX} cells; land median elevation {np.median(q[10][L]):.0f} m, max cell 90th pct "
          f"{q[18][L].max():.0f} m")


if __name__ == "__main__":
    main()
