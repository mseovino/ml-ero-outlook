"""Section 56: static urban fraction per 0.5-degree cell from the US Census 2020 Urban Areas (cb_2020_us_ua20_500k,
data/raw/census/), sampled on a 0.025-degree subgrid -> data/processed/urban_frac.npz (u_frac, u_frac_n3).
    python -m scripts.urban_grid
"""
import io
import zipfile

import numpy as np
import shapefile
from scipy import ndimage as ndi
from shapely import contains_xy, make_valid
from shapely.geometry import shape
from shapely.ops import unary_union

from ero import config as C, grid

SRC = C.RAW / "census" / "cb_2020_us_ua20_500k.zip"
OUT = C.PROCESSED / "urban_frac.npz"


def build():
    z = zipfile.ZipFile(SRC)
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    rd = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")),
                          shx=io.BytesIO(z.read(stem + ".shx")))
    U = unary_union([make_valid(shape(s.__geo_interface__)) for s in rd.shapes()])
    off = np.arange(-0.2375, 0.2376, 0.025)
    oy, ox = np.meshgrid(off, off, indexing="ij")
    L = grid.land_mask()
    f = np.zeros(L.shape, np.float32)
    for j in range(grid.NY):
        for i in range(grid.NX):
            if L[j, i]:
                f[j, i] = contains_xy(U, grid.LON2D[j, i] + ox.ravel(), grid.LAT2D[j, i] + oy.ravel()).mean()
    np.savez_compressed(OUT, u_frac=f, u_frac_n3=ndi.maximum_filter(f, size=3))
    return f


def load():
    z = np.load(OUT)
    return z["u_frac"], z["u_frac_n3"]


if __name__ == "__main__":
    f = build()
    L = grid.land_mask()
    print(f"cells with any urban: {int((f[L] > 0).sum())} of {int(L.sum())}; > 25%: {int((f[L] > .25).sum())}; max {f.max():.2f}")
    for name, (la, lo) in {"Miami": (25.75, -80.25), "Fort Lauderdale": (26.1, -80.15), "Gallup": (35.5, -108.7), "Grants": (35.15, -107.85),
                           "Phoenix": (33.45, -112.07), "Houston": (29.76, -95.37), "Denver": (39.74, -104.99), "rural NV": (39.5, -116.5)}.items():
        j, i = np.unravel_index(np.argmin((grid.LAT2D - la) ** 2 + (grid.LON2D - lo) ** 2), f.shape)
        print(f"  {name:16s} u_frac {f[j, i]:.2f}")
