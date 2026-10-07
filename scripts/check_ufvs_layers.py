"""Which UFVS layer combination reproduces the fractional coverage WPC prints on its ERO verification images?"""
import json

import numpy as np
import pandas as pd
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from ero import config as C, grid, ufvs, wpc


def layer_grids(v):
    d = pd.Timestamp(str(v))
    out = {}
    for layer in ufvs.LAYERS:
        p = ufvs.RAW_DIR / f"{layer}_{d:%Y%m%d}.geojson"
        if not p.exists():
            continue
        if layer == "ST4gFFG":
            for g, props in ufvs._geometries(json.loads(p.read_text())):
                key = "FFGgap" if str(props.get("title")).strip().startswith("0.00") else "FFG"
                out[key] = out.get(key, False) | contains_xy(make_valid(shape(g)), grid.LON2D, grid.LAT2D)
        else:
            pts = [(x, y) for g, _ in ufvs._geometries(json.loads(p.read_text())) for x, y in
                   ([g["coordinates"]] if g["type"] == "Point" else g["coordinates"]) if (x, y) != (0, 0)]
            out[layer] = grid.points_within(np.array([y for _, y in pts]), np.array([x for x, _ in pts])) if pts \
                else np.zeros((grid.NY, grid.NX), bool)
    return out


VARIANTS = {"FFG": ["FFG"], "FFG+gap": ["FFG", "FFGgap"], "FFG+ARI": ["FFG", "ST4gARI"],
            "FFG+LSRFLASH": ["FFG", "LSRFLASH"], "FFG+ARI+LSRFLASH": ["FFG", "ST4gARI", "LSRFLASH"],
            "ALL": ["FFG", "ST4gARI", "LSRFLASH", "LSRREG", "USGS"]}
site = pd.read_csv(C.PROCESSED / "site_scores.csv")
site = site[(site["product"] == "WPC") & (site.day == 1)]
cats, _ = wpc.load()
land = grid.land_mask()
rows = []
for _, r in site.iterrows():
    v = int(r.valid)
    if (v, 1) not in cats:
        continue
    L = layer_grids(v)
    if "FFG" not in L:
        continue
    for k, name in enumerate(["MRGL", "SLGT", "MDT"], 1):
        ring = (cats[(v, 1)] == k) & land
        if ring.sum() < 3 or pd.isna(r[name]):
            continue
        row = dict(valid=v, cat=name, site=r[name])
        for vn, ls in VARIANTS.items():
            ob = np.zeros_like(ring)
            for l in ls:
                ob = ob | L.get(l, False)
            row[vn] = ob[ring].mean()
        rows.append(row)
df = pd.DataFrame(rows)
print(len(df), "rings")
for name, g in df.groupby("cat", sort=False):
    print(name, "  ".join(f"{vn}: MAE {np.abs(g[vn] - g.site).mean():.3f} r {np.corrcoef(g[vn], g.site)[0, 1]:.2f}"
                          for vn in VARIANTS))
