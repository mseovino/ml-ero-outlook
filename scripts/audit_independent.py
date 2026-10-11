"""Verification audit, part 4: independent re-implementation of the truth on sample days.

Production (ero/ufvs.py): ST4 > FFG polygons tested at 0.5-deg cell centres (gap bands skipped); point layers via
great-circle distance <= 40 km to cell centres; masked truth = (ST4 layers & ~frozen) | reports.
Independent: everything projected to CONUS Albers (EPSG:5070); points buffered 40 km as true circles; FFG polygons
(non-gap) unioned; a cell is hit if its projected centre lies in the union. Masked truth recomputed from scratch and
compared with the stored ufvs_v2_masked.npz and ufvs_ffg_masked.npz.
    python -m scripts.audit_independent [n_days]
"""
import datetime as dt
import json
import sys

import numpy as np
from pyproj import Transformer
from shapely import contains_xy, make_valid, unary_union
from shapely.geometry import Point, shape
from shapely.ops import transform

from ero import config as C, grid, ufvs
from scripts.frozen_mask import FROZEN_SHARE, cell_frozen

TF = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
L = grid.land_mask()
CX, CY = TF.transform(grid.LON2D, grid.LAT2D)


def independent(d, layers):
    geoms = []
    for layer in layers:
        p = ufvs.RAW_DIR / f"{layer}_{d:%Y%m%d}.geojson"
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        feats = j.get("features") if j.get("type") == "FeatureCollection" else [j if "geometry" in j else {"geometry": j}]
        for f in feats or []:
            g = f.get("geometry")
            if not g:
                continue
            title = str((f.get("properties") or {}).get("title", "0.50-1.00")).strip()
            if g["type"] in ("Point", "MultiPoint"):
                pts = [g["coordinates"]] if g["type"] == "Point" else g["coordinates"]
                for x, y in pts:
                    if (x, y) != (0, 0):
                        geoms.append(Point(*TF.transform(x, y)).buffer(40_000, 64))
            elif not title.startswith("0.00"):
                geoms.append(transform(TF.transform, make_valid(shape(g))))
    out = np.zeros(L.shape, bool)
    if geoms:
        out = contains_xy(unary_union(geoms), CX, CY)
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    zm = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    zf = np.load(C.PROCESSED / "ufvs_ffg_masked.npz")
    Mm, Mf = dict(zip(zm["dates"].tolist(), zm["obs"].astype(bool))), dict(zip(zf["dates"].tolist(), zf["obs"].astype(bool)))
    rng = np.random.default_rng(11)
    busy = [v for v in Mm if Mm[v][L].sum() >= 10]
    pick = sorted(rng.choice(busy, size=min(n, len(busy)), replace=False).tolist())
    stats = {"ST4 layers": [], "report layers": [], "masked full (vs stored)": [], "masked FFG (vs stored)": []}
    diffs = []
    for v in pick:
        d = dt.date(v // 10000, v // 100 % 100, v % 100)
        s_prod = ufvs._rasterize_day(d, ["ST4gFFG", "ST4gARI"]) & L
        s_ind = independent(d, ["ST4gFFG", "ST4gARI"]) & L
        r_prod = ufvs._rasterize_day(d, ["LSRFLASH", "LSRREG", "USGS"])
        r_prod = (r_prod if r_prod is not None else np.zeros(L.shape, bool)) & L
        r_ind = independent(d, ["LSRFLASH", "LSRREG", "USGS"]) & L
        fz = cell_frozen(d)
        frozen = fz > FROZEN_SHARE if fz is not None else np.zeros(L.shape, bool)
        full_ind = (s_ind & ~frozen) | r_ind
        f_ind = (independent(d, ["ST4gFFG"]) & L) & ~frozen
        for k, a, b in (("ST4 layers", s_prod, s_ind), ("report layers", r_prod, r_ind),
                        ("masked full (vs stored)", Mm[v] & L, full_ind), ("masked FFG (vs stored)", Mf[v] & L, f_ind)):
            hits = (a | b).sum()
            stats[k].append((int((a != b).sum()), int(hits)))
        diffs.append((v, int(((Mm[v] & L) != full_ind).sum()), int((Mm[v] & L).sum())))
    print(f"{len(pick)} busy days (>= 10 verified land cells); disagreeing cells / cells hit by either method:")
    for k, s in stats.items():
        dsum, hsum = sum(x for x, _ in s), sum(h for _, h in s)
        print(f"  {k:26s}: {dsum} / {hsum} ({100 * dsum / max(hsum, 1):.2f}%), days with any difference: "
              f"{sum(1 for x, _ in s if x)}")
    worst = sorted(diffs, key=lambda t: -t[1])[:6]
    print("  most-different days (valid, differing cells, stored hits):", worst)


if __name__ == "__main__":
    main()
