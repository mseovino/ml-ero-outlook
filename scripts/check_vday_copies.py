"""Can the vday2-5 copies of WPC's UFVS GeoJSON stand in for the missing vday1 files?

For dates that have the vday1 files, fetch the vday2..5 copies of each layer and classify each copy as identical,
equivalent after rasterizing, or different (e.g. north-south flipped). Also a Stage IV plausibility score: the mean
observed 24-h Stage IV rain (max in each 0.5-deg cell) under the ST4>FFG/ARI cells; a flipped layer scores low.
"""
import datetime as dt
import random
import sys
import time

import numpy as np
import requests

from ero import config as C, grid, stage4, ufvs
from ero.features3 import _to_grid

BASE = ufvs.BASE
LAYERS = ufvs.LAYERS
CACHE = C.RAW / "ufvs_vday"
CACHE.mkdir(parents=True, exist_ok=True)


def fetch(layer, d, vday):
    p = CACHE / f"{layer}_{d:%Y%m%d}_v{vday}.geojson"
    if p.exists():
        return p if p.stat().st_size > 0 else None
    e = d + dt.timedelta(days=1)
    url = f"{BASE}/ALL_{layer}_{d:%Y%m%d}12_to_{e:%Y%m%d}12_vday{vday}_vhr12.geojson"
    for k in range(4):
        r = requests.get(url, timeout=60)
        if r.status_code < 500:
            break
        time.sleep(2 ** k)
    if r.status_code != 200:
        p.write_bytes(b"")
        return None
    p.write_bytes(r.content)
    return p


def raster(paths):
    """Rasterize a dict layer -> path using ufvs' own logic (temporarily pointing it at these files)."""
    import json
    from shapely import contains_xy, make_valid
    from shapely.geometry import shape
    obs = np.zeros((grid.NY, grid.NX), bool)
    lat, lon = [], []
    for layer, p in paths.items():
        if p is None:
            continue
        for g, props in ufvs._geometries(json.loads(p.read_text())):
            if g["type"] in ("Point", "MultiPoint"):
                for x, y in ([g["coordinates"]] if g["type"] == "Point" else g["coordinates"]):
                    if (x, y) != (0, 0):
                        lon.append(x); lat.append(y)
            elif not str(props.get("title", "0.50-1.00")).strip().startswith("0.00"):
                obs |= contains_xy(make_valid(shape(g)), grid.LON2D, grid.LAT2D)
    if lat:
        obs |= grid.points_within(np.array(lat), np.array(lon))
    return obs


def st4_score(obs, d):
    x = stage4.load_day(d)
    if x is None or not obs.any():
        return np.nan
    q = _to_grid(x[0])[1]
    return float(np.nanmean(q[obs & grid.land_mask()]))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    random.seed(7)
    U = ufvs.load()
    days = random.sample(sorted(U), n)
    res = {k: {"same": 0, "equiv": 0, "diff": 0, "absent": 0} for k in (2, 3, 4, 5)}
    for v in days:
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        base = {L: (ufvs.RAW_DIR / f"{L}_{d:%Y%m%d}.geojson") for L in ("ST4gFFG", "ST4gARI")}
        base = {L: (p if p.exists() else None) for L, p in base.items()}
        r1 = raster(base)
        line = f"{d}: st4 score v1 {st4_score(r1, d):5.1f} mm"
        for k in (2, 3, 4, 5):
            cp = {L: fetch(L, d, k) for L in ("ST4gFFG", "ST4gARI")}
            if all(p is None for p in cp.values()):
                res[k]["absent"] += 1
                continue
            same = all((a is None and b is None) or (a is not None and b is not None and a.read_bytes() == b.read_bytes())
                       for a, b in zip(base.values(), cp.values()))
            rk = raster(cp)
            iou = (r1 & rk).sum() / max((r1 | rk).sum(), 1)
            res[k]["same" if same else ("equiv" if iou > 0.98 else "diff")] += 1
            line += f" | v{k} IoU {iou:.2f} st4 {st4_score(rk, d):5.1f}"
        print(line, flush=True)
    print("\nvs vday1:", res)


if __name__ == "__main__":
    main()
