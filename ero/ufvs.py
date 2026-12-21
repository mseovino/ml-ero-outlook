"""WPC's Unified Flood Verification System (UFVS) observations from the ERO verification site.

Daily GeoJSON layers (available from ~2024-06-22): ST4 > FFG areas (already drawn as ~40-km neighborhoods),
ST4 > 5-yr ARI points, Flash and regular flood LSRs, and USGS flood observations. Rasterized to our grid with the
ERO's 40-km rule, they give the same "truth" WPC uses to verify the ERO and CSU-MLP.
WARNING (VALIDATION 156, 197): the served LSRFLASH file is a copy of the USGS gauge file. It holds no flash flood reports, so this truth misses
them; for real flash flood reports use data/processed/iem_lsr_reports.parquet (cause "flash_rain"). LSRREG is correct (regular flood reports, rounded to .1 deg).
"""
import datetime as dt
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from . import config as C, grid

BASE = "https://www.wpc.ncep.noaa.gov/verification/ero_verif/geojsons/daybyday"
LAYERS = ["ST4gFFG", "ST4gARI", "LSRFLASH", "LSRREG", "USGS"]
RAW_DIR = C.RAW / "ufvs"
RAW_DIR.mkdir(parents=True, exist_ok=True)
# ufvs_v2.npz: all UFVS layers (point layers read, FFG gap bands excluded). ufvs_ffg.npz: ST4 > FFG only, which is what
# WPC's ERO verification images score against. ufvs.npz: the original build (FFG incl. gap bands; point layers missed).
UFVS_PATH = Path(os.environ.get("ERO_UFVS_PATH", C.PROCESSED / "ufvs_v2.npz"))


def _url(layer, valid):
    end = valid + dt.timedelta(days=1)
    return f"{BASE}/ALL_{layer}_{valid:%Y%m%d}12_to_{end:%Y%m%d}12_vday1_vhr12.geojson"


def _fetch(args):
    layer, valid = args
    path = RAW_DIR / f"{layer}_{valid:%Y%m%d}.geojson"
    if path.exists():
        return path, True
    for k in range(5):  # be gentle with the WPC web server: retry 5xx with backoff
        r = requests.get(_url(layer, valid), timeout=60)
        if r.status_code < 500:
            break
        time.sleep(2 ** k)
    if r.status_code == 404:
        return path, False
    r.raise_for_status()
    path.write_bytes(r.content)
    return path, True


def download(start, end, workers=4):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    jobs = [(layer, d) for d in days for layer in LAYERS]
    with ThreadPoolExecutor(workers) as ex:
        found = sum(ok for _, ok in ex.map(_fetch, jobs))
    print(f"UFVS: {found}/{len(jobs)} layer-days available for {start}..{end}")


def _geometries(j):
    """Yield (geometry dict, properties) from a GeoJSON file. The ST4 > FFG layer is a FeatureCollection; the point
    layers (LSRs, USGS, ST4 > ARI) are bare MultiPoint geometries."""
    if j.get("type") == "FeatureCollection":
        for f in j.get("features", []):
            if f.get("geometry"):
                yield f["geometry"], f.get("properties") or {}
    elif j.get("type") == "Feature":
        if j.get("geometry"):
            yield j["geometry"], j.get("properties") or {}
    elif "coordinates" in j or j.get("type") == "GeometryCollection":
        yield j, {}


def _rasterize_day(d, layers=LAYERS):
    """(NY, NX) bool grid of UFVS observations within 40 km, or None if no layers exist for the day."""
    obs = np.zeros((grid.NY, grid.NX), bool)
    lat, lon = [], []
    any_layer = False
    for layer in layers:
        path = RAW_DIR / f"{layer}_{d:%Y%m%d}.geojson"
        if not path.exists():
            continue
        any_layer = True
        for g, props in _geometries(json.loads(path.read_text())):
            if g["type"] in ("Point", "MultiPoint"):
                pts = [g["coordinates"]] if g["type"] == "Point" else g["coordinates"]
                for x, y in pts:
                    if x == 0 and y == 0:  # placeholder written when a layer has no observations
                        continue
                    lon.append(x)
                    lat.append(y)
            else:
                # ST4 > FFG neighborhoods are contour bands of a 0/1 field: only the "0.50-1.00" band is an
                # exceedance; the "0.00-0.50" band marks the gaps between exceedance areas
                if str(props.get("title", "0.50-1.00")).strip().startswith("0.00"):
                    continue
                obs |= contains_xy(make_valid(shape(g)), grid.LON2D, grid.LAT2D)
    if not any_layer:
        return None
    if lat:
        obs |= grid.points_within(np.array(lat), np.array(lon))
    return obs


def build(start, end, layers=LAYERS, out=None):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    keys, grids = [], []
    for d in days:
        g = _rasterize_day(d, layers)
        if g is not None:
            keys.append(int(d.strftime("%Y%m%d")))
            grids.append(g)
    np.savez_compressed(out or UFVS_PATH, dates=np.array(keys), obs=np.stack(grids).astype(np.uint8))
    land = grid.land_mask()
    print(f"UFVS grids: {len(keys)} days, mean land coverage {np.stack(grids)[:, land].mean():.4f}")


def load():
    z = np.load(UFVS_PATH)
    return dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
