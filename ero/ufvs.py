"""WPC's Unified Flood Verification System (UFVS) observations from the ERO verification site.

Daily GeoJSON layers (available from ~2024-06-22): ST4 > FFG areas (already drawn as ~40-km neighborhoods),
ST4 > 5-yr ARI points, Flash and regular flood LSRs, and USGS flood observations. Rasterized to our grid with the
ERO's 40-km rule, they give the same "truth" WPC uses to verify the ERO and CSU-MLP.
"""
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from . import config as C, grid

BASE = "https://www.wpc.ncep.noaa.gov/verification/ero_verif/geojsons/daybyday"
LAYERS = ["ST4gFFG", "ST4gARI", "LSRFLASH", "LSRREG", "USGS"]
RAW_DIR = C.RAW / "ufvs"
RAW_DIR.mkdir(parents=True, exist_ok=True)
UFVS_PATH = C.PROCESSED / "ufvs.npz"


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


def _rasterize_day(d):
    """(NY, NX) bool grid of UFVS observations within 40 km, or None if no layers exist for the day."""
    obs = np.zeros((grid.NY, grid.NX), bool)
    lat, lon = [], []
    any_layer = False
    for layer in LAYERS:
        path = RAW_DIR / f"{layer}_{d:%Y%m%d}.geojson"
        if not path.exists():
            continue
        any_layer = True
        for f in json.loads(path.read_text()).get("features", []):
            g = f.get("geometry")
            if not g:
                continue
            if g["type"] in ("Point", "MultiPoint"):
                pts = [g["coordinates"]] if g["type"] == "Point" else g["coordinates"]
                for x, y in pts:
                    lon.append(x)
                    lat.append(y)
            else:  # ST4 > FFG areas are already neighborhood polygons
                obs |= contains_xy(make_valid(shape(g)), grid.LON2D, grid.LAT2D)
    if not any_layer:
        return None
    if lat:
        obs |= grid.points_within(np.array(lat), np.array(lon))
    return obs


def build(start, end):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    keys, grids = [], []
    for d in days:
        g = _rasterize_day(d)
        if g is not None:
            keys.append(int(d.strftime("%Y%m%d")))
            grids.append(g)
    np.savez_compressed(UFVS_PATH, dates=np.array(keys), obs=np.stack(grids).astype(np.uint8))
    land = grid.land_mask()
    print(f"UFVS grids: {len(keys)} days, mean land coverage {np.stack(grids)[:, land].mean():.4f}")


def load():
    z = np.load(UFVS_PATH)
    return dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
