"""UFVS observations digitized from WPC's "Day 1 Verification Only" images (ALL_ST4gFFG_..._vday1_vhr12.png).

WPC publishes these images even on the 63 days whose GeoJSON layers are missing. Each layer is drawn in one exact
color on a fixed Mercator map (calibrated from the gridlines to < 0.5 px, ~1.5 km):
  ST4 > FFG neighbourhood areas (blue), ST4 > ARI (red triangles), flash/regular flood LSRs (turquoise),
  USGS (purple), mPING (cornflower).
Areas are sampled at grid-cell centres like the GeoJSON polygons; point symbols are reduced to their centres and
expanded by the ERO's 40-km rule. Validated against the GeoJSON-based truth on days that have both
(scripts/check_ufvs_img.py) before being used to fill gaps.
"""
import datetime as dt
import time

import numpy as np
import requests
from PIL import Image
from scipy import ndimage as ndi

from . import config as C, grid

BASE = "https://www.wpc.ncep.noaa.gov/verification/ero_verif/images/daybyday"
RAW = C.RAW / "ufvs_img"
RAW.mkdir(parents=True, exist_ok=True)
SHAPE = (1085, 1997)
FRAME = (117, 1978, 109, 1018)  # x0, x1, y0, y1 of the map frame
LEGEND = (118, 300, 860, 1017)  # x0, x1, y0, y1 of the legend box (excluded)
LON_A, LON_B = -133.91380, 0.0348457  # lon = A + B * x
Y_C, Y_K = 1757.474, -1638.861  # y = C + K * ln(tan(pi/4 + lat/2))
AREA = {"ffg": (0, 0, 255)}
POINTS = {"ari": (255, 0, 0), "lsr": (56, 249, 218), "usgs": (158, 66, 244), "mping": (100, 149, 237)}
TOL = 30  # colour distance; symbols are drawn in exact colours, antialiased edges are skipped


def path(d):
    return RAW / f"vonly_{d:%Y%m%d}.png"


def download(d):
    p = path(d)
    if p.exists():
        return p
    e = d + dt.timedelta(days=1)
    url = f"{BASE}/ALL_ST4gFFG_{d:%Y%m%d}12_to_{e:%Y%m%d}12_vday1_vhr12.png"
    for k in range(5):
        r = requests.get(url, timeout=60)
        if r.status_code < 500:
            break
        time.sleep(2 ** k)
    if r.status_code != 200:
        return None
    p.write_bytes(r.content)
    return p


def to_pixel(lat, lon):
    x = (lon - LON_A) / LON_B
    y = Y_C + Y_K * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


def to_latlon(x, y):
    lon = LON_A + LON_B * x
    lat = np.degrees(2 * np.arctan(np.exp((y - Y_C) / Y_K)) - np.pi / 2)
    return lat, lon


def _mask(a, rgb):
    m = np.abs(a - np.array(rgb)).sum(2) <= TOL
    x0, x1, y0, y1 = FRAME
    m[:y0 + 2] = m[y1 - 1:] = False
    m[:, :x0 + 2] = m[:, x1 - 1:] = False
    lx0, lx1, ly0, ly1 = LEGEND
    m[ly0:ly1, lx0:lx1] = False
    return m


def _point_centres(m):
    """Centres of point symbols. Isolated symbols -> centroid; merged clusters -> eroded interior pixels."""
    lab, n = ndi.label(m)
    if n == 0:
        return np.empty(0), np.empty(0)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    single = np.median(sizes[sizes <= np.percentile(sizes, 50)]) if n > 3 else sizes.min()
    r = max(1, int(np.sqrt(single / np.pi)))
    ys, xs = [], []
    cents = ndi.center_of_mass(m, lab, range(1, n + 1))
    big = np.zeros_like(m)
    for k, (s, (cy, cx)) in enumerate(zip(sizes, cents), 1):
        if s <= 2.5 * single:
            ys.append(cy); xs.append(cx)
        else:
            big |= lab == k
    if big.any():
        core = ndi.binary_erosion(big, iterations=r)
        by, bx = np.nonzero(core[::2, ::2])  # every 2nd pixel (~6 km) is plenty for a 40-km buffer
        ys += list(by * 2); xs += list(bx * 2)
        # keep cluster centroids too, in case erosion removes thin clusters entirely
        lb, nb = ndi.label(big)
        for cy, cx in ndi.center_of_mass(big, lb, range(1, nb + 1)):
            ys.append(cy); xs.append(cx)
    return np.array(ys, float), np.array(xs, float)


def rasterize(d, layers=("ffg", "ari", "lsr", "usgs", "mping")):
    """(NY, NX) bool observation grid from the image, or None if there is no image."""
    p = download(d)
    if p is None:
        return None
    a = np.asarray(Image.open(p).convert("RGB")).astype(int)
    if a.shape[:2] != SHAPE:
        raise ValueError(f"unexpected image size {a.shape} for {d}")
    obs = np.zeros((grid.NY, grid.NX), bool)
    if "ffg" in layers:
        blue = ndi.binary_dilation(_mask(a, AREA["ffg"]), iterations=1)  # tolerate 1-px edges / symbols on top
        x, y = to_pixel(grid.LAT2D, grid.LON2D)
        xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
        ok = (xi >= 0) & (xi < SHAPE[1]) & (yi >= 0) & (yi < SHAPE[0])
        obs[ok] |= blue[yi[ok], xi[ok]]
    lats, lons = [], []
    for name in layers:
        if name in POINTS:
            ys, xs = _point_centres(_mask(a, POINTS[name]))
            la, lo = to_latlon(xs, ys)
            lats.append(la); lons.append(lo)
    if lats:
        la, lo = np.concatenate(lats), np.concatenate(lons)
        if len(la):
            obs |= grid.points_within(la, lo)
    return obs
