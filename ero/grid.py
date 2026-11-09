"""The CONUS analysis grid (a crop of the GEFS 0.5-degree global grid) and spatial helpers."""
import numpy as np
from scipy.spatial import cKDTree

from . import config as C

# GEFS 0.5-degree global grid: lat 90 -> -90 (361 rows), lon 0 -> 359.5 (720 cols)
I0 = int(round((90 - C.LAT_MAX) / C.RES))
I1 = int(round((90 - C.LAT_MIN) / C.RES)) + 1
J0 = int(round((C.LON_MIN % 360) / C.RES))
J1 = int(round((C.LON_MAX % 360) / C.RES)) + 1

LATS = 90.0 - np.arange(I0, I1) * C.RES  # descending (north to south)
LONS = np.arange(J0, J1) * C.RES - 360.0
NY, NX = len(LATS), len(LONS)
LON2D, LAT2D = np.meshgrid(LONS, LATS)

R_EARTH_KM = 6371.0


def crop(field):
    """Crop a north-to-south global 0.5-degree field to the CONUS domain."""
    return field[I0:I1, J0:J1]


def _us_lower48():
    import cartopy.io.shapereader as shpreader
    from shapely.ops import unary_union

    fn = shpreader.natural_earth("50m", "cultural", "admin_1_states_provinces_lakes")
    geoms = [
        r.geometry
        for r in shpreader.Reader(fn).records()
        if r.attributes["admin"] == "United States of America"
        and r.attributes["name"] not in ("Alaska", "Hawaii")
    ]
    return unary_union(geoms)


def land_mask():
    """Boolean (NY, NX) mask of grid points over the lower 48 (slightly buffered to keep coastal points)."""
    path = C.PROCESSED / "landmask.npy"
    if path.exists():
        return np.load(path)
    from shapely import contains_xy

    mask = contains_xy(_us_lower48().buffer(0.2), LON2D, LAT2D)
    np.save(path, mask)
    return mask


def fine_land_mask(lons, lats):
    """Land mask on an arbitrary (finer) plotting grid."""
    from shapely import contains_xy

    lon2, lat2 = np.meshgrid(lons, lats)
    return contains_xy(_us_lower48(), lon2, lat2)


REGIONS = ["PCST", "SW", "ROCK", "NGP", "SGP", "MDWST", "SE", "NE"]
import os as _os
REGION_MAP = _os.environ.get("ERO_REGION_MAP", "")  # "" = as deployed


def region_csu(lat, lon):
    """The map of scripts/fit_v12r.csu_region (Southeast coast and Florida are "SE"). Used only when
    ERO_REGION_MAP=csu."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    r = np.full(lat.shape, "SE", dtype=object)
    r[(lon >= -95) & (lon < -80.5) & (lat >= 36.5)] = "MDWST"
    r[(lon >= -80.5) & (lat >= 36.5)] = "NE"
    r[(lon >= -104) & (lon < -95) & (lat >= 40)] = "NGP"
    r[(lon >= -104) & (lon < -95) & (lat < 40)] = "SGP"
    r[(lon >= -117) & (lon < -104) & (lat >= 38)] = "ROCK"
    r[(lon >= -117) & (lon < -104) & (lat < 38)] = "SW"
    r[lon < -117] = "PCST"
    return r


def region_of(lat, lon):
    """Approximation of the 8 CSU-MLP regions. Known issue (2026-11-09 audit): every cell east of 84W is "NE" at any
    latitude (Florida, the Georgia coast, the Carolinas). The label scale and REGION_ID of the trained models depend
    on this exact map: do not change it without a retrain (HANDOFF.md, open issues).
    ERO_REGION_MAP=csu (experiments only, VALIDATION 104; default off) switches to region_csu."""
    if REGION_MAP == "csu":
        return region_csu(lat, lon)
    r = np.full(np.shape(lat), "NE", dtype=object)
    r[(lon < -84) & (lat < 36.5)] = "SE"
    r[(lon >= -95) & (lon < -84) & (lat >= 36.5)] = "MDWST"
    r[(lon >= -104) & (lon < -94) & (lat < 40)] = "SGP"
    r[(lon >= -104) & (lon < -95) & (lat >= 40)] = "NGP"
    r[(lon >= -117) & (lon < -104) & (lat >= 38)] = "ROCK"
    r[(lon >= -117) & (lon < -104) & (lat < 38)] = "SW"
    r[lon < -117] = "PCST"
    return r


REGION_ID = np.vectorize(REGIONS.index)(region_of(LAT2D, LON2D)).astype(np.float32)


def to_xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


_TREE = None


def points_within(lat_pts, lon_pts, km=C.NEIGHBOR_KM):
    """Boolean (NY, NX) grid: True where any point lies within `km` of the grid point."""
    global _TREE
    if _TREE is None:
        _TREE = cKDTree(to_xyz(LAT2D.ravel(), LON2D.ravel()))
    out = np.zeros(NY * NX, dtype=bool)
    if len(lat_pts):
        chord = 2 * np.sin(km / R_EARTH_KM / 2)
        for idx in _TREE.query_ball_point(to_xyz(lat_pts, lon_pts), chord):
            out[idx] = True
    return out.reshape(NY, NX)
