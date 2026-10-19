"""Era-consistent GEFSv12 inputs ("v3"): control-member environment + 5-member QPF, from either
the operational GEFS (2020-09 onward) or the GEFSv12 reforecast (2000-2019).

Both sources produce the same fields with the same definitions (surface-based CAPE/CIN, specific humidity,
etc.) on the same 0.5-degree CONUS grid, so one model can be trained on ~25 years.
"""
import datetime as dt
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config as C, grid
from .gefs import _ECCODES_LOCK, _get

import eccodes

FHRS = C.FHRS  # 18..84 every 6 h
MIN_FREE_GB = float(os.environ.get("ERO_MIN_FREE_GB", 150))  # stop downloading below this (cloud runner: small disk, set lower)

# name -> (GRIB var, level). Units: CAPE/CIN J/kg, SPFH kg/kg, T K, winds m/s, VVEL Pa/s, HGT gpm, PRES Pa, PWAT mm
CTL_FIELDS = {
    "pwat": ("PWAT", "entire atmosphere (considered as a single layer)"),
    "cape": ("CAPE", "surface"), "cin": ("CIN", "surface"),
    "t850": ("TMP", "850 mb"), "t700": ("TMP", "700 mb"), "t500": ("TMP", "500 mb"),
    "q850": ("SPFH", "850 mb"), "q700": ("SPFH", "700 mb"), "q500": ("SPFH", "500 mb"),
    "u850": ("UGRD", "850 mb"), "v850": ("VGRD", "850 mb"), "u700": ("UGRD", "700 mb"), "v700": ("VGRD", "700 mb"),
    "u500": ("UGRD", "500 mb"), "v500": ("VGRD", "500 mb"), "u300": ("UGRD", "300 mb"), "v300": ("VGRD", "300 mb"),
    "u250": ("UGRD", "250 mb"), "v250": ("VGRD", "250 mb"),
    "w850": ("VVEL", "850 mb"), "z500": ("HGT", "500 mb"),
    "soilw": ("SOILW", "0-0.1 m below ground"), "psfc": ("PRES", "surface"),
    "t2m": ("TMP", "2 m above ground"), "q2m": ("SPFH", "2 m above ground"),
}
REF_MEMBERS = ["c00", "p01", "p02", "p03", "p04"]
OPS_MEMBERS = ["gec00", "gep01", "gep02", "gep03", "gep04"]

# reforecast: which per-variable file holds each field
REF_FILE = {
    "pwat": "pwat_eatm", "cape": "cape_sfc", "cin": "cin_sfc", "t850": "tmp_pres", "t700": "tmp_pres_abv700mb",
    "t500": "tmp_pres_abv700mb", "q850": "spfh_pres", "q700": "spfh_pres_abv700mb", "q500": "spfh_pres_abv700mb",
    "u850": "ugrd_pres", "v850": "vgrd_pres", "u700": "ugrd_pres_abv700mb", "v700": "vgrd_pres_abv700mb",
    "u500": "ugrd_pres_abv700mb", "v500": "vgrd_pres_abv700mb", "u300": "ugrd_pres_abv700mb",
    "v300": "vgrd_pres_abv700mb", "u250": "ugrd_pres_abv700mb", "v250": "vgrd_pres_abv700mb",
    "w850": "vvel_pres", "z500": "hgt_pres_abv700mb", "soilw": "soilw_bgrnd", "psfc": "pres_sfc",
    "t2m": "tmp_2m", "q2m": "spfh_2m",
}
# operational: pgrb2a vs pgrb2b
OPS_B = {"cape", "cin", "q850", "q700", "q500", "q2m"}

OPS_BASE = "http://noaa-gefs-pds.s3.amazonaws.com"  # plain HTTP: public data, avoids SSL CPU cost
REF_BASE = "http://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"


class DiskFull(RuntimeError):
    pass


def check_disk():
    free = shutil.disk_usage(C.DATA).free / 1e9
    if free < MIN_FREE_GB:
        raise DiskFull(f"only {free:.0f} GB free (< {MIN_FREE_GB} GB); stopping downloads")


def cycle_path(init):
    return C.GEFS_CACHE / f"gefs3_{init:%Y%m%d%H}.npz"


def _desc_ok(desc, var, fhr):
    if var == "APCP":
        return desc == f"{fhr - 6}-{fhr} hour acc fcst"
    return desc == f"{fhr} hour fcst"


def _parse_idx_all(text):
    """[(offset, end, var, level, desc)] for every message in a (possibly multi-lead) GRIB index."""
    rows = [ln.split(":") for ln in text.strip().splitlines()]
    out = []
    for k, p in enumerate(rows):
        end = int(rows[k + 1][1]) - 1 if k + 1 < len(rows) else None
        out.append((int(p[1]), end, p[3], p[4], p[5]))
    return out


def _decode_any(msg):
    """Decode a global lat/lon GRIB message at 0.5 or 0.25 degree to the CONUS analysis grid."""
    with _ECCODES_LOCK:
        h = eccodes.codes_new_from_message(msg)
        try:
            ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
            vals = eccodes.codes_get_values(h).astype(np.float32)
            if eccodes.codes_get(h, "bitmapPresent"):
                vals[vals == eccodes.codes_get(h, "missingValue")] = np.nan
            lat0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        finally:
            eccodes.codes_release(h)
    f = vals.reshape(nj, ni)
    if lat0 < 0:
        f = f[::-1]
    stride = ni // 720  # 0.25 deg -> take every 2nd point, which lands exactly on the 0.5 deg grid
    return grid.crop(f[::stride, ::stride])


def _fetch_ranges(url, wanted):
    """wanted: {key: (var, level, desc_predicate)}; returns {key: field} using one idx + one range per message."""
    idx = _parse_idx_all(_get(url + ".idx").decode())
    out = {}
    for key, (var, lev, pred) in wanted.items():
        hit = [r for r in idx if r[2] == var and r[3] == lev and pred(r[4])]
        if not hit:
            raise KeyError(f"{var}:{lev} not in {url}")
        off, end = hit[0][0], hit[0][1]
        out[key] = _decode_any(_get(url, headers={"Range": f"bytes={off}-{'' if end is None else end}"}))
    return out


def _assemble(res, path, fhrs=None):
    FHRS = list(fhrs or C.FHRS)
    out = {"fhrs": np.array(FHRS)}
    for name in CTL_FIELDS:
        out[f"ctl_{name}"] = np.stack([res[(name, f)] for f in FHRS]).astype(np.float32)
    # the reforecast marks water points with 9999 instead of a bitmap
    out["ctl_soilw"][out["ctl_soilw"] > 1] = np.nan
    out["mem5_apcp"] = np.stack([np.stack([res[(f"apcp{m}", f)] for f in FHRS]) for m in range(5)]).astype(np.float32)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    return path


def download_reforecast_cycle(init, workers=16, fhrs=None, path=None):
    FHRS = list(fhrs or globals()["FHRS"])
    path = path or cycle_path(init)
    if path.exists():
        return path
    check_disk()
    tag = f"{init:%Y%m%d%H}"
    root = f"{REF_BASE}/{init:%Y}/{tag}"
    jobs = []
    by_file = {}
    for name, fname in REF_FILE.items():
        by_file.setdefault(fname, []).append(name)
    for fname, names in by_file.items():
        url = f"{root}/c00/Days:1-10/{fname}_{tag}_c00.grib2"
        wanted = {(n, f): (CTL_FIELDS[n][0], CTL_FIELDS[n][1], (lambda d, f=f, v=CTL_FIELDS[n][0]: _desc_ok(d, v, f)))
                  for n in names for f in FHRS}
        jobs.append((url, wanted))
    for m, mem in enumerate(REF_MEMBERS):
        url = f"{root}/{mem}/Days:1-10/apcp_sfc_{tag}_{mem}.grib2"
        jobs.append((url, {(f"apcp{m}", f): ("APCP", "surface", (lambda d, f=f: _desc_ok(d, "APCP", f))) for f in FHRS}))
    res = {}
    lock = threading.Lock()

    def run(job):
        url, wanted = job
        # split each file's messages across threads: one idx fetch, then parallel byte ranges
        idx = _parse_idx_all(_get(url + ".idx").decode())

        def one(item):
            key, (var, lev, pred) = item
            hit = [r for r in idx if r[2] == var and r[3] == lev and pred(r[4])]
            if not hit:
                raise KeyError(f"{var}:{lev}:{key} not in {url}")
            off, end = hit[0][0], hit[0][1]
            arr = _decode_any(_get(url, headers={"Range": f"bytes={off}-{'' if end is None else end}"}))
            with lock:
                res[key] = arr

        with ThreadPoolExecutor(8) as inner:
            list(inner.map(one, wanted.items()))

    with ThreadPoolExecutor(max(1, workers // 8)) as ex:
        list(ex.map(run, jobs))
    return _assemble(res, path, FHRS)


def download_operational_cycle(init, workers=16, fhrs=None, path=None):
    """Control-member fields (pgrb2a + pgrb2b) and 5-member APCP from the operational GEFS."""
    FHRS = list(fhrs or globals()["FHRS"])
    path = path or cycle_path(init)
    if path.exists():
        return path
    check_disk()
    d = f"{OPS_BASE}/gefs.{init:%Y%m%d}/{init:%H}/atmos"
    jobs = []
    for f in FHRS:
        for kind, names in (("a", [n for n in CTL_FIELDS if n not in OPS_B]), ("b", [n for n in CTL_FIELDS if n in OPS_B])):
            url = f"{d}/pgrb2{kind}p5/gec00.t{init:%H}z.pgrb2{kind}.0p50.f{f:03d}"
            jobs.append((url, {(n, f): (CTL_FIELDS[n][0], CTL_FIELDS[n][1], (lambda s, f=f, v=CTL_FIELDS[n][0]: _desc_ok(s, v, f)))
                               for n in names}))
        for m, mem in enumerate(OPS_MEMBERS):
            url = f"{d}/pgrb2ap5/{mem}.t{init:%H}z.pgrb2a.0p50.f{f:03d}"
            jobs.append((url, {(f"apcp{m}", f): ("APCP", "surface", (lambda s, f=f: _desc_ok(s, "APCP", f)))}))
    res = {}
    with ThreadPoolExecutor(workers) as ex:
        for part in ex.map(lambda j: _fetch_ranges(*j), jobs):
            res.update(part)
    return _assemble(res, path, FHRS)


EXT_FHRS = list(range(90, 133, 6))


def ext_path(init):
    return C.GEFS_CACHE / f"gefs3ext_{init:%Y%m%d%H}.npz"


def load_ext(init, c):
    """Merge the Days 4-5 extension (hours 90-132) into a loaded v3 cycle dict, if cached."""
    p = ext_path(init)
    if not p.exists():
        return c
    with np.load(p) as z:
        e = {k: z[k] for k in z.files}
    for k, v in e.items():
        if k == "fhrs":
            c[k] = np.concatenate([c[k], v])
        elif k in c:
            c[k] = np.concatenate([c[k], v], axis=1 if k == "mem5_apcp" else 0)
    return c


def download_range(start, end, source, workers=16, every=1, ext=False):
    """source: 'reforecast' or 'operational'. Skips cycles already cached; stops cleanly if the disk fills.
    every=2 takes every other day (consecutive days are highly correlated, so this keeps most information)."""
    base = download_reforecast_cycle if source == "reforecast" else download_operational_cycle
    fn = (lambda i, workers: base(i, workers=workers, fhrs=EXT_FHRS, path=ext_path(i))) if ext else base
    target = ext_path if ext else cycle_path
    days = [start + dt.timedelta(days=k) for k in range(0, (end - start).days + 1, every)]
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day, 0)
        if target(init).exists():
            continue
        if ext and not cycle_path(init).exists():
            continue  # only extend cycles that exist in the base cache
        t0 = time.time()
        try:
            fn(init, workers=workers)
            print(f"[{k}/{len(days)}] v3 {source} {init:%Y-%m-%d} ok ({time.time() - t0:.0f}s)", flush=True)
        except DiskFull as e:
            print(f"STOP: {e}", flush=True)
            return
        except Exception as e:
            print(f"[{k}/{len(days)}] v3 {source} {init:%Y-%m-%d} FAILED: {e}", flush=True)
