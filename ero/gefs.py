"""Download GEFS (v12) fields from the NOAA AWS bucket using .idx byte ranges, crop to CONUS, cache per cycle.

Per 00Z cycle we keep, at 6-hourly f18..f84:
  * ensemble mean of a handful of moisture / instability / dynamics fields
  * ensemble spread of QPF and PWAT
  * 6-h QPF from all 31 members (for exceedance and neighborhood probabilities)
"""
import datetime as dt
import threading
import time

import eccodes
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config as C, grid

BASE = "http://noaa-gefs-pds.s3.amazonaws.com"  # plain HTTP: public data, avoids SSL CPU cost

MEAN_FIELDS = {
    "apcp": ("APCP", "surface"),
    "pwat": ("PWAT", "entire atmosphere (considered as a single layer)"),
    "cape": ("CAPE", "180-0 mb above ground"),
    "cin": ("CIN", "180-0 mb above ground"),
    "rh850": ("RH", "850 mb"),
    "rh700": ("RH", "700 mb"),
    "t850": ("TMP", "850 mb"),
    "u850": ("UGRD", "850 mb"),
    "v850": ("VGRD", "850 mb"),
    "w850": ("VVEL", "850 mb"),
    "soilw": ("SOILW", "0-0.1 m below ground"),
    "psfc": ("PRES", "surface"),
    "z500": ("HGT", "500 mb"),
}
SPREAD_FIELDS = {"apcp": MEAN_FIELDS["apcp"], "pwat": MEAN_FIELDS["pwat"]}
MEMBER_FIELDS = {"apcp": MEAN_FIELDS["apcp"]}
MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]

_local = threading.local()


def _session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def file_url(init, prefix, fhr):
    return (f"{BASE}/gefs.{init:%Y%m%d}/{init:%H}/atmos/pgrb2ap5/"
            f"{prefix}.t{init:%H}z.pgrb2a.0p50.f{fhr:03d}")


def _get(url, headers=None, retries=5):
    for k in range(retries):
        try:
            r = _session().get(url, headers=headers, timeout=60)
            if r.status_code == 404:
                raise FileNotFoundError(url)
            r.raise_for_status()
            return r.content
        except FileNotFoundError:
            raise
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 ** k)


def _parse_idx(text, fhr):
    rows = []
    for line in text.strip().splitlines():
        p = line.split(":")
        rows.append((int(p[1]), p[3], p[4], p[5]))
    out = {}
    for k, (off, var, lev, desc) in enumerate(rows):
        end = rows[k + 1][0] - 1 if k + 1 < len(rows) else None
        # for accumulations keep only the 6-h bucket ending at fhr
        if var == "APCP" and desc != f"{fhr - 6}-{fhr} hour acc fcst":
            continue
        out.setdefault((var, lev), (off, end))
    return out


_ECCODES_LOCK = threading.Lock()  # eccodes' definition parser is not thread-safe


def _decode(msg):
    with _ECCODES_LOCK:
        return _decode_unlocked(msg)


def _decode_unlocked(msg):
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
    return grid.crop(f)


def fetch_fields(init, prefix, fhr, fields):
    url = file_url(init, prefix, fhr)
    idx = _parse_idx(_get(url + ".idx").decode(), fhr)
    out = {}
    for name, key in fields.items():
        off, end = idx[key]
        rng = f"bytes={off}-{'' if end is None else end}"
        out[name] = _decode(_get(url, headers={"Range": rng}))
    return out


def cycle_path(init):
    return C.GEFS_CACHE / f"gefs_{init:%Y%m%d%H}.npz"


def download_cycle(init, n_members=C.N_MEMBERS, workers=16, overwrite=False, fhrs=None, path=None):
    """Fetch one GEFS cycle and save it as a compressed npz. Returns the path."""
    fhrs = list(fhrs or C.FHRS)
    path = path or cycle_path(init)
    if path.exists() and not overwrite:
        return path
    members = MEMBERS[:n_members]
    tasks = [("geavg", f, MEAN_FIELDS) for f in fhrs]
    tasks += [("gespr", f, SPREAD_FIELDS) for f in fhrs]
    tasks += [(m, f, MEMBER_FIELDS) for m in members for f in fhrs]

    res = {}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_fields, init, p, f, flds): (p, f) for p, f, flds in tasks}
        for fu in as_completed(futs):
            res[futs[fu]] = fu.result()

    out = {"fhrs": np.array(fhrs), "members": np.array(members)}
    for name in MEAN_FIELDS:
        out[f"mean_{name}"] = np.stack([res[("geavg", f)][name] for f in fhrs]).astype(np.float32)
    for name in SPREAD_FIELDS:
        out[f"spr_{name}"] = np.stack([res[("gespr", f)][name] for f in fhrs]).astype(np.float32)
    out["mem_apcp"] = np.stack(
        [np.stack([res[(m, f)]["apcp"] for f in fhrs]) for m in members]
    ).astype(np.float16)

    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    return path


def download_range(start, end, months=None, n_members=C.N_MEMBERS, workers=16):
    """Download every 00Z cycle from `start` to `end` (inclusive dates), optionally limited to `months`."""
    d = start
    days = []
    while d <= end:
        if months is None or d.month in months:
            days.append(d)
        d += dt.timedelta(days=1)
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day, 0)
        if cycle_path(init).exists():
            continue
        t0 = time.time()
        try:
            download_cycle(init, n_members=n_members, workers=workers)
            print(f"[{k}/{len(days)}] {init:%Y-%m-%d %HZ} ok ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # keep going; a missing cycle just drops out of training
            print(f"[{k}/{len(days)}] {init:%Y-%m-%d %HZ} FAILED: {e}", flush=True)


# --- v2 "ingredient" fields: forcing, deep-layer flow for Corfidi/MBE vectors, warm-cloud depth ---
# Sampled at 18Z and 06Z of each ERO day (afternoon convection peak and nocturnal MCS regime).
EXTRA_FIELDS = {
    "u700": ("UGRD", "700 mb"), "v700": ("VGRD", "700 mb"),
    "u500": ("UGRD", "500 mb"), "v500": ("VGRD", "500 mb"),
    "u300": ("UGRD", "300 mb"), "v300": ("VGRD", "300 mb"),
    "u250": ("UGRD", "250 mb"), "v250": ("VGRD", "250 mb"),
    "t700": ("TMP", "700 mb"), "t500": ("TMP", "500 mb"),
    "rh500": ("RH", "500 mb"),
    "t2m": ("TMP", "2 m above ground"), "rh2m": ("RH", "2 m above ground"),
}
EXTRA_FHRS = [18, 30, 42, 54, 66, 78]


def extras_path(init):
    return C.GEFS_CACHE / f"gefsx_{init:%Y%m%d%H}.npz"


def download_extras(init, workers=16, overwrite=False, xfhrs=None, path=None):
    xfhrs = list(xfhrs or EXTRA_FHRS)
    path = path or extras_path(init)
    if path.exists() and not overwrite:
        return path
    def plan(f):
        # one .idx per file; merge directly adjacent messages into a single byte-range request
        url = file_url(init, "geavg", f)
        idx = _parse_idx(_get(url + ".idx").decode(), f)
        want = sorted((idx[key][0], idx[key][1], name) for name, key in EXTRA_FIELDS.items())
        groups = []
        for off, end, name in want:
            if groups and off == groups[-1][1] + 1:
                groups[-1][1] = end
                groups[-1][2].append((off, end, name))
            else:
                groups.append([off, end, [(off, end, name)]])
        return [(url, g) for g in groups]

    def fetch_group(url, g):
        start, end, members = g
        blob = _get(url, headers={"Range": f"bytes={start}-{end}"})
        return {name: _decode(blob[o - start:e - start + 1]) for o, e, name in members}

    with ThreadPoolExecutor(workers) as ex:
        plans = dict(zip(xfhrs, ex.map(plan, xfhrs)))
        futs = {ex.submit(fetch_group, url, g): f for f, jobs in plans.items() for url, g in jobs}
        res = {}
        for fu in as_completed(futs):
            for name, arr in fu.result().items():
                res[(futs[fu], name)] = arr
    out = {"xfhrs": np.array(xfhrs)}
    for n in EXTRA_FIELDS:
        out[f"x_{n}"] = np.stack([res[(f, n)] for f in xfhrs]).astype(np.float32)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    return path


def download_extras_range(start, end, workers=16):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day, 0)
        if extras_path(init).exists():
            continue
        t0 = time.time()
        try:
            download_extras(init, workers=workers)
            print(f"[{k}/{len(days)}] extras {init:%Y-%m-%d} ok ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"[{k}/{len(days)}] extras {init:%Y-%m-%d} FAILED: {e}", flush=True)


# --- Days 4-5 extension: forecast hours 90-132 in separate files (v1.0 caches untouched) ---
EXT_FHRS = list(range(90, 133, 6))
EXT_XFHRS = [90, 102, 114, 126]


def ext_path(init):
    return C.GEFS_CACHE / f"gefsext_{init:%Y%m%d%H}.npz"


def extx_path(init):
    return C.GEFS_CACHE / f"gefsextx_{init:%Y%m%d%H}.npz"


def download_ext(init, workers=16):
    download_cycle(init, workers=workers, fhrs=EXT_FHRS, path=ext_path(init))
    download_extras(init, workers=workers, xfhrs=EXT_XFHRS, path=extx_path(init))


def download_ext_range(start, end, workers=16):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day, 0)
        if ext_path(init).exists() and extx_path(init).exists():
            continue
        t0 = time.time()
        try:
            download_ext(init, workers=workers)
            print(f"[{k}/{len(days)}] ext {init:%Y-%m-%d} ok ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"[{k}/{len(days)}] ext {init:%Y-%m-%d} FAILED: {e}", flush=True)


def _merge_time(c, extra, member_keys=("mem_apcp",)):
    for k, v in extra.items():
        if k in ("fhrs", "xfhrs") and k in c:
            c[k] = np.concatenate([c[k], v])
        elif k in c and getattr(v, "ndim", 0) >= 3:
            c[k] = np.concatenate([c[k], v], axis=1 if k in member_keys else 0)
    return c


def load_cycle(init, ext=True):
    """Main cycle fields merged with the v2 extras (and the Days 4-5 extension when cached)."""
    with np.load(cycle_path(init)) as z:
        c = {k: z[k] for k in z.files}
    with np.load(extras_path(init)) as z:
        c.update({k: z[k] for k in z.files})
    if ext and ext_path(init).exists() and extx_path(init).exists():
        with np.load(ext_path(init)) as z:
            _merge_time(c, {k: z[k] for k in z.files if k != "members"})
        with np.load(extx_path(init)) as z:
            _merge_time(c, {k: z[k] for k in z.files})
    return c


def latest_cycle(max_days_back=3):
    """Most recent 00Z cycle whose last member file needed for Day 3 is on AWS."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for back in range(max_days_back + 1):
        d = (now - dt.timedelta(days=back)).date()
        init = dt.datetime(d.year, d.month, d.day, 0)
        r = requests.head(file_url(init, MEMBERS[-1], C.FHRS[-1]) + ".idx", timeout=30)
        if r.status_code == 200:
            return init
    raise RuntimeError("No complete recent 00Z GEFS cycle found on AWS")
