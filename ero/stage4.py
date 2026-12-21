"""Stage IV QPE (from the IEM archive) for era-consistent labels, 2002 onward.

Per ERO day (12Z D -> 12Z D+1) we keep, on the native ~4-km HRAP grid:
  q24  : 24-h total (ST4.{D+1}12.24h)
  q6   : max of the four 6-h totals ending 18Z, 00Z, 06Z, 12Z
Then an empirical 5-year average recurrence interval per pixel is estimated from the training years, and
exceedances (plus Flood/Flash Flood reports) become labels, calibrated per region to WPC's UFVS.
"""
import datetime as dt
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import eccodes
import numpy as np
import requests

from . import config as C, grid

BASE = "http://mesonet.agron.iastate.edu/archive/data"  # plain HTTP: avoids SSL CPU cost
OUT = C.PROCESSED / "stage4"
OUT.mkdir(parents=True, exist_ok=True)
GEO_PATH = OUT / "hrap_latlon.npz"
import os
from pathlib import Path
ARI_PATH = Path(os.environ["ERO_ARI_PATH"]) if os.environ.get("ERO_ARI_PATH") else OUT / "ari5_empirical.npz"
ARI_YEARS = 5  # recurrence interval (years)


def day_path(d):
    return OUT / f"st4_{d:%Y%m%d}.npz"


def _fetch(url, session):
    for k in range(5):
        try:
            r = session.get(url, timeout=(10, 120))   # connect limit: an unreachable server must not hold up the nightly run
            if r.status_code == 404:
                return None
            if r.status_code < 500:
                r.raise_for_status()
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None


def _decode(msg, want_geo=False):
    h = eccodes.codes_new_from_message(msg)
    try:
        nx, ny = eccodes.codes_get(h, "Nx"), eccodes.codes_get(h, "Ny")
        v = eccodes.codes_get_values(h).astype(np.float32)
        if eccodes.codes_get(h, "bitmapPresent"):
            v[v == eccodes.codes_get(h, "missingValue")] = np.nan
        geo = None
        if want_geo:
            geo = (eccodes.codes_get_array(h, "latitudes").reshape(ny, nx).astype(np.float32),
                   eccodes.codes_get_array(h, "longitudes").reshape(ny, nx).astype(np.float32))
    finally:
        eccodes.codes_release(h)
    v[v > 2000] = np.nan  # occasional garbage values
    return v.reshape(ny, nx), geo


def _url(t, hours):
    return f"{BASE}/{t:%Y/%m/%d}/stage4/ST4.{t:%Y%m%d%H}.{hours:02d}h.grib"


QUARANTINE_LOG = C.PROCESSED / "stage4_quarantine.log"
MAX_REFETCH = 3  # re-downloads of a quarantined day before giving up (no endless retry loop)


def _valid(path):
    try:
        with np.load(path) as z:
            return z["q24"].shape == z["q6"].shape and z["q24"].ndim == 2
    except Exception:
        return False


def quarantine(path, reason):
    """Move an unreadable cache file aside (never delete) and log it; returns how often this day was quarantined."""
    qdir = path.parent / "quarantine"
    qdir.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path.replace(qdir / f"{path.stem}.{stamp}{path.suffix}")
    with open(QUARANTINE_LOG, "a", encoding="utf-8") as f:
        print(stamp, path.name, reason, file=f)
    print(f"stage4 quarantine: {path.name} ({reason})", flush=True)
    return len(list(qdir.glob(f"{path.stem}.*")))


def process_day(d):
    """Download and reduce one ERO day. Returns (path, error-or-None). A cached file that does not read back is
    quarantined (data/processed/stage4/quarantine/, logged) and re-downloaded, at most MAX_REFETCH times per day."""
    path = day_path(d)
    if path.exists():
        if _valid(path):
            return path, None
        if quarantine(path, "unreadable cache file") > MAX_REFETCH:
            return path, "quarantined too often; not re-downloaded"
    s = requests.Session()
    start = dt.datetime(d.year, d.month, d.day, 12)
    end = start + dt.timedelta(days=1)
    m24 = _fetch(_url(end, 24), s)
    m6 = [_fetch(_url(start + dt.timedelta(hours=6 * k), 6), s) for k in (1, 2, 3, 4)]
    if m24 is None and all(m is None for m in m6):
        return path, "missing"
    q24 = q6 = None
    if m24 is not None:
        q24, geo = _decode(m24, want_geo=not GEO_PATH.exists())
        if geo is not None and not GEO_PATH.exists():
            np.savez_compressed(GEO_PATH, lat=geo[0], lon=geo[1])
    six = [_decode(m)[0] for m in m6 if m is not None]
    if six and all(x.shape == six[0].shape for x in six):
        with np.errstate(all='ignore'):
            import warnings; warnings.filterwarnings('ignore', 'All-NaN')
            q6 = np.nanmax(np.stack(six), axis=0)
        if q24 is None and len(six) == 4:
            q24 = np.nansum(np.stack(six), axis=0)
    if q24 is None:
        return path, "no 24h"
    if q6 is None:
        q6 = np.full_like(q24, np.nan)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(tmp, q24=q24.astype(np.float16), q6=q6.astype(np.float16), n6=len(six))
    tmp.replace(path)
    return path, None


def download_range(start, end, workers=4):
    """Polite to IEM: a few parallel days at a time; skips cached days."""
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    days = [d for d in days if not day_path(d).exists()]
    # shuffled (deterministically) so a partial download still covers every year evenly
    days = [days[i] for i in np.random.default_rng(0).permutation(len(days))]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for k, (path, err) in enumerate(pool.map(process_day, days), 1):
            if err and err != "missing":
                print(f"{path.stem}: {err}", flush=True)
            if k % 100 == 0:
                print(f"[{k}/{len(days)}] stage4 {time.time() - t0:.0f}s", flush=True)


def load_day(d):
    path = day_path(d)
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            return z["q24"].astype(np.float32), z["q6"].astype(np.float32)
    except Exception as e:  # unreadable (e.g. truncated) cache file: quarantine it so process_day re-downloads it
        try:
            quarantine(path, f"load_day: {str(e)[:80]}")
        except Exception:
            pass
        return None


def build_ari(start=dt.date(2002, 7, 1), end=C.TRAIN_END):
    """Empirical 5-yr ARI per pixel for 24-h and daily-max 6-h totals: the value exceeded on ~one day per
    5 years of *available* record (k-th largest daily value, k = years_with_data / 5), lightly smoothed.
    Training years only. Works with partial (randomly sampled) Stage IV coverage."""
    from scipy import ndimage as ndi
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    days = [d for d in days if day_path(d).exists()]
    n_years = len(days) / 365.25
    k = max(1, int(round(n_years / ARI_YEARS)))
    top = {}
    count = None
    for i, d in enumerate(days):
        x = load_day(d)
        if x is None:
            continue
        for name, v in zip(("q24", "q6"), x):
            v = np.nan_to_num(v, nan=-1)[None]
            top[name] = v if name not in top else np.sort(np.concatenate([top[name], v]), axis=0)[-k:]
        valid = np.isfinite(x[0])
        count = valid.astype(np.int32) if count is None else count + valid
        if (i + 1) % 1000 == 0:
            print(f"  ari {i + 1}/{len(days)}", flush=True)
    out = {"k": k, "n_years": n_years, "n_days": count}
    for name, t in top.items():
        thr = t[0].astype(np.float32)  # k-th largest
        thr[count < 0.8 * count.max()] = np.nan  # pixels with too little record
        smooth = ndi.median_filter(np.nan_to_num(thr, nan=0), size=5).astype(np.float32)
        out[name] = np.where(np.isfinite(thr), smooth, np.nan)
    np.savez_compressed(ARI_PATH, **out)
    print(f"empirical {ARI_YEARS}-yr ARI from {len(days)} days ({n_years:.1f} years of data, k={k})")


def exceedance_points(d, scale=1.0):
    """(lat, lon) of Stage IV pixels exceeding scale x the 5-yr ARI at 6 h or 24 h on ERO day d, or None."""
    x = load_day(d)
    if x is None:
        return None
    a = np.load(ARI_PATH)
    geo = np.load(GEO_PATH)
    hit = np.zeros(x[0].shape, bool)
    for v, thr in zip(x, (a["q24"], a["q6"])):
        hit |= np.nan_to_num(v, nan=0) > scale * np.where(np.isfinite(thr), np.maximum(thr, 25.4), np.inf)
    iy, ix = np.nonzero(hit)
    lon = geo["lon"][iy, ix]
    return geo["lat"][iy, ix], np.where(lon > 180, lon - 360, lon)
