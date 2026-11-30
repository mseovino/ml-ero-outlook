"""Live ECMWF AIFS Single (deterministic) precipitation from ECMWF open data, in the same layout as the dynamical.org
history pulled by scripts/aifs_pull.py (data/processed/aifs_single/aifs_<YYYYMMDD>.npz: "tp6" mm per 6 h ending at
"lead_h" 6..132, native 0.25 deg, CONUS 55..20N x 130..60W).

Open data stores AIFS Single tp accumulated from the start of the run in kg m-2 (= mm; checked against the dynamical.org history, unlike the physics IFS which uses m); 6-h amounts = tp(L) - tp(L - 6). The 00Z run is
posted by ~05:40Z. `compare` checks live vs dynamical.org on overlapping dates.
"""
import datetime as dt
import json

import eccodes
import numpy as np

from . import config as C
from .aiens import ECMWF_BASE, _get

OUT = C.PROCESSED / "aifs_single"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = list(range(6, 133, 6))
LATS = np.arange(55.0, 19.99, -0.25)
LONS = np.arange(-130.0, -59.99, 0.25)


def _file(init, step):
    return f"{ECMWF_BASE}/{init:%Y%m%d}/{init:%H}z/aifs-single/0p25/oper/{init:%Y%m%d%H}0000-{step}h-oper-fc"


def _tp(init, step):
    """Accumulated tp (m) on the CONUS 0.25 subset, or None."""
    base = _file(init, step)
    lines = [json.loads(ln) for ln in _get(base + ".index").decode().splitlines() if '"tp"' in ln]
    if not lines:
        return None
    off, n = lines[0]["_offset"], lines[0]["_length"]
    msg = _get(base + ".grib2", headers={"Range": f"bytes={off}-{off + n - 1}"})
    h = eccodes.codes_new_from_message(msg)
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        v = eccodes.codes_get_values(h).astype(np.float32).reshape(nj, ni)
        lat0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        lon0 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        d = eccodes.codes_get(h, "jDirectionIncrementInDegrees")
    finally:
        eccodes.codes_release(h)
    iy = np.rint((lat0 - LATS) / d).astype(int)
    ix = (np.rint(((LONS - lon0) % 360) / d).astype(int)) % ni
    return v[np.ix_(iy, ix)]


def download(init, overwrite=False, lag=0):
    """lag > 0 (the early run only, 2026-11-30): the run `lag` hours earlier at steps L + lag, saved under `init`
    with the usual lead hours (file records lagged_from), so it stands in for a 00Z run not yet posted."""
    out = OUT / (f"aifs_{init:%Y%m%d}.npz" if init.hour == 0 else f"aifs_{init:%Y%m%d%H}.npz")  # 06Z/12Z runs keep their hour
    if out.exists() and not overwrite:
        return out
    run = init - dt.timedelta(hours=lag)
    acc = {0: (_tp(run, lag) if lag else None)}
    if acc[0] is None:
        if lag:
            raise RuntimeError(f"AIFS Single tp missing at step {lag} for {run:%Y%m%d%H}")
        acc[0] = np.zeros((len(LATS), len(LONS)), np.float32)
    for s in LEADS:
        a = _tp(run, s + lag)
        if a is None:
            raise RuntimeError(f"AIFS Single tp missing at step {s + lag} for {run:%Y%m%d%H}")
        acc[s] = a
    tp6 = np.stack([np.maximum(acc[s] - acc[s - 6], 0) for s in LEADS]).astype(np.float16)
    part = out.with_name(out.stem + ".partial.npz")
    np.savez_compressed(part, tp6=tp6, lat=LATS.astype(np.float32), lon=LONS.astype(np.float32),
                        lead_h=np.array(LEADS), source="ecmwf-open-data",
                        lagged_from=f"{run:%Y%m%d%H}" if lag else "")
    part.replace(out)
    return out


def download_fallback(init):
    """Early run: the 00Z run, else the previous 12Z run shifted 12 h. Returns (path, note)."""
    try:
        return download(init), "ok"
    except Exception as e0:
        return download(init, lag=12), f"lagged 12 h ({str(e0)[:80]})"


def compare(day):
    """Live open-data vs dynamical.org history for one 00Z init (history file must exist)."""
    init = dt.datetime(day.year, day.month, day.day)
    hist = np.load(OUT / f"aifs_{init:%Y%m%d}.npz")
    tmp = OUT / "_compare"
    tmp.mkdir(exist_ok=True)
    live_p = tmp / f"aifs_{init:%Y%m%d}.npz"
    if not live_p.exists():
        acc = {0: np.zeros((len(LATS), len(LONS)), np.float32)}
        for s in LEADS:
            acc[s] = _tp(init, s)
        tp6 = np.stack([np.maximum(acc[s] - acc[s - 6], 0) for s in LEADS]).astype(np.float16)
        np.savez_compressed(live_p, tp6=tp6)
    a = np.load(live_p)["tp6"].astype(np.float32)
    b = hist["tp6"].astype(np.float32)
    ok = np.isfinite(a) & np.isfinite(b)
    return dict(shape_ok=a.shape == b.shape, max_abs=float(np.abs(a - b)[ok].max()), mean_abs=float(np.abs(a - b)[ok].mean()),
                corr=float(np.corrcoef(a[ok], b[ok])[0, 1]), max_live=float(a[ok].max()), max_hist=float(b[ok].max()))
