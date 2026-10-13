"""Provisional (look-only) verification for the viewer: the latest posted UFVS, or an MRMS stand-in before it's posted.

Never written to the official caches: UFVS copies go to data/raw/ufvs_prelim/, MRMS to data/processed/mrms_prelim/.
Official scores stay in scripts/score_live.py (final UFVS only, VALIDATION.md section 21).
"""
import datetime as dt
import email.utils

import numpy as np
import requests

from . import config as C, grid, mrms, ufvs

PRELIM_UFVS = C.RAW / "ufvs_prelim"
PRELIM_MRMS = C.PROCESSED / "mrms_prelim"
FINAL_DAYS = 5
REFETCH_HOURS = 3


def _now():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def window_done(valid):
    return _now() >= dt.datetime.combine(valid + dt.timedelta(days=1), dt.time(13))


def _copy_url(layer, valid, k):
    return ufvs._url(layer, valid).replace("_vday1_", f"_vday{k}_")


def _from_copies(layer, valid):
    """WPC sometimes posts a day's layers only under later-lead names (vday2-5). Those copies are normally
    byte-identical (scripts/check_vday_copies.py); look-only rule: use them only if every available copy agrees."""
    import hashlib
    got = {}
    for k in (2, 3, 4, 5):
        r = requests.get(_copy_url(layer, valid, k), timeout=60)
        if r.status_code == 200:
            got[k] = r
        elif r.status_code != 404:
            r.raise_for_status()
    if not got or len({hashlib.sha256(r.content).hexdigest() for r in got.values()}) != 1:
        return None, sorted(got)
    return got[min(got)], sorted(got)


def _ufvs(valid):
    """(obs grid, posted time) from the latest UFVS posting, or (None, None) if nothing is posted yet.
    Falls back to identical vday2-5 copies when the vday1 file is missing (marked in .from_copies)."""
    PRELIM_UFVS.mkdir(parents=True, exist_ok=True)
    posted = None
    for layer in ufvs.LAYERS:
        f = PRELIM_UFVS / f"{layer}_{valid:%Y%m%d}.geojson"
        final = _now() > dt.datetime.combine(valid + dt.timedelta(days=FINAL_DAYS), dt.time(0))
        fresh = f.exists() and (final or _now() - dt.datetime.utcfromtimestamp(f.stat().st_mtime)
                                < dt.timedelta(hours=REFETCH_HOURS))
        if not fresh:
            r = requests.get(ufvs._url(layer, valid), timeout=60)
            if r.status_code == 404:
                rc, ks = _from_copies(layer, valid)
                if rc is not None:
                    r = rc
                    f.with_suffix(".from_copies").write_text(",".join(f"vday{k}" for k in ks))
            elif r.status_code == 200:
                f.with_suffix(".from_copies").unlink(missing_ok=True)
            if r.status_code == 200:
                f.write_bytes(r.content)
                lm = r.headers.get("Last-Modified")
                if lm:
                    t = email.utils.parsedate_to_datetime(lm).replace(tzinfo=None)
                    (f.with_suffix(".posted")).write_text(t.isoformat())
            elif r.status_code != 404:
                r.raise_for_status()
        p = f.with_suffix(".posted")
        if p.exists():
            t = dt.datetime.fromisoformat(p.read_text())
            posted = max(posted, t) if posted else t
    saved, ufvs.RAW_DIR = ufvs.RAW_DIR, PRELIM_UFVS
    try:
        st4 = ufvs._rasterize_day(valid, ["ST4gFFG", "ST4gARI"])
        rep = ufvs._rasterize_day(valid, ["LSRFLASH", "LSRREG", "USGS"])
    finally:
        ufvs.RAW_DIR = saved
    if st4 is None:
        return None, None
    return st4 | (rep if rep is not None else False), posted


def _mrms(valid):
    """MRMS FLASH ARI/FFG stand-in on the 0.5-degree grid (same box thresholds as the backtests)."""
    PRELIM_MRMS.mkdir(parents=True, exist_ok=True)
    saved = mrms.day_path
    mrms.day_path = lambda d: PRELIM_MRMS / f"mrms_{d:%Y%m%d}.npz"
    try:
        mrms.process_day(valid)
        b = mrms.load_day_boxes(valid)
    finally:
        mrms.day_path = saved
    if b is None:
        return None
    lat = np.concatenate([b["ari"][0], b["ffg"][0]])
    lon = np.concatenate([b["ari"][1], b["ffg"][1]])
    obs = np.zeros((grid.NY, grid.NX), bool)
    if len(lat):
        obs |= grid.points_within(lat, lon)
    return obs


def truth(valid):
    """dict(obs, source, final) or None if the window isn't over / nothing is available. No frozen mask."""
    if not window_done(valid):
        return None
    obs, posted = _ufvs(valid)
    if obs is not None:
        final = _now() > dt.datetime.combine(valid + dt.timedelta(days=FINAL_DAYS), dt.time(0))
        src = "UFVS final" if final else f"UFVS provisional (posted {posted:%b %d %H:%MZ})" if posted else "UFVS provisional"
        cp = sorted({c for c in (PRELIM_UFVS.glob(f"*_{valid:%Y%m%d}.from_copies"))})
        if cp:
            src += f" [from WPC's {cp[0].read_text()} copies]"
        return dict(obs=obs, source=src, final=final)
    obs = _mrms(valid)
    if obs is None:
        return None
    return dict(obs=obs, source="MRMS stand-in (UFVS not posted yet)", final=False)
