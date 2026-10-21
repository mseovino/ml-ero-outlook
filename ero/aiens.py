"""AI ensemble QPF: NOAA AIGEFS ("EAGLE", 31 members, Jun 2025+) and ECMWF AIFS ENS (51 members, Jul 2025+).

Per 00Z cycle we keep 6-h precipitation buckets ending f18..f132 for every member, on the 0.5-degree CONUS grid,
in data/ai/<model>_<YYYYMMDDHH>.npz as `mem_apcp` (members, hours, NY, NX) in mm. Same layout as the GEFS caches,
so the existing QPF feature code applies unchanged.
"""
import datetime as dt
import os
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import eccodes
import numpy as np

from . import config as C, grid
from .gefs import _ECCODES_LOCK, _get, _parse_idx

AI_DIR = C.DATA / "ai"
AI_DIR.mkdir(parents=True, exist_ok=True)
FHRS = list(range(18, 133, 6))
MIN_FREE_GB = float(os.environ.get("ERO_MIN_FREE_GB", 150))  # cloud runner sets this lower

AIGEFS_BASE = "http://noaa-nws-graphcastgfs-pds.s3.amazonaws.com/EAGLE_ensemble"
AIGEFS_MEMBERS = [f"mem{i:03d}" for i in range(0, 31)]
# Google Cloud mirror of ECMWF open data: the AWS bucket throttles hard ("SlowDown") under sustained use
ECMWF_BASE = "https://storage.googleapis.com/ecmwf-open-data"
ECMWF_AWS = "http://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"


def path(model, init):
    return AI_DIR / f"{model}_{init:%Y%m%d%H}.npz"


def _decode_global(msg):
    """Decode any regular global lat/lon field (0.25, 0.4 or 0.5 deg; either longitude convention) and sample it at
    the 0.5-degree CONUS grid points by nearest neighbour."""
    with _ECCODES_LOCK:
        h = eccodes.codes_new_from_message(msg)
        try:
            ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
            v = eccodes.codes_get_values(h).astype(np.float32)
            if eccodes.codes_get(h, "bitmapPresent"):
                v[v == eccodes.codes_get(h, "missingValue")] = np.nan
            lat0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
            lon0 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
            dlat = eccodes.codes_get(h, "jDirectionIncrementInDegrees")
            dlon = eccodes.codes_get(h, "iDirectionIncrementInDegrees")
        finally:
            eccodes.codes_release(h)
    f = v.reshape(nj, ni)
    v[np.abs(v) > 1e10] = np.nan
    north_first = lat0 > 0
    iy = np.rint(((lat0 - grid.LATS) if north_first else (grid.LATS - lat0)) / dlat).astype(int)
    ix = np.rint(((grid.LONS - lon0) % 360) / dlon).astype(int) % ni
    return f[np.ix_(iy, ix)]


def _check_disk():
    if shutil.disk_usage(C.DATA).free / 1e9 < MIN_FREE_GB:
        raise RuntimeError("disk free below limit; stopping")


# ---------------- NOAA AIGEFS ----------------
def _aigefs_url(init, mem, fhr):
    return (f"{AIGEFS_BASE}/aigefs.{init:%Y%m%d}/{init:%H}/{mem}/model/atmos/grib2/"
            f"aigefs.t{init:%H}z.sfc.f{fhr:03d}.grib2")


def download_aigefs(init, workers=16, fhrs=None, lag=0):
    """lag > 0 (live fallback, 2026-10-21): fetch the run `lag` hours earlier at forecast hours f + lag and save it
    under `init` with the usual hours, so it stands in for a missing run (file records lagged_from)."""
    fhrs = list(fhrs or FHRS)
    out_path = path("aigefs", init)
    if out_path.exists():
        return out_path
    _check_disk()
    run = init - dt.timedelta(hours=lag)

    def one(job):
        mem, f = job
        url = _aigefs_url(run, mem, f + lag)
        try:
            idx = _parse_idx(_get(url + ".idx").decode(), f + lag)
        except FileNotFoundError:
            return job, None
        off, end = idx[("APCP", "surface")]
        try:
            msg = _get(url, headers={"Range": f"bytes={off}-{'' if end is None else end}"}, retries=2)
            if msg[:4] != b"GRIB":
                raise ValueError("index offset is not a GRIB message")
        except Exception:
            # some cycles (e.g. early Apr 2026) have .idx offsets that don't match the file: walk the messages
            msg = _scan_for_apcp(url, f + lag)
        return job, _decode_global(msg)

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, [(m, f) for m in AIGEFS_MEMBERS for f in fhrs]))
    members = [m for m in AIGEFS_MEMBERS if all(res.get((m, f)) is not None for f in fhrs)]
    if len(members) < 10:
        raise RuntimeError(f"only {len(members)} complete AIGEFS members")
    arr = np.stack([np.stack([res[(m, f)] for f in fhrs]) for m in members]).astype(np.float16)
    _save(out_path, arr, members, fhrs, lagged_from=f"{run:%Y%m%d%H}" if lag else None)
    return out_path


def download_aigefs_fallback(init, lags=(6, 12, 18)):
    """Live: the 00Z run, else the most recent earlier run (18Z, 12Z, 06Z of the day before) shifted in time."""
    try:
        return download_aigefs(init), None
    except Exception as e0:
        for lag in lags:
            try:
                return download_aigefs(init, lag=lag), f"lagged {lag} h ({e0})"[:200]
            except Exception:
                continue
        raise


def download_ep_fallback(model, init):
    """Live: the 00Z ep products, else the previous 12Z run's (Day d window = its steps 24+24(d-1)..48+24(d-1))."""
    try:
        return download_ep(model, init), None
    except Exception as e0:
        return download_ep(model, init, lag=12), f"lagged 12 h ({e0})"[:200]


def _scan_for_apcp(url, fhr):
    """Find the 6-h APCP bucket ending at fhr by walking GRIB2 message headers with small range requests."""
    off = 0
    for _ in range(60):
        head = _get(url, headers={"Range": f"bytes={off}-{off + 15}"})
        if head[:4] != b"GRIB":
            break
        n = int.from_bytes(head[8:16], "big")
        if head[6] == 0:  # discipline 0 (meteorological): check category/number in section 4 (product definition)
            first = _get(url, headers={"Range": f"bytes={off}-{off + 511}"})
            pos = 16
            while pos + 5 <= len(first):
                sec_len, sec = int.from_bytes(first[pos:pos + 4], "big"), first[pos + 4]
                if sec == 4:
                    if first[pos + 9] == 1 and first[pos + 10] == 8:  # category 1 (moisture), number 8 (APCP)
                        msg = _get(url, headers={"Range": f"bytes={off}-{off + n - 1}"})
                        with _ECCODES_LOCK:
                            h = eccodes.codes_new_from_message(msg)
                            try:
                                start, end = (eccodes.codes_get(h, "startStep"), eccodes.codes_get(h, "endStep"))
                            finally:
                                eccodes.codes_release(h)
                        if (start, end) == (fhr - 6, fhr):
                            return msg
                    break
                if sec_len <= 0:
                    break
                pos += sec_len
        off += n
    raise RuntimeError(f"APCP {fhr - 6}-{fhr} h not found in {url}")


# ---------------- ECMWF AIFS ENS ----------------
def _ecmwf_file(init, step, kind):
    return (f"{ECMWF_BASE}/{init:%Y%m%d}/{init:%H}z/aifs-ens/0p25/enfo/"
            f"{init:%Y%m%d%H}0000-{step}h-enfo-{kind}")


def download_aifsens(init, workers=16):
    """tp is accumulated from the start of the run (m): 6-h buckets = tp(step) - tp(step - 6)."""
    out_path = path("aifsens", init)
    if out_path.exists():
        return out_path
    _check_disk()
    steps = [FHRS[0] - 6] + FHRS
    jobs = []
    for step in steps:
        for kind in ("cf", "pf"):
            base = _ecmwf_file(init, step, kind)
            try:
                lines = [json.loads(ln) for ln in _get(base + ".index").decode().splitlines() if '"tp"' in ln]
            except FileNotFoundError:
                continue
            for r in lines:
                if r.get("param") == "tp":
                    jobs.append((base + ".grib2", int(r.get("number", 0)), step, r["_offset"], r["_length"]))

    def one(job):
        url, num, step, off, length = job
        for k in range(8):  # ECMWF's bucket answers bursts with 503 "Slow Down": back off and retry
            try:
                return (num, step), _decode_global(_get(url, headers={"Range": f"bytes={off}-{off + length - 1}"}))
            except Exception as e:
                if "503" not in str(e) or k == 7:
                    raise
                time.sleep(min(60, 3 * 2 ** k))

    with ThreadPoolExecutor(min(workers, 4)) as ex:
        acc = dict(ex.map(one, jobs))
    members = sorted({n for n, _ in acc})
    members = [n for n in members if all((n, s) in acc for s in steps)]
    if len(members) < 10:
        raise RuntimeError(f"only {len(members)} complete AIFS ENS members")
    arr = np.stack([np.stack([np.maximum(acc[(n, f)] - acc[(n, f - 6)], 0) * 1000 for f in FHRS]) for n in members])
    _save(out_path, arr.astype(np.float16), [str(n) for n in members])
    return out_path


# ---------------- ECMWF ensemble products: 24-h exceedance probabilities ----------------
EP_THRESH = ["tpg1", "tpg5", "tpg10", "tpg20", "tpg25", "tpg50", "tpg100"]  # mm in 24 h
EP_WINDOWS = {1: "12-36", 2: "36-60", 3: "60-84", 4: "84-108", 5: "108-132"}


def _ep_base(model, init):
    sub = {"aifsens_ep": "aifs-ens/0p25", "ifsens_ep": "ifs/0p25"}[model]
    base = ECMWF_BASE
    if model == "ifsens_ep" and init < dt.datetime(2024, 2, 1):
        sub, base = "0p4-beta", ECMWF_AWS  # the Google mirror doesn't carry the 0.4-degree beta files
    return f"{base}/{init:%Y%m%d}/{init:%H}z/{sub}/enfo/{init:%Y%m%d%H}0000-240h-enfo-ep"


class IndexMismatch(RuntimeError):
    pass


_LAST_REQ = [0.0]
_REQ_LOCK = threading.Lock()
MIN_INTERVAL = 0.3  # seconds between ECMWF requests: their bucket throttles bursts with "SlowDown"


def _get_slow(url, headers=None, grib=False):
    """GET with pacing and patient retries. S3 sometimes answers a throttled request with an XML SlowDown body (and
    status 200 or 503); with grib=True the payload must also be a complete GRIB message."""
    for k in range(10):
        with _REQ_LOCK:
            wait = _LAST_REQ[0] + MIN_INTERVAL - time.time()
            if wait > 0:
                time.sleep(wait)
            _LAST_REQ[0] = time.time()
        try:
            b = _get(url, headers=headers, retries=1)
            if b"<Error>" in b[:400] or b[:5] == b"<?xml":
                raise RuntimeError("SlowDown")
            if grib and (b[:4] != b"GRIB" or b[-4:] != b"7777"):
                raise IndexMismatch("index offsets don't match the GRIB file")
            return b
        except (FileNotFoundError, IndexMismatch):
            raise
        except Exception:
            if k == 9:
                raise
            time.sleep(min(120, 5 * 2 ** k))


def download_ep(model, init, workers=1, lag=0):
    """Probabilities (%) of 24-h precipitation >= 1/5/10/20/25/50/100 mm for ERO Days 1-5: (7, 5, NY, NX) uint8.
    lag=12 (live fallback): the previous 12Z run, whose steps 24-48 .. 120-144 cover the same 12Z-12Z days."""
    out_path = path(model, init)
    if out_path.exists():
        return out_path
    _check_disk()
    run = init - dt.timedelta(hours=lag)
    base = _ep_base(model, run)
    windows = EP_WINDOWS if not lag else {d: f"{int(w.split('-')[0]) + lag}-{int(w.split('-')[1]) + lag}" for d, w in EP_WINDOWS.items()}
    want = {(w, t): None for w in windows.values() for t in EP_THRESH}
    # Until ~mid-2026 the .index is several sub-indexes concatenated, each restarting at offset 0, while the .grib2
    # is the matching sub-files concatenated in the same order: shift each segment by the sizes of those before it.
    shift, seg_end = 0, 0
    for k, ln in enumerate(_get_slow(base + ".index").decode().splitlines()):
        r = json.loads(ln)
        if r["_offset"] == 0 and k > 0:
            shift += seg_end
            seg_end = 0
        seg_end = max(seg_end, r["_offset"] + r["_length"])
        key = (r.get("step"), r.get("param"))
        if key in want:
            want[key] = (r["_offset"] + shift, r["_length"])
    missing = [k for k, v in want.items() if v is None]
    if missing:
        raise RuntimeError(f"missing {len(missing)} products, e.g. {missing[:2]}")

    def one(item):
        (w, t), (off, ln) = item
        return (w, t), _decode_global(_get_slow(base + ".grib2", headers={"Range": f"bytes={off}-{off + ln - 1}"}, grib=True))

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, want.items()))
    arr = np.stack([np.stack([res[(windows[d], t)] for d in sorted(windows)]) for t in EP_THRESH])
    tmp = out_path.with_name(out_path.stem + ".partial.npz")
    extra = {"lagged_from": np.array(f"{run:%Y%m%d%H}")} if lag else {}
    np.savez_compressed(tmp, prob=np.clip(np.nan_to_num(arr), 0, 100).astype(np.uint8), thresholds_mm=np.array([1, 5, 10, 20, 25, 50, 100]),
                        days=np.array(sorted(windows)), **extra)
    tmp.replace(out_path)
    return out_path


def _save(out_path, arr, members, fhrs=None, lagged_from=None):
    tmp = out_path.with_name(out_path.stem + ".partial.npz")
    extra = {"lagged_from": np.array(lagged_from)} if lagged_from else {}
    np.savez_compressed(tmp, mem_apcp=arr, fhrs=np.array(fhrs or FHRS), members=np.array(members), **extra)
    tmp.replace(out_path)


def download_range(model, start, end, workers=16):
    fn = {"aigefs": download_aigefs, "aifsens": download_aifsens,
          "aifsens_ep": lambda i, workers: download_ep("aifsens_ep", i),
          "ifsens_ep": lambda i, workers: download_ep("ifsens_ep", i)}[model]
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day, 0)
        if path(model, init).exists():
            continue
        t0 = time.time()
        try:
            fn(init, workers=workers)
            print(f"[{k}/{len(days)}] {model} {init:%Y-%m-%d} ok ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"[{k}/{len(days)}] {model} {init:%Y-%m-%d} FAILED: {e}", flush=True)


def load(model, init):
    p = path(model, init)
    if not p.exists():
        return None
    with np.load(p) as z:
        return z["mem_apcp"].astype(np.float32)
