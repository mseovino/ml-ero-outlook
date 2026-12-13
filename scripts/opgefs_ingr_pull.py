"""Operational GEFS control-member ingredient fields in the reforecast format (upper-end rebuild phase 1, UPPER_END_REBUILD.md;
download approved by the user 2026-12-13). Same 13 fields, levels, member (c00) and hours (f18 .. f126 every 12 h) as
scripts/refcst_ingr_pull.py, so the long-record severity model sees one definition in training and live:
surface CAPE (pgrb2b), PWAT (pgrb2a), U/V 850/700/500/300 (pgrb2a), SPFH 850/700/500 (pgrb2b).
Output data/processed/gefs_refcst_ingr/opi_<yyyymmdd>.npz (fields (13, 10, NY, NX) float16, names, fhrs). Resumable.
    python -m scripts.opgefs_ingr_pull 2021-01-01 2026-10-31 [--procs 6] [--min-free 115]
"""
import argparse
import datetime as dt
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np

from ero import config as C, grid
from scripts.refcst_ingr_pull import FHRS, NAMES, OUT, to_grid
from scripts.refcst_pull import _get

BASE = "http://noaa-gefs-pds.s3.amazonaws.com"
SRC = {"cape": ("b", "CAPE", "surface"), "pwat": ("a", "PWAT", "entire atmosphere (considered as a single layer)"),
       "u850": ("a", "UGRD", "850 mb"), "v850": ("a", "VGRD", "850 mb"), "q850": ("b", "SPFH", "850 mb"),
       "u700": ("a", "UGRD", "700 mb"), "v700": ("a", "VGRD", "700 mb"), "q700": ("b", "SPFH", "700 mb"),
       "u500": ("a", "UGRD", "500 mb"), "v500": ("a", "VGRD", "500 mb"), "q500": ("b", "SPFH", "500 mb"),
       "u300": ("a", "UGRD", "300 mb"), "v300": ("a", "VGRD", "300 mb")}
assert list(SRC) == list(NAMES)


def path(d):
    return OUT / f"opi_{d:%Y%m%d}.npz"


def url(d, ab, fh):
    return f"{BASE}/gefs.{d:%Y%m%d}/00/atmos/pgrb2{ab}p5/gec00.t00z.pgrb2{ab}.0p50.f{fh:03d}"


def one(d, min_free=115.0):
    p = path(d)
    if p.exists():
        return d, "exists", 0.0
    if shutil.disk_usage(C.DATA).free / 1e9 < min_free:
        return d, f"STOP disk free below {min_free} GB", 0.0
    t0 = time.time()
    try:
        with ThreadPoolExecutor(8) as ex:
            keys = [(ab, fh) for ab in "ab" for fh in FHRS]
            idx = dict(zip(keys, ex.map(lambda k: [l.split(":") for l in _get(url(d, *k) + ".idx").decode().strip().splitlines()], keys)))
            jobs = []
            for name, (ab, var, lev) in SRC.items():
                for fh in FHRS:
                    recs = idx[(ab, fh)]
                    hit = [k for k, r in enumerate(recs) if len(r) > 4 and r[3] == var and r[4] == lev]
                    if len(hit) != 1:
                        raise ValueError(f"{name} f{fh}: {len(hit)} idx records")
                    k = hit[0]
                    end = int(recs[k + 1][1]) - 1 if k + 1 < len(recs) else ""
                    jobs.append((name, fh, url(d, ab, fh), f"bytes={recs[k][1]}-{end}"))
            blobs = list(ex.map(lambda j: _get(j[2], {"Range": j[3]}), jobs))
        arr = np.zeros((len(NAMES), len(FHRS), grid.NY, grid.NX), np.float32)
        for (n, h, _, _), b in zip(jobs, blobs):
            arr[NAMES.index(n), FHRS.index(h)] = to_grid(b)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite values")
        part = p.with_name(p.stem + ".partial.npz")
        np.savez_compressed(part, fields=arr.astype(np.float16), names=np.array(NAMES), fhrs=np.array(FHRS))
        part.replace(p)
        return d, "ok", time.time() - t0
    except FileNotFoundError as e:
        return d, f"missing {str(e)[-60:]}", time.time() - t0
    except Exception as e:
        return d, f"FAILED {type(e).__name__}: {str(e)[:150]}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=dt.date.fromisoformat)
    ap.add_argument("end", type=dt.date.fromisoformat)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--min-free", type=float, default=115.0)
    a = ap.parse_args()
    assert a.min_free >= 100, "never below 100 GB free"
    OUT.mkdir(parents=True, exist_ok=True)
    days = [a.start + dt.timedelta(days=k) for k in range((a.end - a.start).days + 1)]
    todo = [d for d in days if not path(d).exists()]
    print(f"{len(days)} days, {len(todo)} to fetch", flush=True)
    t0, n, bad = time.time(), 0, []
    with ProcessPoolExecutor(a.procs) as ex:
        for d, status, secs in ex.map(partial(one, min_free=a.min_free), todo, chunksize=1):
            n += 1
            if status.startswith("STOP"):
                print(f"{d} {status}", flush=True)
                ex.shutdown(cancel_futures=True)
                break
            if status != "ok":
                bad.append((d, status))
                print(f"{d} {status}", flush=True)
            if n % 50 == 0 or n == len(todo):
                rate = n / (time.time() - t0)
                print(f"progress {n}/{len(todo)} ({rate * 3600:.0f}/h, ETA {(len(todo) - n) / rate / 3600:.1f} h) "
                      f"problems {len(bad)}; disk free {shutil.disk_usage(C.DATA).free / 1e9:.0f} GB", flush=True)
    print(f"== DONE operational GEFS ingredients: {n - len(bad)} ok, {len(bad)} problems", flush=True)
    for d, s in bad:
        print(f"   {d} {s}")


if __name__ == "__main__":
    main()
