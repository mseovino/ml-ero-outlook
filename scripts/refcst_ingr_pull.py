"""GEFSv12 reforecast ingredient fields for the cap test's longer history (VALIDATION.md section 67 follow-up; download
approved by the user 2026-10-30: control member, 12-hourly, Days 1-5, cool seasons 2007-10 .. 2019-05, ~130 GB moved,
~5 GB kept). Hours f18, f30, ..., f126 (18Z / 06Z valid, the times the live ingredient code uses: ero.features extras).
Fields (0.25 -> 0.5 deg exactly as scripts/refcst_pull.to_half; 0.5-deg fields cropped): CAPE (surface - the reforecast has no 180-0 mb CAPE),
PWAT, U/V/SPFH at 850, U/V/SPFH at 700, U/V/SPFH at 500 (SPFH 500 from the abv700mb file), U/V at 300.
Output data/processed/gefs_refcst_ingr/refi_<yyyymmdd>.npz: fields (13, 10, NY, NX) float16, names, fhrs. Resumable.
    python -m scripts.refcst_ingr_pull 2007-10-01 2019-05-31 [--procs 6]     (Oct-May dates only)
    python -m scripts.refcst_ingr_pull 2007-06-01 2019-09-30 --months warm --min-free 115
        (2026-12-13, upper-end rebuild phase 1, download approved by the user: Jun-Sep; same files, same format)
"""
import argparse
import datetime as dt
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np

from ero import config as C, grid
from scripts.refcst_pull import BASE, _get, to_half


def to_grid(b):
    """0.25-deg fields as refcst_pull.to_half; 0.5-deg fields (the reforecast's pressure levels) cropped directly."""
    import eccodes
    h = eccodes.codes_new_from_message(b)
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        lat0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        if (nj, ni) == (721, 1440):
            return to_half(b)
        if (nj, ni) != (361, 720):
            raise ValueError(f"unexpected grid {nj}x{ni}")
        v = eccodes.codes_get_values(h).reshape(nj, ni).astype(np.float64)
    finally:
        eccodes.codes_release(h)
    if lat0 < 0:
        v = v[::-1]
    return grid.crop(v).astype(np.float32)

OUT = C.PROCESSED / "gefs_refcst_ingr"
FHRS = list(range(18, 127, 12))
MEMBER = "c00"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
MIN_FREE_GB = 150
FIELDS = [("cape", "cape_sfc", "CAPE", "surface"), ("pwat", "pwat_eatm", "PWAT", "entire atmosphere (considered as a single layer)"),
          ("u850", "ugrd_pres", "UGRD", "850 mb"), ("v850", "vgrd_pres", "VGRD", "850 mb"), ("q850", "spfh_pres", "SPFH", "850 mb"),
          ("u700", "ugrd_pres_abv700mb", "UGRD", "700 mb"), ("v700", "vgrd_pres_abv700mb", "VGRD", "700 mb"),
          ("q700", "spfh_pres_abv700mb", "SPFH", "700 mb"), ("u500", "ugrd_pres_abv700mb", "UGRD", "500 mb"),
          ("v500", "vgrd_pres_abv700mb", "VGRD", "500 mb"), ("q500", "spfh_pres_abv700mb", "SPFH", "500 mb"),
          ("u300", "ugrd_pres_abv700mb", "UGRD", "300 mb"), ("v300", "vgrd_pres_abv700mb", "VGRD", "300 mb")]
NAMES = [f[0] for f in FIELDS]


def path(d):
    return OUT / f"refi_{d:%Y%m%d}.npz"


def fh_of(desc):
    w = desc.split(" ")
    return int(w[0]) if len(w) > 2 and w[1] == "hour" and w[2] == "fcst" else None


def one(d, min_free=MIN_FREE_GB):
    p = path(d)
    if p.exists():
        return d, "exists", 0.0
    if shutil.disk_usage(C.DATA).free / 1e9 < min_free:
        return d, f"STOP disk free below {min_free} GB", 0.0
    t0 = time.time()
    init = f"{d:%Y%m%d}00"
    try:
        files = sorted({f[1] for f in FIELDS})
        urls = {f: f"{BASE}/{d:%Y}/{init}/{MEMBER}/Days%3A1-10/{f}_{init}_{MEMBER}.grib2" for f in files}
        with ThreadPoolExecutor(8) as ex:
            idx = dict(zip(files, ex.map(lambda f: [l.split(":") for l in _get(urls[f] + ".idx").decode().strip().splitlines()], files)))
            jobs = []
            for name, f, var, lev in FIELDS:
                recs = idx[f]
                for k, r in enumerate(recs):
                    if len(r) > 5 and r[3] == var and r[4] == lev and fh_of(r[5]) in FHRS:
                        end = int(recs[k + 1][1]) - 1 if k + 1 < len(recs) else ""
                        jobs.append((name, fh_of(r[5]), urls[f], f"bytes={r[1]}-{end}"))
            got = {(n, h) for n, h, _, _ in jobs}
            miss = [(n, h) for n in NAMES for h in FHRS if (n, h) not in got]
            if miss:
                raise ValueError(f"idx lacks {len(miss)} fields, e.g. {miss[:3]}")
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
    ap.add_argument("--months", choices=("cool", "warm", "all"), default="cool")
    ap.add_argument("--min-free", type=float, default=MIN_FREE_GB)
    a = ap.parse_args()
    assert a.min_free >= 100, "never below 100 GB free"
    OUT.mkdir(parents=True, exist_ok=True)
    days = [a.start + dt.timedelta(days=k) for k in range((a.end - a.start).days + 1)]
    keep = {"cool": lambda m: m in COOL, "warm": lambda m: m not in COOL, "all": lambda m: True}[a.months]
    days = [d for d in days if keep(d.month)]
    todo = [d for d in days if not path(d).exists()]
    print(f"{len(days)} {a.months}-season days, {len(todo)} to fetch", flush=True)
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
    print(f"== DONE refcst ingredients: {n - len(bad)} ok, {len(bad)} problems", flush=True)
    for d, s in bad:
        print(f"   {d} {s}")


if __name__ == "__main__":
    main()
