"""GEFSv12 reforecast 6-h QPF (5 members, 00Z, Days 1-5) for Model B's longer history (VALIDATION.md section 29 next lever).

Source: s3://noaa-gefs-retrospective/GEFSv12/reforecast/<yyyy>/<init>/<mem>/Days:1-10/apcp_sfc_<init>_<mem>.grib2
(0.25-deg global, 3-h and 6-h buckets). Only the 6-h buckets ending f18..f132 are fetched (idx byte ranges).
0.25 -> 0.5 deg: 3x3 kernel [a, 1-2a, a]^2 with a = 0.15, then every other point. Chosen by matching NCEP's own
operational 0.5-deg GEFS files from the 0.25-deg ones (2026-10-09, validated on 2026-07-15: MAE 0.015 mm, heavy-rain
bias < 1%, p99.9 within 1%), so reforecast and live inputs are made the same way.
Output data/processed/gefs_refcst/refc_<yyyymmdd>.npz: mem_apcp (5, 20, NY, NX) float16 mm, fhrs. Resumable.
    python -m scripts.refcst_pull 2002-07-01 2019-12-31 [--procs 6]
"""
import argparse
import datetime as dt
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import requests
from scipy import ndimage as ndi

from ero import config as C, grid

BASE = "http://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
MEMBERS = ["c00", "p01", "p02", "p03", "p04"]
FHRS = list(range(18, 133, 6))
ALPHA = 0.15
KERNEL = np.outer([ALPHA, 1 - 2 * ALPHA, ALPHA], [ALPHA, 1 - 2 * ALPHA, ALPHA])
OUT = C.PROCESSED / "gefs_refcst"
OUT.mkdir(parents=True, exist_ok=True)
_S = {}


def path(d):
    return OUT / f"refc_{d:%Y%m%d}.npz"


def _get(url, headers=None):
    s = _S.setdefault("s", requests.Session())
    for k in range(6):
        try:
            r = s.get(url, headers=headers, timeout=90)
            if r.status_code == 404:
                raise FileNotFoundError(url)
            if r.status_code in (200, 206):
                return r.content
        except FileNotFoundError:
            raise
        except Exception:
            pass
        time.sleep(2 ** k)
    raise RuntimeError(f"failed after retries: {url}")


def to_half(b):
    import eccodes
    h = eccodes.codes_new_from_message(b)
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        v = eccodes.codes_get_values(h).reshape(nj, ni).astype(np.float64)
        lat0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
    finally:
        eccodes.codes_release(h)
    if (nj, ni) != (721, 1440):
        raise ValueError(f"unexpected grid {nj}x{ni}")
    if lat0 < 0:
        v = v[::-1]
    return grid.crop(ndi.convolve(v, KERNEL, mode="wrap")[::2, ::2]).astype(np.float32)


def ranges(url):
    idx = [l.split(":") for l in _get(url + ".idx").decode().strip().splitlines()]
    out = {}
    for k, p in enumerate(idx):
        if len(p) > 5 and p[3] == "APCP":
            a, b = p[5].split(" ")[0].split("-")
            if int(b) - int(a) == 6 and int(b) in FHRS:
                out[int(b)] = (int(p[1]), int(idx[k + 1][1]) - 1 if k + 1 < len(idx) else None)
    missing = [f for f in FHRS if f not in out]
    if missing:
        raise ValueError(f"idx lacks 6-h buckets ending {missing}")
    return out


def one(d):
    p = path(d)
    if p.exists():
        return d, "exists", 0.0
    t0 = time.time()
    init = f"{d:%Y%m%d}00"
    try:
        urls = {m: f"{BASE}/{d:%Y}/{init}/{m}/Days%3A1-10/apcp_sfc_{init}_{m}.grib2" for m in MEMBERS}
        with ThreadPoolExecutor(8) as ex:
            R = dict(zip(MEMBERS, ex.map(ranges, urls.values())))
            jobs = [(m, f) for m in MEMBERS for f in FHRS]
            blobs = list(ex.map(lambda mf: _get(urls[mf[0]], {"Range": f"bytes={R[mf[0]][mf[1]][0]}-"
                                                               f"{'' if R[mf[0]][mf[1]][1] is None else R[mf[0]][mf[1]][1]}"}),
                                jobs))
        arr = np.zeros((len(MEMBERS), len(FHRS), grid.NY, grid.NX), np.float32)
        for (m, f), b in zip(jobs, blobs):
            arr[MEMBERS.index(m), FHRS.index(f)] = to_half(b)
        if not np.isfinite(arr).all() or arr.min() < -0.01 or arr.max() > 1000:
            raise ValueError(f"bad values min {arr.min()} max {arr.max()}")
        part = p.with_name(p.stem + ".partial.npz")
        np.savez_compressed(part, mem_apcp=np.clip(arr, 0, None).astype(np.float16), fhrs=np.array(FHRS))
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
    a = ap.parse_args()
    days = [a.start + dt.timedelta(days=k) for k in range((a.end - a.start).days + 1)]
    todo = [d for d in days if not path(d).exists()]
    print(f"{len(days)} days, {len(todo)} to fetch", flush=True)
    t0, n, bad = time.time(), 0, []
    with ProcessPoolExecutor(a.procs) as ex:
        for d, status, secs in ex.map(one, todo, chunksize=1):
            n += 1
            if status != "ok":
                bad.append((d, status))
                print(f"{d} {status}", flush=True)
            if n % 50 == 0 or n == len(todo):
                rate = n / (time.time() - t0)
                print(f"progress {n}/{len(todo)} ({rate * 3600:.0f}/h, ETA {(len(todo) - n) / rate / 3600:.1f} h) "
                      f"problems {len(bad)}", flush=True)
    print(f"== DONE refcst: {n - len(bad)} ok, {len(bad)} problems", flush=True)
    for d, s in bad:
        print(f"   {d} {s}")


if __name__ == "__main__":
    main()
