"""Backfill REFS cycles from the NOAA operational RRFS bucket on AWS (s3://noaa-rrfs-ops-pds, public; REFS from the
parallel start 2026-08-12 18Z). Same products, forecast hours, reduction and keys as scripts.href_capture (REFS), but
only the APCP / PPFFG messages are fetched (byte ranges from the .idx files). Output data/processed/refs/
refs_<YYYYMMDDHH>.npz with source "aws" (the nightly capture's files say "prod" / "para"); existing files are kept.
    python -m scripts.refs_backfill [YYYYMMDD_first] [YYYYMMDD_last]     (default 20260813 .. 20261019)
"""
import datetime as dt
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pyproj  # noqa: F401  (before eccodes on Linux; see ero/__init__.py)
import eccodes
import numpy as np
import requests

from scripts.href_capture import KEEP, MODELS, PRODUCTS, _cells, _messages, _reduce

AWS = "https://noaa-rrfs-ops-pds.s3.amazonaws.com/refs.{d:%Y%m%d}/{h:02d}/ensprod/refs.t{h:02d}z.{p}.f{f:02d}.conus.grib2"
VARS = {"APCP", "PPFFG"}


def _get(session, url, headers=None):
    for k in range(4):
        try:
            r = session.get(url, headers=headers, timeout=120)
            if r.status_code in (200, 206, 404):
                return r
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None


def fetch(session, d, h, p, f):
    """The APCP / PPFFG messages of one file as bytes (None if the file is missing)."""
    url = AWS.format(d=d, h=h, p=p, f=f)
    r = _get(session, url + ".idx")
    if r is None or r.status_code != 200:
        return None
    lines = [ln.split(":") for ln in r.text.strip().splitlines()]
    starts = [int(ln[1]) for ln in lines]
    want = [(starts[i], starts[i + 1] - 1 if i + 1 < len(starts) else None) for i, ln in enumerate(lines) if ln[3] in VARS]
    if not want:
        return b""
    ranges = []
    for a, b in want:  # merge adjacent messages into one request
        if ranges and ranges[-1][1] is not None and ranges[-1][1] + 1 == a:
            ranges[-1] = (ranges[-1][0], b)
        else:
            ranges.append((a, b))
    out = b""
    for a, b in ranges:
        r = _get(session, url, {"Range": f"bytes={a}-{'' if b is None else b}"})
        if r is None or r.status_code not in (200, 206):
            return None
        out += r.content
    return out


def backfill(d, h, session, pool, whole=False):
    """Save one cycle; whole=True saves it only when every file is there (a cycle still being posted is left for the next run)."""
    out_p = MODELS["refs"]["out"] / f"refs_{d:%Y%m%d}{h:02d}.npz"
    if out_p.exists():
        return "exists"
    jobs = [(p, f) for p in PRODUCTS for f in MODELS["refs"]["hours"]]
    bufs = list(pool.map(lambda pf: fetch(session, d, h, *pf), jobs))
    out, missing = {}, 0
    for (p, f), buf in zip(jobs, bufs):
        if buf is None:
            missing += 1
            continue
        for msg in _messages(buf):
            g = eccodes.codes_new_from_message(msg)
            try:
                sn = eccodes.codes_get(g, "shortName")
                if sn not in KEEP:
                    continue
                step = eccodes.codes_get(g, "stepRange")

                def _gv(k):
                    return eccodes.codes_get(g, k) if eccodes.codes_is_defined(g, k) else None
                ptype = _gv("probabilityType")
                lo = _gv("scaledValueOfUpperLimit") if ptype == 1 else _gv("scaledValueOfLowerLimit")
                lo = "" if lo is None else lo
                flat, order = _cells(g)
                mean, mx = _reduce(eccodes.codes_get_values(g), flat, order)
                key = f"{p}|{sn}|{step}|{lo}"
                out[key + "|mean"], out[key + "|max"] = mean, mx
            finally:
                eccodes.codes_release(g)
    if not out:
        return f"nothing ({missing} files missing)"
    if whole and missing:
        return f"incomplete ({missing} files missing) - not saved, retry next run"
    out["source"] = np.array("aws")
    part = out_p.with_name(out_p.stem + ".partial.npz")
    np.savez_compressed(part, **out)
    part.replace(out_p)
    return f"ok: {len(out) // 2} fields, {missing} files missing"


def main():
    a = dt.datetime.strptime(sys.argv[1] if len(sys.argv) > 1 else "20260813", "%Y%m%d")
    b = dt.datetime.strptime(sys.argv[2] if len(sys.argv) > 2 else "20261019", "%Y%m%d")
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
    with ThreadPoolExecutor(24) as pool:
        d = a
        while d <= b:
            for h in (0, 12):
                t0 = time.time()
                try:
                    st = backfill(d, h, s, pool)
                except Exception as e:
                    st = f"FAILED {e}"
                print(f"refs {d:%Y-%m-%d} {h:02d}Z: {st} ({time.time() - t0:.0f}s)", flush=True)
            d += dt.timedelta(days=1)
    print("== REFS backfill done", flush=True)


if __name__ == "__main__":
    main()
