"""RRFS (deterministic, 3 km) 24-h rainfall capture for ERO Days 1-3, from NOAA's operational RRFS bucket on AWS
(s3://noaa-rrfs-ops-pds, public; 00Z runs to f084 since 2026-08-13). Archive only; the live REFS / RRFS step
(scripts/live_refs.py) has its own downloads. Forecaster 2026-12-05: RRFS reaches 84 h, so it covers Day 3 where REFS
(f60) stops; archive it for later pre-registered tests.

Per 00Z cycle only the run-total APCP messages at f012 / f036 / f060 / f084 are fetched (byte ranges from the .idx
files); Day d total = total(12 + 24 d) - total(12 + 24 (d - 1)). Reduced to the 0.5-deg grid as cell mean and cell
max (mm). Output data/processed/rrfs/rrfs_<YYYYMMDD>00.npz: d{1,2,3}_mean, d{1,2,3}_max. Existing files are kept.
Version caveat: runs before RRFS's operational start may be pre-implementation configurations.
    python -m scripts.rrfs_capture                         (nightly: today's and the previous 3 days' 00Z if missing)
    python -m scripts.rrfs_capture YYYYMMDD YYYYMMDD       (backfill a range)
"""
import datetime as dt
import sys

import pyproj  # noqa: F401  (before eccodes on Linux; see ero/__init__.py)
import eccodes
import numpy as np
import requests

from ero import config as C
from scripts.href_capture import _cells, _reduce

URL = "https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{d:%Y%m%d}/00/rrfs.t00z.2dfld.3km.f{f:03d}.conus.grib2"
OUT = C.PROCESSED / "rrfs"
HOURS = (12, 36, 60, 84)


def _get(s, url, headers=None):
    for _ in range(4):
        try:
            r = s.get(url, headers=headers, timeout=120)
            if r.status_code in (200, 206, 404):
                return r
        except requests.RequestException:
            pass
    raise RuntimeError(f"cannot fetch {url}")


def run_total(s, d, f):
    """Run-total APCP (0-f h) on the native grid -> (values, grib handle info for _cells); None if not posted."""
    r = _get(s, URL.format(d=d, f=f) + ".idx")
    if r.status_code == 404:
        return None
    lines = r.text.splitlines()
    for k, ln in enumerate(lines):
        if f":APCP:surface:0-{f} hour acc fcst" in ln:
            off = int(ln.split(":")[1])
            end = int(lines[k + 1].split(":")[1]) - 1 if k + 1 < len(lines) else ""
            b = _get(s, URL.format(d=d, f=f), headers={"Range": f"bytes={off}-{end}"}).content
            h = eccodes.codes_new_from_message(b)
            try:
                flat, order = _cells(h)
                v = eccodes.codes_get_values(h)
            finally:
                eccodes.codes_release(h)
            return v, flat, order
    return None


def capture(d, s):
    p = OUT / f"rrfs_{d:%Y%m%d}00.npz"
    if p.exists():
        return "exists"
    tot = {}
    for f in HOURS:
        x = run_total(s, d, f)
        if x is None:
            return f"f{f:03d} not posted"
        tot[f] = x
    out = {}
    for day in (1, 2, 3):
        a, b = tot[12 + 24 * day], tot[12 + 24 * (day - 1)]
        mean, mx = _reduce(np.maximum(a[0] - b[0], 0), a[1], a[2])
        out[f"d{day}_mean"], out[f"d{day}_max"] = mean, mx
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(tmp, **out, init=np.array(f"{d:%Y%m%d}00"), source=np.array("aws noaa-rrfs-ops-pds"))
    tmp.replace(p)
    return f"ok (Day 1 max {np.nanmax(out['d1_max']):.0f} mm)"


def main(a=None, b=None):
    s = requests.Session()
    if a:
        d0, d1 = (dt.datetime.strptime(x, "%Y%m%d") for x in (a, b or a))
    else:
        t = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        d1 = dt.datetime(t.year, t.month, t.day)
        d0 = d1 - dt.timedelta(days=3)
    d = d0
    while d <= d1:
        try:
            r = capture(d, s)
        except Exception as e:
            r = f"FAILED ({str(e)[:150]})"
        print(f"rrfs {d:%Y-%m-%d} 00Z: {r}", flush=True)
        d += dt.timedelta(days=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
