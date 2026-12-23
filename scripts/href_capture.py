"""Nightly HREF and REFS capture (NOMADS keeps ~2 days; there is no public archive). For a future version, not used by any
model. REFS (RRFS-based ensemble, SCN 26-48) replaces HREF (planned Oct 6, slipped to Nov 2026); captured from
2026-10-20 to overlap with HREF: same products and keys, forecast hours 1-60, from refs/prod, else refs/para (the
file records which) -> data/processed/refs/refs_<YYYYMMDDHH>.npz.
HREF (with NAM, HiResW ARW and SREF) was retired 2026-11-04 (forecaster); NOMADS href/prod ends at href.20261103, so
HREF cycles from 11/04 on report FAILED / missing in the log (not a step failure). REFS continues from refs/prod.
Since 2026-11-12 NOMADS has not answered the cloud runner for REFS, so REFS falls back to NOAA's public copy on AWS
(scripts/refs_backfill.py, same keys; source "aws"; added 2026-12-23).

For each 00Z/12Z cycle still on NOMADS and not yet captured: products ffri (P > FFG, P > 2/5/10/100-yr ARI), eas
(neighbourhood P of 1-24 h QPF thresholds), lpmm and pmmn (probability-matched QPF), forecast hours 1-48.
Every precipitation message is reduced to 0.5-degree cell mean and max (land and water) and saved to
data/processed/href/href_<YYYYMMDDHH>.npz; raw GRIB is deleted after processing. Keys:
"<product>|<shortName>|<stepRange>|<threshold>|mean" (and "|max"). <threshold> = the GRIB scaled value of the
probability limit, scale factor 3: for HREF's "probability above upper limit" messages (probabilityType 1) that is
scaledValueOfUpperLimit (eas tp: mm x 1000, e.g. 25400 = 25.4 mm; ffri tp: ARI years x 1000; ffri ppffg: FFG
duration h x 1000), otherwise scaledValueOfLowerLimit.
Fixed 2026-10-13: before that the key used only the lower limit (always 0 for HREF), so eas thresholds and ffri ARI
levels overwrote each other (only the last survived); ppffg was unaffected (distinct step ranges). Cycles still on
NOMADS at the fix were re-captured to href_<cycle>_fix.npz (the old files are kept).
    python -m scripts.href_capture
"""
import datetime as dt
import time

import pyproj  # noqa: F401  (before eccodes on Linux; see ero/__init__.py)
import eccodes
import numpy as np
import requests

from ero import config as C, grid

BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/href/prod/href.{d:%Y%m%d}/ensprod/href.t{h:02d}z.conus.{p}.f{f:02d}.grib2"
REFS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/refs/{stage}/refs.{d:%Y%m%d}/{h:02d}/ensprod/refs.t{h:02d}z.{p}.f{f:02d}.conus.grib2"
MODELS = {"href": {"out": C.PROCESSED / "href", "hours": range(1, 49)},
          "refs": {"out": C.PROCESSED / "refs", "hours": range(1, 61)}}
PRODUCTS = ["ffri", "eas", "lpmm", "pmmn"]
KEEP = {"tp", "ppffg"}
OUT = MODELS["href"]["out"]
for _m in MODELS.values():
    _m["out"].mkdir(parents=True, exist_ok=True)
_IDX = {}


def _cells(h):
    key = (eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj"))
    if key not in _IDX:
        lats = eccodes.codes_get_array(h, "latitudes")
        lons = eccodes.codes_get_array(h, "longitudes")
        lons = np.where(lons > 180, lons - 360, lons)
        iy = np.rint((grid.LATS[0] - lats) / C.RES).astype(int)
        ix = np.rint((lons - grid.LONS[0]) / C.RES).astype(int)
        ok = (iy >= 0) & (iy < grid.NY) & (ix >= 0) & (ix < grid.NX)
        flat = np.where(ok, iy.clip(0, grid.NY - 1) * grid.NX + ix.clip(0, grid.NX - 1), -1)
        order = np.argsort(flat, kind="stable")
        _IDX[key] = (flat, order)
    return _IDX[key]


def _reduce(v, flat, order):
    ok = flat[order] >= 0
    cells, vals = flat[order][ok], v[order][ok]
    good = np.isfinite(vals) & (vals < 9e20)
    n = grid.NY * grid.NX
    s = np.bincount(cells[good], vals[good], n)
    c = np.bincount(cells[good], minlength=n)
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, cells[good], vals[good])
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)
    mx = np.where(c > 0, mx, np.nan).astype(np.float32)
    return mean.reshape(grid.NY, grid.NX), mx.reshape(grid.NY, grid.NX)


def _messages(buf):
    """Split a GRIB2 byte string into messages (section 0 holds the total length, bytes 8-15)."""
    i = 0
    while True:
        i = buf.find(b"GRIB", i)
        if i < 0 or i + 16 > len(buf):
            return
        n = int.from_bytes(buf[i + 8:i + 16], "big")
        yield buf[i:i + n]
        i += n


def _refs_stage(d, h, session):
    """"prod" once REFS is operational, else "para"; None if neither has this cycle."""
    for stage in ("prod", "para"):
        url = REFS_BASE.format(stage=stage, d=d, h=h, p="ffri", f=1)
        try:
            if session.head(url, timeout=60).status_code == 200:
                return stage
        except requests.RequestException:
            pass
    return None


def _refs_aws(d, h):
    """The same capture from the AWS copy (complete about 3.7 h after the cycle)."""
    if dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.datetime(d.year, d.month, d.day, h) > dt.timedelta(hours=24):
        return "not on NOMADS; more than a day old, saved last night (gaps: scripts/refs_backfill.py)"
    from concurrent.futures import ThreadPoolExecutor

    from scripts.refs_backfill import backfill
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))
    with ThreadPoolExecutor(16) as pool:
        return "not on NOMADS; AWS " + backfill(d, h, s, pool, whole=True)


def capture(d, h, session, suffix="", model="href"):
    out_p = MODELS[model]["out"] / f"{model}_{d:%Y%m%d}{h:02d}{suffix}.npz"
    if out_p.exists():
        return "exists"
    stage = None
    if model == "refs":
        stage = _refs_stage(d, h, session)
        if stage is None:
            return _refs_aws(d, h)
    out, missing = {}, 0
    for p in PRODUCTS:
        for f in MODELS[model]["hours"]:
            url = BASE.format(d=d, h=h, p=p, f=f) if model == "href" else REFS_BASE.format(stage=stage, d=d, h=h, p=p, f=f)
            r = None
            for k in range(3):
                try:
                    r = session.get(url, timeout=120)
                    break
                except requests.RequestException:
                    time.sleep(2 ** k)
            if r is None or r.status_code != 200:
                missing += 1
                continue
            for msg in _messages(r.content):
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
        return f"nothing captured ({missing} files missing)"
    age = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.datetime(d.year, d.month, d.day, h)
    if missing and age < dt.timedelta(hours=18):
        return f"incomplete ({missing} files missing), cycle only {age} old - not saved, retry next run"
    if stage:
        out["source"] = np.array(stage)
    part = out_p.with_name(out_p.stem + ".partial.npz")
    np.savez_compressed(part, **out)
    part.replace(out_p)
    return f"ok{f' ({stage})' if stage else ''}: {len(out) // 2} fields, {missing} files missing"


def main():
    s = requests.Session()
    today = dt.datetime.now(dt.timezone.utc).date()
    for model in MODELS:
        for d in (today - dt.timedelta(days=1), today):
            for h in (0, 12):
                try:
                    print(f"{model} {d} {h:02d}Z: {capture(d, h, s, model=model)}", flush=True)
                except Exception as e:
                    print(f"{model} {d} {h:02d}Z: FAILED {e}", flush=True)
    print("== HREF / REFS capture done", flush=True)


if __name__ == "__main__":
    main()
