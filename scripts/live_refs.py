"""Live: the REFS / RRFS step, the last step of the impact-scale outlook on Days 1-3 (VALIDATION.md 227, 228, 230, 231, 235; approved by the forecaster 2026-12-23).
REFS odds of rain above flash flood guidance move Marginal and Slight cells; Moderate and High are never changed (checked, else the map stays as it was).
Called by scripts/live_impact_overlay.write for the overnight run, the Day 1 update ("16z") and the Days 2-3 update ("u20").
  overnight Day 1, 2     00Z REFS (gaps in the guidance filled from the 00Z RRFS) -> 00Z RRFS -> unchanged
  overnight Day 3        00Z RRFS -> unchanged
  Day 1 update           12Z REFS if posted -> 00Z REFS f12-36 -> unchanged
  Days 2-3 update        12Z REFS -> 12Z RRFS -> unchanged
The signal used is saved in the run directory (refs_signal.npz), so a rerun gives the same map without a download.
Off switch: an empty file models/REFS_LAST_OFF (new manifest and static upload), or START in the future.
    python -m scripts.live_refs try <init> [16z|u20]     download and print the signal of one run; writes nothing"""
import datetime as dt
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pyproj  # noqa: F401  (before eccodes on Linux; see ero/__init__.py)
import numpy as np
import requests
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import refs_last as R

START = "20261224"                                           # first 00Z run that gets the step; older runs stay as issued
OFF, BUDGET = C.MODELS / "REFS_LAST_OFF", 420.0              # seconds for all downloads of one call
AWS = "https://noaa-rrfs-ops-pds.s3.amazonaws.com/"
REFS = AWS + "refs.{t:%Y%m%d}/{t:%H}/ensprod/refs.t{t:%H}z.ffri.f{f:02d}.conus.grib2"
RRFS = AWS + "rrfs.{t:%Y%m%d}/{t:%H}/rrfs.t{t:%H}z.2dfld.3km.f{f:03d}.conus.grib2"
RUNS = {None: {1: "d1", 2: "o2", 3: "o3"}, "16z": {1: "u1"}, "u20": {2: "m2", 3: "m3"}}
FIRST = {"d1": 13, "o2": 37, "o3": 61, "m2": 25, "m3": 49}   # first of the 24 RRFS forecast hours


def _get(ses, url, end, rng=None):
    for k in range(3):
        if time.monotonic() > end:
            return None
        try:
            r = ses.get(url, headers={"Range": rng} if rng else None, timeout=30)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1 + k)
    return None


def _fetch(ses, url, end, want):
    """GRIB messages of one file whose .idx fields satisfy want(fields); None if the file is not there."""
    x = _get(ses, url + ".idx", end)
    if x is None:
        return None
    ln = [q.split(":") for q in x.decode().strip().splitlines()]
    out = []
    for i, q in enumerate(ln):
        if len(q) > 5 and want(q):
            b = _get(ses, url, end, f"bytes={q[1]}-{int(ln[i + 1][1]) - 1 if i + 1 < len(ln) else ''}")
            if b is None:
                return None
            out.append(b)
    return out


def _grids(bufs):
    """(stepRange, threshold, cell mean, cell max) of every message."""
    import eccodes
    from scripts.href_capture import _cells, _messages, _reduce
    for b in bufs:
        for m in _messages(b):
            g = eccodes.codes_new_from_message(m)
            try:
                k = "scaledValueOfLowerLimit"
                t = eccodes.codes_get(g, k) if eccodes.codes_is_defined(g, k) else 0
                mean, mx = _reduce(eccodes.codes_get_values(g), *_cells(g))
                yield eccodes.codes_get(g, "stepRange"), t, mean, mx
            finally:
                eccodes.codes_release(g)


def refs(t, lo, hi, need, end):
    """Largest P(rain > FFG) of the cell over f lo-hi (3-h and 6-h windows), 0-1, NaN without guidance; None if too few windows."""
    ok = {f"{a}-{a + n}" for n in (3, 6) for a in range(lo, hi - n + 1, 3)}
    ses, x = requests.Session(), {}
    with ThreadPoolExecutor(6) as ex:
        want = lambda q: q[3] == "PPFFG" and any(f"{w} hour" in q[5] for w in ok)
        B = list(ex.map(lambda f: _fetch(ses, REFS.format(t=t, f=f), end, want), range(lo + 3, hi + 1, 3)))
    for w, _, _, mx in _grids(b for y in B if y for b in y):
        if w in ok:
            x[w] = mx
    if len(x) < need:
        return None
    x = np.stack(list(x.values())).astype(float)
    m = ~(np.isfinite(x) & (x > -5)).any(0)
    return np.where(m, np.nan, np.clip(np.where(np.isfinite(x), x, -10).max(0), 0, 100) / 100)


def rrfs(t, f0, init, end):
    """Peak 1-h / 3-h RRFS rain over FFG (as sections 226 / 228) for 24 hours from f0; None with more than 2 hours missing or no FFG file."""
    q = C.PROCESSED / "ffg" / f"ffg_{init}.npz"
    if not q.exists():
        return None
    with np.load(q) as z:
        f1, f3 = z["ffg1"].astype(np.float32), z["ffg3"].astype(np.float32)
    ses = requests.Session()
    with ThreadPoolExecutor(6) as ex:
        B = list(ex.map(lambda f: _fetch(ses, RRFS.format(t=t, f=f), end, lambda x: x[3] == "APCP" and x[5].startswith(f"{f - 1}-{f} hour acc")), range(f0, f0 + 24)))
    if sum(not b for b in B) > 2:
        return None
    m, x = np.zeros((24, *R.L.shape), np.float32), np.zeros((24, *R.L.shape), np.float32)
    for k, b in enumerate(B):
        for _, _, mean, mx in _grids(b[:1] if b else []):
            m[k], x[k] = np.nan_to_num(mean).astype(np.float16), np.nan_to_num(mx).astype(np.float16)
    c = np.cumsum(np.concatenate([np.zeros((1, *R.L.shape), np.float32), m]), 0)
    p1, p3 = x.max(0), (c[3:] - c[:-3]).max(0)
    with np.errstate(all="ignore"):
        r = np.fmax(np.where(f1 > 0, p1 / f1, np.nan), np.where(f3 > 0, p3 / f3, np.nan))
    return ndi.uniform_filter(np.clip(np.nan_to_num(r), 0, 2), 3, mode="nearest")


def signal(run, init, end):
    """(signal, source "refs" / "rrfs", fill or None, label) of one run, or None when nothing usable is posted."""
    t0 = dt.datetime.strptime(init, "%Y%m%d")
    t = t0 + dt.timedelta(hours=12 if run[0] in "um" else 0)
    gap = lambda s: float(np.isnan(s)[R.L].mean())
    if run != "o3":
        s = refs(t, *R.HOURS[run], end)
        if s is not None and gap(s) <= .02:
            return s, "refs", None, f"{t:%H}Z REFS"
        if s is not None:
            f = rrfs(t, FIRST[run], init, end) if run in FIRST else None
            return s, "refs", f, f"{t:%H}Z REFS, no guidance on {gap(s):.0%} of land" + (" (filled from RRFS)" if f is not None else " (those cells unchanged)")
    if run == "u1":                                          # the 12Z run is not in yet: the 00Z run of the same day (231)
        s = refs(t0, *R.HOURS["d1"], end)
        if s is None:
            return None
        f = rrfs(t0, FIRST["d1"], init, end) if gap(s) > .02 else None
        return s, "refs00", f, "00Z REFS" + (f", no guidance on {gap(s):.0%} of land" + (" (filled from RRFS)" if f is not None else " (those cells unchanged)") if gap(s) > .02 else "")
    f = rrfs(t, FIRST[run], init, end)
    return None if f is None else (f, "rrfs", None, f"{t:%H}Z RRFS")


def _saved(out, run):
    p = out / "refs_signal.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        if f"{run}_signal" not in z.files:
            return None
        return z[f"{run}_signal"].astype(float), str(z[f"{run}_source"]), z[f"{run}_fill"].astype(float) if f"{run}_fill" in z.files else None, str(z[f"{run}_label"])


def moderates(d, valid, old, new, sig, src, fill):
    """Section 301b, overnight only: (map, record). Any problem, or the switch off, leaves the map of the REFS step."""
    from scripts import refs_moderates as RM
    if not RM.ON:
        return new, {}
    try:
        x = RM.step(d, valid, old, new, sig, src, fill)
        if x is None:
            return new, {}
        a, b = np.nan_to_num(new), np.nan_to_num(x)
        low = (a < .40) & (b < .40)
        if x.shape != new.shape or (np.isfinite(x) != np.isfinite(new)).any() or b.min() < 0 or not np.array_equal(a[low], b[low]) or not np.array_equal(b[a >= .70], a[a >= .70]) or (b[a < .70] >= .70).any():
            return new, {"moderates": "safety check failed; Moderates unchanged"}
        return x, {"moderates": {"before": int((a >= .40).sum()), "after": int((b >= .40).sum()), "new": int(((a < .40) & (b >= .40)).sum())}}
    except Exception as e:
        return new, {"moderates": f"error: {str(e)[:150]}"}


def step(init, sh, valid, kind=None, out=None, budget=BUDGET):
    """(final grids, the grids before the step for the days it changed, meta record). Any problem on a day leaves that day unchanged."""
    if init < START or OFF.exists() or not R.MODEL.exists():
        return sh, {}, {"applied": False, "reason": "before the start date" if init < START else "switched off (models/REFS_LAST_OFF) or models/refs_last.npz missing"}
    sh, pre, rec, keep, end = dict(sh), {}, {}, {}, time.monotonic() + budget
    with np.load(R.MODEL) as z:
        M = {k: z[k] for k in z.files}
    for d, run in RUNS[kind].items():
        if d not in sh:
            continue
        try:
            s = (_saved(out, run) if out is not None else None) or signal(run, init, end)
            if s is None:
                rec[str(d)] = {"applied": False, "reason": "no usable REFS or RRFS (not posted in time, or no guidance file)"}
                continue
            sig, src, fill, label = s
            old = np.asarray(sh[d], np.float32)
            new = R.apply(run, old, sig, valid[d], source=src, model=M, fill=fill)
            a, b = np.nan_to_num(old), np.nan_to_num(new)
            if new.shape != old.shape or (np.isfinite(new) != np.isfinite(old)).any() or b.min() < 0 or not np.array_equal(b[a >= .40], a[a >= .40]) or (b[a < .40] >= .40).any():
                rec[str(d)] = {"applied": False, "reason": "safety check failed; map unchanged"}
                continue
            pre[d], sh[d] = old, new
            c = lambda g: [int((g >= t).sum()) for t in (.05, .15, .40)]
            rec[str(d)] = {"applied": True, "source": label, "cells_before": c(a), "cells_after": c(b)}
            if kind is None:
                sh[d], m = moderates(d, valid[d], old, new, sig, src, fill)
                rec[str(d)].update(m)
            keep.update({f"{run}_signal": sig, f"{run}_source": np.array(src), f"{run}_label": np.array(label), **({f"{run}_fill": fill} if fill is not None else {})})
        except Exception as e:
            sh[d] = pre.pop(d, sh[d])
            rec[str(d)] = {"applied": False, "reason": f"error: {str(e)[:150]}"}
    if keep and out is not None:
        try:
            p = out / "refs_signal.npz"
            np.savez_compressed(p.with_name("refs_signal.partial.npz"), **keep)
            p.with_name("refs_signal.partial.npz").replace(p)
        except OSError as e:
            rec["signal_not_saved"] = str(e)[:100]
    return sh, pre, rec


if __name__ == "__main__":
    t0 = time.monotonic()
    for d_, r_ in RUNS[sys.argv[3] if len(sys.argv) > 3 else None].items():
        x_ = signal(r_, sys.argv[2], t0 + BUDGET)
        print(f"Day {d_} ({r_}):", "nothing posted" if x_ is None else f"{x_[3]}; max {np.nanmax(np.where(R.L, x_[0], np.nan)):.2f}, land mean {np.nanmean(x_[0][R.L]):.4f}", f"[{time.monotonic() - t0:.0f} s]", flush=True)
