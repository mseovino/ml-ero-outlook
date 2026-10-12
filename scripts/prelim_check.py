"""Unofficial preliminary verification of one valid day with the MRMS FLASH stand-in (full or partial window).

Forecasts for the valid day from every run that covered it (Day 1/2/3 = runs on valid, valid-1, valid-2): v1.0,
v1.1, v1.2, v1.4c, v2.0 (shadow) and WPC 08Z. CONUS Brier and Brier relative to WPC; optional zone polygons
(WPC LAT...LON strings) with coverage and mean forecasts. Nothing is written to the official caches.
    python -m scripts.prelim_check 2026-10-10 [--until 2026-10-11T19] [--zone NAME "LAT...LON string"]...
"""
import argparse
import datetime as dt
import pathlib

import numpy as np
import requests
from shapely import contains_xy
from shapely.geometry import Polygon

from ero import config as C, grid, mrms, wpc
from ero.verify import WPC_NOMINAL

L = grid.land_mask()
SCR = C.PROCESSED / "mrms_prelim"


def polygon(txt):
    lon = lambda v: -(v / 100 + (100 if v < 5000 else 0))  # WPC drops the leading 1 west of 100W
    return contains_xy(Polygon([(lon(int(x[4:])), int(x[:4]) / 100) for x in txt.split()]), grid.LON2D, grid.LAT2D) & L


def mrms_obs(valid, until):
    start = dt.datetime.combine(valid, dt.time(12))
    end = min(until, start + dt.timedelta(days=1))
    times = [start + dt.timedelta(hours=3 * k) for k in range(1, 9) if start + dt.timedelta(hours=3 * k) <= end]
    if end not in times:
        times.append(end - dt.timedelta(minutes=10))
    thr = mrms._box_thresholds()
    s = requests.Session()
    lat, lon, n = [], [], 0
    for name, (prod, t_ex) in mrms.PRODUCTS.items():
        ex = np.zeros((mrms.NJ, mrms.NI), bool)
        for t in times:
            msg = mrms._fetch(prod, t, s)
            if msg is None:
                continue
            n += 1
            ex |= mrms._decode(msg) >= t_ex
        box = ex.reshape(mrms.NJ // mrms.BOX, mrms.BOX, mrms.NI // mrms.BOX, mrms.BOX).sum((1, 3))
        iy, ix = np.nonzero(box >= thr)
        lat += list(mrms.BOX_LATS[iy]); lon += list(mrms.BOX_LONS[ix])
    obs = grid.points_within(np.array(lat), np.array(lon)) & L if lat else np.zeros(L.shape, bool)
    return obs, end, n


def forecasts(valid):
    out = {}
    for day in (1, 2, 3):
        init = valid - dt.timedelta(days=day - 1)
        s = f"{init:%Y%m%d}"
        d = C.OUTPUT / "live" / s
        for k, f, key in (("v1.0", d / f"day{day}.npz", "prob"), ("v1.1", d / f"day{day}.npz", "prob_v11"),
                          ("v1.2", d / f"day{day}_v12.npz", "prob"), ("v1.4c", d / f"day{day}_v14.npz", "prob"),
                          ("v2.0", d / f"day{day}_v20.npz", "prob"),
                          ("v2.0", C.OUTPUT / "v20_shadow" / s / f"day{day}_v20.npz", "prob")):
            if f.exists() and (k, day) not in out:
                with np.load(f) as z:
                    if key in z.files:
                        out[(k, day)] = z[key]
        try:
            c = wpc.issued_for(init)
            if c is not None:
                out[("WPC 08Z", day)] = WPC_NOMINAL[c[day]]
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("valid", type=dt.date.fromisoformat)
    ap.add_argument("--until", type=dt.datetime.fromisoformat, default=None)
    ap.add_argument("--zone", nargs=2, action="append", default=[])
    ap.add_argument("--truth", choices=["mrms", "ufvs"], default="mrms")
    a = ap.parse_args()
    if a.truth == "ufvs":
        from ero import provisional
        obs, posted = provisional._ufvs(a.valid)
        if obs is None:
            raise SystemExit("UFVS not posted")
        obs = obs & L
        print(f"valid {a.valid} 12Z: WPC UFVS provisional (posted {posted}), no frozen mask, verified land cells "
              f"{obs.sum()} ({obs[L].mean() * 100:.1f}%)")
    else:
        until = a.until or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        obs, end, n = mrms_obs(a.valid, until)
        full = end >= dt.datetime.combine(a.valid, dt.time(12)) + dt.timedelta(days=1)
        print(f"valid {a.valid} 12Z: MRMS stand-in through {end:%m-%d %H:%MZ} ({'full window' if full else 'PARTIAL'}), "
              f"{n} files, verified land cells {obs.sum()} ({obs[L].mean() * 100:.1f}%)")
    F = forecasts(a.valid)
    y = obs[L].astype(float)
    for day in (1, 2, 3):
        bw = np.mean((F[("WPC 08Z", day)][L] - y) ** 2) if ("WPC 08Z", day) in F else None
        line = f"  Day {day} (run {a.valid - dt.timedelta(days=day - 1)}):"
        for k in ("v1.0", "v1.1", "v1.2", "v1.4c", "v2.0", "WPC 08Z"):
            if (k, day) in F:
                b = np.mean((F[(k, day)][L] - y) ** 2)
                line += f" {k} {b:.5f}" + (f" ({100 * (1 - b / bw):+.0f}%)" if bw and k != "WPC 08Z" else "") + " |"
        print(line)
    for name, txt in a.zone:
        Z = polygon(txt)
        print(f"  zone {name}: {Z.sum()} cells, verified {obs[Z].mean() * 100:.0f}%")
        for day in (1, 2, 3):
            print("     Day %d: " % day + " | ".join(f"{k} {F[(k, day)][Z].mean() * 100:.0f}%" for k in
                                                   ("v1.0", "v1.1", "v1.2", "v1.4c", "v2.0", "WPC 08Z") if (k, day) in F))


if __name__ == "__main__":
    main()
