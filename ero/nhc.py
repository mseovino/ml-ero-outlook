"""NHC official forecast tracks (OFCL, from ATCF a-decks) as ERO features (VALIDATION.md section 17, add-on B).

For a 00Z init we use the OFCL forecast whose synoptic time is that 00Z (advisory issued ~03Z, before WPC's 08Z ERO).
Features per 0.5-degree cell for an ERO day: distance to the nearest OFCL position valid in the day (positions
interpolated to 3-hourly), the forecast maximum wind at that position, and a rain-shield proxy
vmax x exp(-d^2 / (2 x 250 km)^2). Atlantic (AL) and East Pacific (EP) numbered storms.
"""
import datetime as dt
import gzip
import re
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

from . import config as C, grid

RAW = C.RAW / "atcf"
RAW.mkdir(parents=True, exist_ok=True)
URLS = {2025: "https://ftp.nhc.noaa.gov/atcf/archive/2025/", 2026: "https://ftp.nhc.noaa.gov/atcf/aid_public/"}
FAR_KM = 3000.0
SHIELD_KM = 250.0


def download(years=(2025, 2026)):
    n = 0
    for y in years:
        html = requests.get(URLS[y], timeout=120).text
        names = sorted(set(re.findall(rf"a(?:al|ep)(?:0[1-9]|[1-8][0-9]){y}\.dat\.gz", html)))  # numbered storms only
        for name in names:
            p = RAW / name
            if p.exists() and y < 2026:
                continue
            for k in range(4):
                r = requests.get(URLS[y] + name, timeout=120)
                if r.status_code < 500:
                    break
                time.sleep(2 ** k)
            if r.status_code == 200:
                p.write_bytes(r.content)
                n += 1
    print(f"a-decks downloaded/refreshed: {n}; on disk: {len(list(RAW.glob('a*.dat.gz')))}")


@lru_cache(1)
def ofcl():
    rows = []
    for p in sorted(RAW.glob("a*.dat.gz")):
        try:
            lines = gzip.open(p, "rt", errors="ignore").read().splitlines()
        except OSError:
            continue
        for line in lines:
            f = [x.strip() for x in line.split(",")]
            if len(f) < 9 or f[4] != "OFCL" or not f[6] or not f[7]:
                continue
            try:
                lat = int(f[6][:-1]) / 10 * (1 if f[6][-1] == "N" else -1)
                lon = int(f[7][:-1]) / 10 * (-1 if f[7][-1] == "W" else 1)
                rows.append(dict(storm=p.stem.split(".")[0], cycle=f[2], tau=int(f[5]), lat=lat, lon=lon,
                                 vmax=float(f[8]) if f[8] else np.nan))
            except ValueError:
                continue
    df = pd.DataFrame(rows).drop_duplicates(["storm", "cycle", "tau"])
    return df.sort_values(["storm", "cycle", "tau"]).reset_index(drop=True)


def positions(init, day):
    """OFCL positions (lat, lon, vmax) valid within ERO day `day` of a 00Z init, interpolated 3-hourly."""
    df = ofcl()
    g = df[df.cycle == f"{init:%Y%m%d}00"]
    t0, t1 = 12 + 24 * (int(day) - 1), 12 + 24 * int(day)
    pts = []
    for _, s in g.groupby("storm"):
        s = s.sort_values("tau")
        if len(s) < 2 or s.tau.max() < t0 or s.tau.min() > t1:
            continue
        taus = np.arange(max(t0, s.tau.min()), min(t1, s.tau.max()) + 1, 3)
        for t in taus:
            pts.append((np.interp(t, s.tau, s.lat), np.interp(t, s.tau, s.lon), np.interp(t, s.tau, s.vmax)))
    return np.array(pts).reshape(-1, 3)


def fields(init, day):
    """dict -> (NY, NX): nhc_dist_km (capped at 3000), nhc_vmax_kt (at the nearest position), nhc_shield."""
    pts = positions(init, day)
    if len(pts) == 0:
        return {"nhc_dist_km": np.full((grid.NY, grid.NX), FAR_KM, np.float32),
                "nhc_vmax_kt": np.zeros((grid.NY, grid.NX), np.float32),
                "nhc_shield": np.zeros((grid.NY, grid.NX), np.float32)}
    lat1, lon1 = np.radians(grid.LAT2D)[..., None], np.radians(grid.LON2D)[..., None]
    lat2, lon2 = np.radians(pts[:, 0]), np.radians(pts[:, 1])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    d = 2 * 6371.0 * np.arcsin(np.sqrt(a))  # (NY, NX, npts) km
    k = d.argmin(-1)
    dmin = np.minimum(d.min(-1), FAR_KM)
    vmax = np.nan_to_num(pts[:, 2][k])
    return {"nhc_dist_km": dmin.astype(np.float32), "nhc_vmax_kt": vmax.astype(np.float32),
            "nhc_shield": (vmax * np.exp(-dmin ** 2 / (2 * SHIELD_KM ** 2))).astype(np.float32)}
