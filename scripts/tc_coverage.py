"""How much of a landfalling tropical cyclone's rain swath actually verifies? (informal, context for the Isaias case)

For every Atlantic / East Pacific TC day 2021-2026 with the centre over or near CONUS land during the 12Z-12Z ERO day:
  swath   = land cells within 300 km of the 3-hourly centre positions in the day
  observed= MRMS stand-in label (FLASH ARI/FFG boxes -> 40 km; 2021+) and, where posted, masked full UFVS (Jun 2024+)
  cores   = swath cells whose 3x3 neighbourhood (land only) verified fraction is >= 0.40 ("MDT-like") / >= 0.70
            ("HIGH-like"); a perfect-hindsight upper bound on how much area a sharp forecast could justify
  speed   = mean translation speed over the day (kt)
    python -m scripts.tc_coverage    -> output/tc_coverage.csv + printed table
"""
import datetime as dt
import gzip
import io

import numpy as np
import pandas as pd
import requests
from scipy import ndimage as ndi

from ero import config as C, grid, mrms

RAW = C.RAW / "besttrack"
RAW.mkdir(parents=True, exist_ok=True)
HURDAT = {"al": "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt",
          "ep": "https://www.nhc.noaa.gov/data/hurdat/hurdat2-nepac-1949-2025-092926.txt"}
BTK2026 = "https://ftp.nhc.noaa.gov/atcf/btk/"
SWATH_KM, NEAR_KM = 300.0, 150.0
L = grid.land_mask()


def _get(url, path):
    if not path.exists():
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_bytes()


def _lat(s):
    return float(s[:-1]) * (1 if s[-1] == "N" else -1)


def _lon(s):
    return float(s[:-1]) * (-1 if s[-1] == "W" else 1)


def hurdat():
    rows = []
    for basin, url in HURDAT.items():
        txt = _get(url, RAW / url.rsplit("/", 1)[1]).decode()
        sid = name = None
        for line in txt.splitlines():
            f = [x.strip() for x in line.split(",")]
            if f[0][:2] in ("AL", "EP", "CP") and len(f) <= 4:
                sid, name = f[0], f[1]
                continue
            t = dt.datetime.strptime(f[0] + f[1], "%Y%m%d%H%M")
            if t.year < 2021:
                continue
            rows.append(dict(sid=sid, name=name, time=t, lat=_lat(f[4]), lon=_lon(f[5]), vmax=int(f[6]), status=f[3]))
    return pd.DataFrame(rows)


def btk2026():
    import re
    html = requests.get(BTK2026, timeout=120).text
    rows = []
    for fn in sorted(set(re.findall(r"b(?:al|ep)(?:0[1-9]|[1-4][0-9])2026\.dat", html))):
        txt = _get(BTK2026 + fn, RAW / fn).decode(errors="ignore")
        for line in txt.splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) < 9 or not f[6] or not f[7]:
                continue
            t = dt.datetime.strptime(f[2], "%Y%m%d%H")
            lat = int(f[6][:-1]) / 10 * (1 if f[6][-1] == "N" else -1)
            lon = int(f[7][:-1]) / 10 * (-1 if f[7][-1] == "W" else 1)
            nm = f[27] if len(f) > 27 and f[27] else fn[1:5].upper()
            rows.append(dict(sid=fn[1:9].upper(), name=nm, time=t, lat=lat, lon=lon, vmax=int(f[8] or 0),
                             status=f[10] if len(f) > 10 else ""))
    d = pd.DataFrame(rows).drop_duplicates(["sid", "time"])
    d["name"] = d.groupby("sid").name.transform("last")
    return d


def km_to_land(lat, lon):
    d = grid.points_within(np.array([lat]), np.array([lon]), km=NEAR_KM)
    return bool((d & L).any())


def swath(pos):
    m = grid.points_within(pos.lat.values, pos.lon.values, km=SWATH_KM)
    return m & L


def mrms_label(d):
    b = mrms.load_day_boxes(d)
    if b is None:
        return None
    lat = np.concatenate([b["ari"][0], b["ffg"][0]])
    lon = np.concatenate([b["ari"][1], b["ffg"][1]])
    obs = np.zeros(L.shape, bool)
    if len(lat):
        obs |= grid.points_within(lat, lon)
    return obs & L


UF = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
UFD = dict(zip(UF["dates"].tolist(), range(len(UF["dates"]))))


def ufvs_label(d):
    k = UFD.get(int(f"{d:%Y%m%d}"))
    return None if k is None else UF["obs"][k].astype(bool) & L


def cores(obs, sw):
    k = np.ones((3, 3))
    num = ndi.convolve((obs & L).astype(float), k, mode="constant")
    den = ndi.convolve(L.astype(float), k, mode="constant")
    frac = np.where(den > 0, num / np.maximum(den, 1), 0)
    return int((sw & (frac >= 0.4)).sum()), int((sw & (frac >= 0.7)).sum())


def main():
    bt = pd.concat([hurdat(), btk2026()], ignore_index=True)
    bt = bt[bt.groupby("sid").vmax.transform("max") >= 34]
    out = []
    for sid, g in bt.groupby("sid"):
        g = g.sort_values("time").set_index("time")
        g = g[~g.index.duplicated()]
        g3 = g[["lat", "lon"]].resample("3h").interpolate()
        g3["vmax"] = g.vmax.reindex(g3.index).ffill()
        near = np.array([km_to_land(a, b) for a, b in zip(g3.lat, g3.lon)])
        g3 = g3[near]
        if g3.empty:
            continue
        days = sorted({(t - dt.timedelta(hours=12)).date() for t in g3.index})
        for d in days:
            t0 = dt.datetime.combine(d, dt.time(12))
            pos = g3[(g3.index >= t0) & (g3.index <= t0 + dt.timedelta(days=1))]
            if len(pos) < 1:
                continue
            full = g[["lat", "lon"]].resample("3h").interpolate()
            full = full[(full.index >= t0) & (full.index <= t0 + dt.timedelta(days=1))]
            step = np.hypot(np.diff(full.lat) * 111, np.diff(full.lon) * 111 * np.cos(np.radians(full.lat[:-1])))
            speed = float(step.sum() / (3 * len(step)) / 1.852) if len(step) else np.nan
            sw = swath(pos)
            row = dict(sid=sid, name=g.name.iloc[0], valid=d.isoformat(), vmax_max=int(pos.vmax.max()),
                       speed_kt=round(speed, 1), swath=int(sw.sum()))
            for tag, lab in (("mrms", mrms_label(d)), ("ufvs", ufvs_label(d))):
                if lab is None:
                    continue
                row[f"{tag}_ver"] = int((lab & sw).sum())
                row[f"{tag}_frac"] = round(float((lab & sw).sum() / max(sw.sum(), 1)), 3)
                row[f"{tag}_core40"], row[f"{tag}_core70"] = cores(lab, sw)
            out.append(row)
    df = pd.DataFrame(out).sort_values("valid")
    df.to_csv(C.OUTPUT / "tc_coverage.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
