"""Section 93 Part B input: CPC global daily leaky-bucket soil moisture (0.5 deg, mm) on our 0.5-degree grid.
Sources (data/raw/cpc_soil, ftp.cpc.ncep.noaa.gov/wd51yf/global_daily): clim/w.<year>.tif.tar.gz (2015-2025, reprocessed
annual archives, read in memory, never extracted) and daily2026/w.<date>.tif (2026 as-issued). CPC cell centres sit at
.25 / .75 degrees, so each of our cells takes the mean of the four CPC cells whose centres lie within 0.5 degree (protocol
93 Part B); a cell needs all four finite.
    python -m scripts.cpc_soil build      -> data/processed/cpc_soil_cells.npz (dates, W [ndays, NY, NX], source flag)
    python -m scripts.cpc_soil clim       -> data/processed/cpc_soil_clim.npz (2015-2024 only; static bundle, section 97)
    Pct().grid(init) -> percentile (0-100) of the init - 2 day value vs 2015-2024 values within +-15 calendar days
    live_grid(init)  -> the same from the live file (fetched; section 97 shadow), or None when the file is unavailable
"""
import datetime as dt
import io
import sys
import tarfile

import numpy as np

from ero import config as C, grid

RAW = C.DATA / "raw" / "cpc_soil"
OUT = C.PROCESSED / "cpc_soil_cells.npz"
CLIM = C.PROCESSED / "cpc_soil_clim.npz"
LIVE = RAW / "live"
URL = "https://ftp.cpc.ncep.noaa.gov/wd51yf/global_daily/GeoTIFF/w.{d}.tif"
CLIM_YEARS = range(2015, 2025)


def _idx():
    """Row / column indices of the four CPC cells around each of our cell centres (CPC: row r centre lat 90.25 - 0.5 r,
    column c centre lon -0.25 + 0.5 c, lon 0-360 east)."""
    lat = grid.LAT2D
    lon = np.mod(grid.LON2D, 360.0)
    rows = [np.rint((90.25 - (lat + dy)) / 0.5).astype(int) for dy in (0.25, -0.25)]
    cols = [np.rint(((lon + dx) + 0.25) / 0.5).astype(int) for dx in (0.25, -0.25)]
    return [(r, c) for r in rows for c in cols]


IDX = None


def cells(a):
    global IDX
    if IDX is None:
        IDX = _idx()
    a = np.where(a > -1e6, a.astype(np.float64), np.nan)
    v = np.array([a[r, c] for r, c in IDX])
    return np.where(np.isfinite(v).all(0), v.mean(0), np.nan).astype(np.float32)


def _read(buf):
    import tifffile
    t = tifffile.TiffFile(io.BytesIO(buf))
    p = t.pages[0]
    sc, tp = p.tags["ModelPixelScaleTag"].value, p.tags["ModelTiepointTag"].value
    assert tuple(sc[:2]) == (0.5, 0.5) and tuple(tp[3:5]) == (-0.5, 90.5) and p.shape == (302, 722), (sc, tp, p.shape)
    return p.asarray()


def build():
    dates, W, src = [], [], []
    for y in list(CLIM_YEARS) + [2025]:
        with tarfile.open(RAW / "clim" / f"w.{y}.tif.tar.gz", "r:gz") as tf:
            for m in tf.getmembers():
                if not (m.isfile() and m.name.startswith("w.") and m.name.endswith(".tif")):
                    continue
                d = int(m.name[2:10])
                dates.append(d)
                W.append(cells(_read(tf.extractfile(m).read())))
                src.append(0)
        print(f"cpc {y}: done", flush=True)
    for f in sorted((RAW / "daily2026").glob("w.2026*.tif")):
        dates.append(int(f.name[2:10]))
        W.append(cells(_read(f.read_bytes())))
        src.append(1)
    o = np.argsort(dates)
    dates, W, src = np.array(dates)[o], np.array(W)[o], np.array(src)[o]
    assert len(np.unique(dates)) == len(dates)
    np.savez_compressed(OUT, dates=dates, W=W, src=src)
    L = grid.land_mask()
    print(f"cpc: {len(dates)} days {dates[0]}-{dates[-1]}; land cells finite on last day {np.isfinite(W[-1][L]).mean():.0%}", flush=True)


def clim():
    z = np.load(OUT)
    y = z["dates"] // 10000
    k = (y >= CLIM_YEARS[0]) & (y <= CLIM_YEARS[-1])
    np.savez_compressed(CLIM, dates=z["dates"][k], W=z["W"][k])
    print(f"cpc clim: {int(k.sum())} days -> {CLIM} ({CLIM.stat().st_size / 1e6:.0f} MB)", flush=True)


class Pct:
    def __init__(self, path=OUT):
        z = np.load(path)
        self.dates, self.W = z["dates"], z["W"]
        self.pos = {int(d): i for i, d in enumerate(self.dates)}
        doy = np.array([dt.date(d // 10000, d // 100 % 100, d % 100).timetuple().tm_yday for d in self.dates])
        self.doy = doy
        self.clim = (self.dates // 10000 >= CLIM_YEARS[0]) & (self.dates // 10000 <= CLIM_YEARS[-1])

    def grid(self, init, value=None):
        """value: the init - 2 day cell grid from elsewhere (the live file); default the stored day."""
        d = dt.date(init // 10000, init // 100 % 100, init % 100) - dt.timedelta(days=2)
        if value is None:
            k = self.pos.get(int(f"{d:%Y%m%d}"))
            if k is None:
                return None
            v = self.W[k]
        else:
            v = value
        dd = np.abs(self.doy - d.timetuple().tm_yday)
        dd = np.minimum(dd, 365 - dd)
        sel = self.clim & (dd <= 15)
        Cl = self.W[sel]
        ok = np.isfinite(Cl).sum(0) >= 0.8 * sel.sum()
        with np.errstate(invalid="ignore"):
            p = 100.0 * (Cl <= v).sum(0) / np.maximum(np.isfinite(Cl).sum(0), 1)
        return np.where(ok & np.isfinite(v), p, np.nan)


def fetch(init):
    """The init - 2 day CPC file into data/raw/cpc_soil/live (fetched each run; not kept in the state bundle); path or None."""
    import requests
    d = dt.date(init // 10000, init // 100 % 100, init % 100) - dt.timedelta(days=2)
    LIVE.mkdir(parents=True, exist_ok=True)
    f = LIVE / f"w.{d:%Y%m%d}.tif"
    if f.exists() and f.stat().st_size > 0:
        return f
    for _ in range(3):
        try:
            r = requests.get(URL.format(d=f"{d:%Y%m%d}"), timeout=60)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                f.write_bytes(r.content)
                return f
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
    return None


def live_grid(init):
    """(percentile grid 0-100 with NaN, status) for the live run: live file vs the static 2015-2024 climatology."""
    f = fetch(init)
    if f is None:
        return None, "missing (CPC file unavailable; filled .5, c_missing 1)"
    return Pct(CLIM).grid(init, cells(_read(f.read_bytes()))), f"ok ({f.name})"


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:] == ["clim"]:
        clim()
