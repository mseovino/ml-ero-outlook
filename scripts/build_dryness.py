"""Section 40 input D (dryness): 30- and 60-day observed Stage IV rainfall vs normal, per 0.5-deg cell.

1. daily cell means of Stage IV 24-h totals (ERO days 12Z-12Z, data/processed/stage4/st4_<d>.npz, 2002-07-01 onward)
   -> data/processed/st4_cell_daily.npz (dates, q [ndays, NY*NX] float32, NaN = missing day/cell)
2. per init (00Z): sums over the 30 / 60 ERO days ending 12Z on init - 1 (last day = init - 2), rescaled for missing
   days (missing if < 80% present); normal = mean of the same sums for windows ending within +-15 days of that
   day-of-year over 2002-2024 -> d30 = log((s30 + 5) / (n30 + 5)), d60 likewise, d_missing.
   data/processed/dryness/<init>.npz (grids NY x NX). Live: dryness_for(init) uses the same code.
    python -m scripts.build_dryness [first_init last_init]
"""
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, grid, stage4

DAILY = C.PROCESSED / "st4_cell_daily.npz"
OUT = C.PROCESSED / "dryness"
WINDOWS = (30, 60)
CLIM_YEARS = (2002, 2024)
BACKFILL_DAYS = 75  # the 60-day window plus margin
_IDX = None


def _cell_index():
    global _IDX
    if _IDX is None:
        g = np.load(stage4.GEO_PATH)
        lat, lon = g["lat"].astype(np.float64), g["lon"].astype(np.float64)
        lon = np.where(lon > 180, lon - 360, lon)
        iy = np.rint((grid.LAT2D[0, 0] - lat) / C.RES).astype(int)
        ix = np.rint((lon - grid.LON2D[0, 0]) / C.RES).astype(int)
        ok = (iy >= 0) & (iy < grid.NY) & (ix >= 0) & (ix < grid.NX)
        _IDX = np.where(ok, iy * grid.NX + ix, -1).ravel()
    return _IDX


def _cell_mean(d):
    p = stage4.day_path(d)
    if not p.exists():
        return None
    with np.load(p) as z:
        q = z["q24"].astype(np.float32).ravel()
    idx = _cell_index()
    ok = (idx >= 0) & np.isfinite(q) & (q >= 0) & (q < 2000)
    n = np.bincount(idx[ok], minlength=grid.NY * grid.NX)
    s = np.bincount(idx[ok], weights=q[ok], minlength=grid.NY * grid.NX)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan).astype(np.float32)


def build_daily(end=None):
    d0 = dt.date(2002, 7, 1)
    end = end or dt.date.today()
    dates = [d0 + dt.timedelta(days=k) for k in range((end - d0).days + 1)]
    have = {}
    if DAILY.exists():
        z = np.load(DAILY)
        q_all, dates_all = z["q"], z["dates"]  # read once (indexing z["q"] re-reads the whole array every time)
        have = {int(v): q_all[i] for i, v in enumerate(dates_all)}
    todo = [d for d in dates if int(f"{d:%Y%m%d}") not in have]
    # Backfill (2026-11-29): the cloud keeps Stage IV day files for only 6 days, so a day missing from the archive
    # (no dryness call while its file was on disk: 10/23-11/18 were lost) is downloaded again here. Only complete
    # days (ending 12Z on end - 1 or earlier) within BACKFILL_DAYS, so old genuinely missing days are not retried.
    for d in todo:
        if end - dt.timedelta(days=BACKFILL_DAYS) <= d <= end - dt.timedelta(days=2) and not stage4.day_path(d).exists():
            _, err = stage4.process_day(d)
            print(f"dryness backfill {d}: {err or 'downloaded'}", flush=True)
    with ProcessPoolExecutor(8) as ex:
        for d, q in zip(todo, ex.map(_cell_mean, todo, chunksize=32)):
            if q is not None:
                have[int(f"{d:%Y%m%d}")] = q
    keys = sorted(have)
    np.savez_compressed(DAILY, dates=np.array(keys), q=np.stack([have[k] for k in keys]))
    print(f"{DAILY}: {len(keys)} days ({keys[0]}..{keys[-1]})", flush=True)


class Dryness:
    """Rolling sums and day-of-year normals from the daily cell file (loaded once)."""

    def __init__(self):
        z = np.load(DAILY)
        qz = z["q"]  # read once
        d = [dt.datetime.strptime(str(v), "%Y%m%d").date() for v in z["dates"]]
        self.d0 = d[0]
        n = (d[-1] - d[0]).days + 1
        q = np.full((n, qz.shape[1]), np.nan, np.float32)
        q[[(day - self.d0).days for day in d]] = qz
        self.q = q
        self.sum, self.cnt = {}, {}
        ok = np.isfinite(q)
        cs = np.vstack([np.zeros((1, q.shape[1])), np.cumsum(np.where(ok, q, 0), 0)])
        cc = np.vstack([np.zeros((1, q.shape[1])), np.cumsum(ok, 0)])
        for w in WINDOWS:
            s = np.full(q.shape, np.nan, np.float32)
            c = np.zeros(q.shape, np.float32)
            s[w - 1:] = cs[w:] - cs[:-w]
            c[w - 1:] = cc[w:] - cc[:-w]
            with np.errstate(invalid="ignore", divide="ignore"):
                s = np.where(c >= 0.8 * w, s * w / np.maximum(c, 1), np.nan)
            self.sum[w] = s.astype(np.float32)
        days = np.array([self.d0 + dt.timedelta(days=k) for k in range(n)])
        doy = np.array([x.timetuple().tm_yday for x in days])
        yrs = np.array([x.year for x in days])
        self.normal = {}
        clim = (yrs >= CLIM_YEARS[0]) & (yrs <= CLIM_YEARS[1])
        for w in WINDOWS:
            # mean by day of year over the climate years, then a +-15-day circular running mean of the daily sums and
            # counts (equivalent to pooling all windows ending within +-15 days of that day of year)
            s = np.zeros((366, q.shape[1])); c = np.zeros((366, q.shape[1]))
            v = self.sum[w][clim]
            ok = np.isfinite(v)
            np.add.at(s, doy[clim] - 1, np.where(ok, v, 0))
            np.add.at(c, doy[clim] - 1, ok)
            S = sum(np.roll(s, k, axis=0) for k in range(-15, 16))
            N = sum(np.roll(c, k, axis=0) for k in range(-15, 16))
            nm = np.full((367, q.shape[1]), np.nan, np.float32)
            with np.errstate(invalid="ignore", divide="ignore"):
                nm[1:] = np.where(N > 0, S / N, np.nan)
            self.normal[w] = nm

    def grids(self, init):
        """(d30, d60, missing) grids for a 00Z init; last day = init - 2 (ends 12Z on init - 1)."""
        last = init.date() - dt.timedelta(days=2) if isinstance(init, dt.datetime) else init - dt.timedelta(days=2)
        k = (last - self.d0).days
        out = {}
        miss = np.zeros(grid.NY * grid.NX, bool)
        for w in WINDOWS:
            if k < 0 or k >= len(self.q):
                s = np.full(grid.NY * grid.NX, np.nan)
            else:
                s = self.sum[w][k]
            nm = self.normal[w][last.timetuple().tm_yday]
            v = np.log((s + 5.0) / (nm + 5.0))
            miss |= ~np.isfinite(v)
            out[f"d{w}"] = np.nan_to_num(v, nan=0.0).reshape(grid.NY, grid.NX).astype(np.float32)
        out["d_missing"] = miss.reshape(grid.NY, grid.NX).astype(np.float32)
        return out


def dryness_for(init):
    """Live: refresh the daily file with any new Stage IV days, then the init's grids (cached in OUT)."""
    OUT.mkdir(exist_ok=True)
    p = OUT / f"{init:%Y%m%d}.npz"
    if p.exists():
        return dict(np.load(p))
    build_daily(init.date() if isinstance(init, dt.datetime) else init)
    g = Dryness().grids(init)
    if g["d_missing"][grid.land_mask()].mean() <= .5:   # else the newest Stage IV day is not there yet: a retry looks again
        np.savez_compressed(p, **g)
    return g


def main():
    a = sys.argv[1:]
    first = dt.datetime.strptime(a[0], "%Y%m%d") if a else dt.datetime(2025, 7, 2)
    last = dt.datetime.strptime(a[1], "%Y%m%d") if len(a) > 1 else dt.datetime(2026, 10, 15)
    build_daily(last.date())
    D = Dryness()
    OUT.mkdir(exist_ok=True)
    n = 0
    for k in range((last - first).days + 1):
        init = first + dt.timedelta(days=k)
        np.savez_compressed(OUT / f"{init:%Y%m%d}.npz", **D.grids(init))
        n += 1
    L = grid.land_mask()
    g = D.grids(dt.datetime(2026, 10, 13))
    print(f"{OUT}: {n} inits; 2026-10-13 d60 (land) p10/50/90 {np.percentile(g['d60'][L], [10, 50, 90]).round(2)}, "
          f"missing {g['d_missing'][L].mean():.1%}")


if __name__ == "__main__":
    main()
