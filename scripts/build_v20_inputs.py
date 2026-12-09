"""v2.0 Stage B inputs (VALIDATION.md section 25) for each 00Z init 2025-07-02 .. 2026-10-10 and Days 1-3.

Per 0.5-deg cell, saved as data/processed/v20_inputs/<init>.npz with keys "<day>_<name>":
  all days : ffg1/ffg3/ffg6 (mm, init-day 00Z mosaic); aifs_tot (mm, Day window), aifs_pk6 (mm/6 h);
             r_aifs_pk6 = aifs_pk6 / ffg6; r_ag_pk6 = AIGEFS mean peak 6-h (v14 inputs) / ffg6
  Day 1    : p_hrrr (Stage A forward probability), p_hrrr_n5 (5x5 max); hrrr_tot, hrrr_pk1, hrrr_pk3 (TLE mean of runs);
             r_hrrr_pk1 = hrrr_pk1 / ffg1, r_hrrr_pk3 = hrrr_pk3 / ffg3, r_hrrr_tot = hrrr_tot / ffg6
Missing sources give NaN (handled with indicators at fit time).
    python -m scripts.build_v20_inputs
"""
import datetime as dt
import os

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, ffg, grid

TAG = os.environ.get("V2A_TAG", "")  # "2run" = 18Z D-1 + 00Z HRRR only (VALIDATION.md section 26)
SFX = f"_{TAG}" if TAG else ""
HOURS = ("18", "00") if TAG == "2run" else ("18", "00", "06")
OUT = C.PROCESSED / f"v20_inputs{SFX}"
OUT.mkdir(parents=True, exist_ok=True)
AIFS = C.PROCESSED / "aifs_single"
WIN = {1: (18, 24, 30, 36), 2: (42, 48, 54, 60), 3: (66, 72, 78, 84)}
_IDX = {}


def aifs_to_grid(a, lat, lon):
    key = (len(lat), len(lon), float(lat[0]), float(lon[0]))
    if key not in _IDX:
        iy = np.rint((grid.LATS[0] - lat) / C.RES).astype(int)
        ix = np.rint((lon - grid.LONS[0]) / C.RES).astype(int)
        _IDX[key] = (iy, ix)
    iy, ix = _IDX[key]
    oky, okx = (iy >= 0) & (iy < grid.NY), (ix >= 0) & (ix < grid.NX)
    s = np.zeros((grid.NY, grid.NX)); c = np.zeros((grid.NY, grid.NX))
    sub = a[np.ix_(oky, okx)]
    yy, xx = np.meshgrid(iy[oky], ix[okx], indexing="ij")
    np.add.at(s, (yy, xx), np.nan_to_num(sub))
    np.add.at(c, (yy, xx), np.isfinite(sub))
    return np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)


def hrrr_grids(d, hrrr_dir=None, hours=None):
    p = (hrrr_dir or C.PROCESSED / "hrrr") / f"hrrr_d1_{d:%Y%m%d}.npz"
    hours = hours or HOURS
    if not p.exists():
        return None
    z = np.load(p)
    runs = sorted({k[:10] for k in z.files if k.endswith("_mean") and k[8:10] in hours
                   and not np.isnan(z[k].astype(np.float32)).all(axis=(1, 2)).any()})  # skip runs with a wholly missing hour
    if not runs:   # every run has a wholly missing hour: treat as missing (not 0-D NaN scalars)
        return None
    tot, pk1, pk3 = [], [], []
    for r in runs:
        m = np.nan_to_num(z[r + "_mean"].astype(np.float32))
        x = np.nan_to_num(z[r + "_max"].astype(np.float32))
        tot.append(m.sum(0)); pk1.append(x.max(0))
        c = np.cumsum(np.concatenate([np.zeros((1,) + m.shape[1:], np.float32), m]), 0)
        pk3.append((c[3:] - c[:-3]).max(0))
    return np.mean(tot, 0), np.mean(pk1, 0), np.mean(pk3, 0)


def one(init, out_dir=None, hrrr_dir=None, v2a_dir=None, v14_dir=None, hours=None):
    s = f"{init:%Y%m%d}"
    out = {}
    f = ffg.load(init)
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    f1, f3, f6 = (f[k] if f is not None else nan for k in ("ffg1", "ffg3", "ffg6"))
    ap = AIFS / f"aifs_{s}.npz"
    az = np.load(ap) if ap.exists() else None
    v14p = (v14_dir or C.PROCESSED / "v14_inputs") / f"{s}.npz"
    v14 = np.load(v14p) if v14p.exists() else None
    for day in (1, 2, 3):
        F = {"ffg1": f1, "ffg3": f3, "ffg6": f6}
        if az is not None:
            lead = list(az["lead_h"])
            tp = az["tp6"].astype(np.float32)
            g = [aifs_to_grid(tp[lead.index(h)], az["lat"], az["lon"]) for h in WIN[day]]
            F["aifs_tot"], F["aifs_pk6"] = np.sum(g, 0), np.max(g, 0)
        else:
            F["aifs_tot"] = F["aifs_pk6"] = nan
        F["r_aifs_pk6"] = F["aifs_pk6"] / f6
        F["r_ag_pk6"] = (v14[f"{day}_ag_peak6"] * 25.4 / f6) if v14 is not None else nan
        if day == 1:
            pp = (v2a_dir or C.PROCESSED / f"v2a{SFX}") / f"p_{s}.npz"
            ph = np.load(pp)["p"] if pp.exists() else nan
            F["p_hrrr"] = ph
            F["p_hrrr_n5"] = ndi.maximum_filter(np.nan_to_num(ph), 5, mode="nearest") if pp.exists() else nan
            h = hrrr_grids(init.date() if hasattr(init, "date") else init, hrrr_dir, hours)
            if h is not None:
                F["hrrr_tot"], F["hrrr_pk1"], F["hrrr_pk3"] = h
            else:
                F["hrrr_tot"] = F["hrrr_pk1"] = F["hrrr_pk3"] = nan
            F["r_hrrr_pk1"], F["r_hrrr_pk3"], F["r_hrrr_tot"] = F["hrrr_pk1"] / f1, F["hrrr_pk3"] / f3, F["hrrr_tot"] / f6
        for k, v in F.items():
            out[f"{day}_{k}"] = np.asarray(v, np.float32)
    od = out_dir or OUT
    od.mkdir(parents=True, exist_ok=True)
    part = od / f"{s}.partial.npz"
    np.savez_compressed(part, **out)
    part.replace(od / f"{s}.npz")


def main(a=dt.date(2025, 7, 2), b=dt.date(2026, 10, 10)):
    n = 0
    for k in range((b - a).days + 1):
        d = a + dt.timedelta(days=k)
        one(dt.datetime(d.year, d.month, d.day))
        n += 1
        if n % 100 == 0:
            print(f"  {n} inits", flush=True)
    print(f"== v20 inputs: {n} inits", flush=True)


if __name__ == "__main__":
    main()
