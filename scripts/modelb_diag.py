"""Model B diagnostic: what separates WPC's HIGH days from MDT days, and days with significant flash-flood impacts?

For each Day 1 08Z WPC outlook with MDT+ (2021-2025), inside the MDT+ area (land cells):
  - observed Stage IV: max 24-h and 6-h amounts (cell max), and the same as a ratio to the Atlas 14 100-yr amount;
    share of cells whose cell-max exceeds the 100-yr amount (24 h or 6 h)
  - Storm Events flash floods that day (12Z-12Z) within 40 km of the area: count, deaths+injuries, damage >= $1M
Then compares HIGH vs MDT-only days, and "significant" (>= 1 death/injury or >= $1M damage) vs not.
    python -m scripts.modelb_diag
"""
import datetime as dt
import glob

import numpy as np
import pandas as pd

from ero import atlas14, config as C, features3, grid, stage4

L = grid.land_mask()


def damage(s):
    if not isinstance(s, str) or not s:
        return 0.0
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(s[-1].upper(), 1.0)
    try:
        return float(s[:-1] if s[-1].isalpha() else s) * mult
    except ValueError:
        return 0.0


def storm_events():
    parts = []
    for f in sorted(glob.glob(str(C.RAW / "StormEvents_details-ftp_v1.0_d202[1-5]_*.csv.gz"))):
        d = pd.read_csv(f, usecols=["EVENT_TYPE", "BEGIN_DATE_TIME", "CZ_TIMEZONE", "DAMAGE_PROPERTY", "DEATHS_DIRECT",
                                    "INJURIES_DIRECT", "BEGIN_LAT", "BEGIN_LON"], low_memory=False)
        parts.append(d[d.EVENT_TYPE == "Flash Flood"])
    d = pd.concat(parts, ignore_index=True).dropna(subset=["BEGIN_LAT", "BEGIN_LON"])
    t = pd.to_datetime(d.BEGIN_DATE_TIME, format="%d-%b-%y %H:%M:%S")
    off = d.CZ_TIMEZONE.str.extract(r"(-?\d+)$")[0].astype(float)
    utc = t - pd.to_timedelta(off, unit="h")
    d["valid"] = (utc - pd.Timedelta(hours=12)).dt.strftime("%Y%m%d").astype(int)  # ERO day (12Z-12Z) start date
    d["harm"] = d.DEATHS_DIRECT.fillna(0) + d.INJURIES_DIRECT.fillna(0)
    d["dmg"] = d.DAMAGE_PROPERTY.map(damage)
    return d


def main():
    a14 = atlas14.load()
    z = np.load(C.PROCESSED / "wpc_ero.npz")
    se = storm_events()
    rows = []
    for v, day, cat in zip(z["valid"], z["day"], z["cat"]):
        if day != 1 or v > 20251231 or (cat[L] >= 3).sum() == 0:
            continue
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        x = stage4.load_day(d)
        if x is None:
            continue
        q24 = features3._to_grid(x[0].astype(np.float32))[1]  # cell max
        q6 = features3._to_grid(x[1].astype(np.float32))[1]
        A = L & (cat >= 3)
        r24, r6 = q24 / a14["ari100_24h"], q6 / a14["ari100_6h"]
        e = se[se.valid == v]
        near = grid.points_within(e.BEGIN_LAT.values, e.BEGIN_LON.values) if len(e) else np.zeros(L.shape, bool)
        inA = np.zeros(len(e), bool)
        if len(e):
            iy = np.clip(np.rint((grid.LATS[0] - e.BEGIN_LAT.values) / C.RES).astype(int), 0, grid.NY - 1)
            ix = np.clip(np.rint((e.BEGIN_LON.values - grid.LONS[0]) / C.RES).astype(int), 0, grid.NX - 1)
            Ab = grid.points_within(grid.LAT2D[A], grid.LON2D[A]) if A.any() else np.zeros(L.shape, bool)
            inA = Ab[iy, ix]
        ee = e[inA]
        rows.append(dict(valid=v, high=bool((cat[L] >= 4).any()), cells=int(A.sum()),
                         max24_in=float(np.nanmax(q24[A]) / 25.4), max6_in=float(np.nanmax(q6[A]) / 25.4),
                         maxratio24=float(np.nanmax(r24[A])), maxratio6=float(np.nanmax(r6[A])),
                         frac100=float(np.nanmean((r24[A] >= 1) | (r6[A] >= 1))),
                         ff_reports=len(ee), harm=float(ee.harm.sum()), dmg_m=float(ee.dmg.sum() / 1e6)))
    df = pd.DataFrame(rows)
    df["significant"] = (df.harm >= 1) | (df.dmg_m >= 1)
    df.to_csv(C.OUTPUT / "modelb_diag.csv", index=False)
    cols = ["cells", "max24_in", "max6_in", "maxratio24", "maxratio6", "frac100", "ff_reports", "harm", "dmg_m"]
    print(f"{len(df)} Day-1 MDT+ days 2021-2025 ({int(df.high.sum())} with HIGH); significant impacts on "
          f"{int(df.significant.sum())}")
    print("\nmedians, HIGH days vs MDT-only days:")
    print(df.groupby("high")[cols].median().round(2).to_string())
    print("\nmedians, significant-impact days vs not:")
    print(df.groupby("significant")[cols].median().round(2).to_string())
    print("\nshare of days significant, by observed 100-yr exceedance (any cell >= 100-yr in the MDT+ area):")
    df["hit100"] = (df.maxratio24 >= 1) | (df.maxratio6 >= 1)
    print(df.groupby(["high", "hit100"]).significant.agg(["mean", "size"]).round(2).to_string())


if __name__ == "__main__":
    main()
