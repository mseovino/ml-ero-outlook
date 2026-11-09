"""Flash-flood observations -> gridded ERO-style labels.

A grid point is a "hit" for ERO day D (12Z D -> 12Z D+1) if a flash flood report from NCEI Storm Events
lies within 40 km (25 mi) of it during that window - the same neighborhood definition the ERO uses.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as C, grid

SE_DIR = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
import os
LABELS_PATH = Path(os.environ["ERO_LABELS_PATH"]) if os.environ.get("ERO_LABELS_PATH") else C.PROCESSED / "labels.npz"
REPORTS_PATH = C.PROCESSED / "flash_flood_reports.parquet"


SE_LOCAL = os.environ.get("ERO_SE_LOCAL") == "1"  # experiments: newest local file per year, no network
TZ_FALLBACK = os.environ.get("ERO_SE_TZ_FALLBACK") == "1"  # VALIDATION 104 B2; default off = as deployed
TZ_STD = {"EST": -5, "CST": -6, "MST": -7, "PST": -8, "AST": -4, "HST": -10, "SST": -11, "AKST": -9}


def download_storm_events(years):
    if SE_LOCAL:
        paths = []
        for y in years:
            names = sorted(C.RAW.glob(f"StormEvents_details-ftp_v1.0_d{y}_c*.csv.gz"))
            if names:
                paths.append(names[-1])
        return paths
    listing = requests.get(SE_DIR, timeout=60).text
    paths = []
    for y in years:
        names = sorted(set(re.findall(rf"StormEvents_details-ftp_v1\.0_d{y}_c\d+\.csv\.gz", listing)))
        if not names:
            print(f"Storm Events {y}: not available yet")
            continue
        path = C.RAW / names[-1]
        if not path.exists():
            print(f"downloading {names[-1]}")
            path.write_bytes(requests.get(SE_DIR + names[-1], timeout=300).content)
        paths.append(path)
    return paths


def load_reports(paths):
    """One row per report point (begin and end locations) per ERO valid date it touches."""
    cols = ["EVENT_TYPE", "BEGIN_DATE_TIME", "END_DATE_TIME", "CZ_TIMEZONE",
            "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON", "EVENT_ID"]
    df = pd.concat([pd.read_csv(p, usecols=cols, low_memory=False) for p in paths])
    df = df[df.EVENT_TYPE.isin(["Flash Flood", "Flood"])].copy()  # UFVS uses both Flood and Flash Flood LSRs

    # CZ_TIMEZONE looks like "CST-6": local = UTC + offset
    hours = df.CZ_TIMEZONE.str.extract(r"([+-]?\d+)$")[0].astype(float)
    if TZ_FALLBACK:  # before 2007 most rows carry a bare abbreviation ("CST"): no numeric suffix, the row was dropped
        fb = df.CZ_TIMEZONE.str.strip().str.upper().map(TZ_STD)
        n0 = int(hours.isna().sum())
        hours = hours.fillna(fb)
        print(f"  report timezone fallback: {n0 - int(hours.isna().sum())} rows recovered, {int(hours.isna().sum())} still "
              f"without an offset", flush=True)
    offset = pd.to_timedelta(hours, unit="h")
    fmt = "%d-%b-%y %H:%M:%S"
    t0 = pd.to_datetime(df.BEGIN_DATE_TIME, format=fmt) - offset
    t1 = pd.to_datetime(df.END_DATE_TIME, format=fmt) - offset
    d0 = (t0 - pd.Timedelta(hours=12)).dt.normalize()
    d1 = (t1 - pd.Timedelta(hours=12)).dt.normalize()
    d1 = d1.where((d1 - d0) <= pd.Timedelta(days=1), d0)  # cap long-duration events at 2 ERO days

    rows = []
    for lat_c, lon_c in (("BEGIN_LAT", "BEGIN_LON"), ("END_LAT", "END_LON")):
        for dd in (d0, d1):
            rows.append(pd.DataFrame({"event_id": df.EVENT_ID, "lat": df[lat_c], "lon": df[lon_c], "valid": dd}))
    out = pd.concat(rows).dropna().drop_duplicates()
    out = out[out.lat.between(C.LAT_MIN - 1, C.LAT_MAX + 1) & out.lon.between(C.LON_MIN - 1, C.LON_MAX + 1)]
    return out.reset_index(drop=True)


# Labels are stored as bit flags so each observation source can be analysed separately
REPORT, ARI, FFG = 1, 2, 4


def build_labels(years):
    from . import mrms

    paths = download_storm_events(years)
    covered = sorted(int(re.search(r"_d(\d{4})_", p.name).group(1)) for p in paths)
    rep = load_reports(paths)
    rep.to_parquet(REPORTS_PATH)

    dates = pd.date_range(f"{covered[0]}-01-01", f"{covered[-1]}-12-31", freq="D")
    dates = dates[dates.year.isin(covered)]
    lab = np.zeros((len(dates), grid.NY, grid.NX), dtype=np.uint8)
    has_mrms = np.zeros(len(dates), bool)
    by_date = {d: g for d, g in rep.groupby("valid")}
    for i, d in enumerate(dates):
        g = by_date.get(d)
        if g is not None:
            lab[i] |= grid.points_within(g.lat.values, g.lon.values) * np.uint8(REPORT)
        boxes = mrms.load_day_boxes(d.date())
        if boxes is not None:
            has_mrms[i] = True
            for name, bit in (("ari", ARI), ("ffg", FFG)):
                lab[i] |= grid.points_within(*boxes[name]) * np.uint8(bit)
    np.savez_compressed(LABELS_PATH, dates=dates.strftime("%Y%m%d").astype(int).values, labels=lab,
                        has_mrms=has_mrms)
    land = grid.land_mask()
    L = lab[has_mrms][:, land]
    print(f"labels: {len(dates)} days ({has_mrms.sum()} with MRMS), {rep.event_id.nunique()} flash flood events")
    print(f"  land hit rate on MRMS days: reports {(L & REPORT > 0).mean():.4f}, ARI>=5y {(L & ARI > 0).mean():.4f}, "
          f"QPE>=FFG {(L & FFG > 0).mean():.4f}, any {(L > 0).mean():.4f}")


def load_labels(require_mrms=True):
    """{YYYYMMDD: (NY, NX) 0/1 grid}: hit if a report, ARI exceedance or FFG exceedance lies within 40 km."""
    z = np.load(LABELS_PATH)
    keep = z["has_mrms"] if require_mrms else np.ones(len(z["dates"]), bool)
    return {d: (g > 0).astype(np.uint8) for d, g, k in zip(z["dates"].tolist(), z["labels"], keep) if k}
