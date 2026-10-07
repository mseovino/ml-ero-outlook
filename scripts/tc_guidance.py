"""Compare tropical-cyclone guidance in an ATCF a-deck: NHC official vs GEFS members vs other aids.

For one cycle: landfall time/place (first forecast position over US land), forward speed, peak/landfall intensity.
    python -m scripts.tc_guidance data/raw/atcf/aal092026.dat.gz 2026100712
"""
import gzip
import sys

import numpy as np
import pandas as pd
from shapely import contains_xy
from shapely.ops import unary_union

GEFS = {f"AP{i:02d}" for i in range(1, 31)} | {"AC00"}
SHOW = ["OFCL", "AEMN", "AVNO", "HFSA", "HFSB", "HWRF", "HMON", "UKX", "UKX2", "CMC", "TVCN", "HCCA"]


def parse(path, cycle):
    rows = []
    for line in gzip.open(path, "rt"):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 9 or p[2] != cycle or not p[6] or not p[7]:
            continue
        lat = int(p[6][:-1]) / 10 * (1 if p[6][-1] == "N" else -1)
        lon = int(p[7][:-1]) / 10 * (-1 if p[7][-1] == "W" else 1)
        vmax = int(p[8]) if p[8] else np.nan
        mslp = int(p[9]) if len(p) > 9 and p[9] and p[9] != "0" else np.nan
        rows.append(dict(aid=p[4], tau=int(p[5]), lat=lat, lon=lon, vmax=vmax, mslp=mslp))
    return pd.DataFrame(rows).drop_duplicates(["aid", "tau"]).sort_values(["aid", "tau"])


def us_land():
    import cartopy.io.shapereader as shp
    fn = shp.natural_earth("50m", "cultural", "admin_1_states_provinces_lakes")
    return unary_union([r.geometry for r in shp.Reader(fn).records()
                        if r.attributes["admin"] == "United States of America"])


def summarize(g, land, cycle_hour):
    g = g[g.tau <= 120].sort_values("tau")
    if len(g) < 3:
        return None
    on = contains_xy(land, g.lon.values, g.lat.values)
    lf = None
    if on.any():
        k = int(np.argmax(on))
        if k > 0:  # interpolate between last water and first land point
            lf = g.iloc[k]
            prev = g.iloc[k - 1]
            lf_tau = (prev.tau + lf.tau) / 2
            lf_lat, lf_lon = (prev.lat + lf.lat) / 2, (prev.lon + lf.lon) / 2
            lf_v = prev.vmax
        else:
            lf_tau, lf_lat, lf_lon, lf_v = g.iloc[0].tau, g.iloc[0].lat, g.iloc[0].lon, g.iloc[0].vmax
    seg = g[(g.tau >= 12) & (g.tau <= 60)]
    if len(seg) >= 2:
        dy = np.diff(seg.lat.values) * 60
        dx = np.diff(seg.lon.values) * 60 * np.cos(np.radians(seg.lat.values[:-1]))
        speed = np.hypot(dx, dy).sum() / (seg.tau.values[-1] - seg.tau.values[0])  # kt
    else:
        speed = np.nan
    out = dict(speed_kt=speed, vmax_peak=g.vmax.max(), vmax_48=g.set_index("tau").vmax.get(48, np.nan))
    if lf is not None:
        out.update(landfall_tau=lf_tau, landfall_utc=f"+{lf_tau:.0f}h", landfall_lat=lf_lat, landfall_lon=lf_lon,
                   landfall_vmax=lf_v)
    else:
        out.update(landfall_tau=np.nan)
    return out


def main():
    path, cycle = sys.argv[1], sys.argv[2]
    df = parse(path, cycle)
    land = us_land()
    res = {aid: summarize(g, land, int(cycle[-2:])) for aid, g in df.groupby("aid")}
    res = {k: v for k, v in res.items() if v}
    tab = pd.DataFrame(res).T
    cols = ["landfall_tau", "landfall_lat", "landfall_lon", "landfall_vmax", "speed_kt", "vmax_48", "vmax_peak"]
    tab = tab.reindex(columns=cols).apply(pd.to_numeric, errors="coerce")
    print(f"cycle {cycle}: landfall tau (h after cycle), position, intensity (kt), mean forward speed tau 12-60 (kt)\n")
    print(tab.loc[[a for a in SHOW if a in tab.index]].round(1).to_string())
    m = tab.loc[[a for a in tab.index if a in GEFS]]
    print(f"\nGEFS members ({len(m)}): landfall in 120h: {m.landfall_tau.notna().sum()}")
    print(m.describe().loc[["mean", "min", "25%", "50%", "75%", "max"]].round(1).to_string())
    o = tab.loc["OFCL"]
    if np.isfinite(o.landfall_tau):
        lt = m.landfall_tau.dropna()
        print(f"\nOFCL landfall +{o.landfall_tau:.0f}h at {o.landfall_lat:.1f}N {abs(o.landfall_lon):.1f}W, {o.landfall_vmax:.0f} kt")
        print(f"GEFS members landfalling earlier than OFCL: {(lt < o.landfall_tau - 3).sum()}, within +-3h: "
              f"{(abs(lt - o.landfall_tau) <= 3).sum()}, later: {(lt > o.landfall_tau + 3).sum()}, none in 120h: "
              f"{m.landfall_tau.isna().sum()}")
        print(f"GEFS members weaker than OFCL at landfall by >10 kt: {(m.landfall_vmax < o.landfall_vmax - 10).sum()} of "
              f"{m.landfall_vmax.notna().sum()}")
        d = np.hypot((m.landfall_lat - o.landfall_lat) * 60,
                     (m.landfall_lon - o.landfall_lon) * 60 * np.cos(np.radians(o.landfall_lat)))
        print(f"GEFS landfall distance from OFCL (n mi): median {d.median():.0f}, "
              f"east of OFCL: {(m.landfall_lon > o.landfall_lon + 0.5).sum()}, west: {(m.landfall_lon < o.landfall_lon - 0.5).sum()}")


if __name__ == "__main__":
    main()
