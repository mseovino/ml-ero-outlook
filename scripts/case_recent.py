"""Recent-case review: ML Day 1-3 from one 00Z GEFS cycle vs WPC's 08Z EROs, with observed flash flooding overlaid.

Observations: flash flood LSRs from IEM (Storm Data isn't published yet for recent dates) and MRMS FLASH
ARI/FFG exceedance boxes (same threshold the training labels use).

    python -m scripts.case_recent 2026-09-28
"""
import datetime as dt
import io
import sys
import zipfile

import numpy as np
import pandas as pd
import requests
import shapefile
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from ero import config as C, dataset, features, gefs, grid, model, mrms, plot, wpc

init = dt.datetime.combine(dt.date.fromisoformat(sys.argv[1]), dt.time(0))


def wpc_issued(init):
    """{day: category grid} for the 08Z issuance on the init date."""
    nxt = init + dt.timedelta(days=1)
    resp = requests.get(wpc.IEM, params=dict(year1=init.year, month1=init.month, day1=init.day, hour1=0, minute1=0,
                                             year2=nxt.year, month2=nxt.month, day2=nxt.day, hour2=0, minute2=0,
                                             type="E", d=[1, 2, 3], geom="geom_layers"), timeout=300)
    out = {d: np.zeros((grid.NY, grid.NX), np.uint8) for d in C.LEAD_DAYS}
    try:
        z = zipfile.ZipFile(io.BytesIO(resp.content))
    except zipfile.BadZipFile:
        return None
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    reader = shapefile.Reader(shp=z.open(stem + ".shp"), dbf=z.open(stem + ".dbf"), shx=z.open(stem + ".shx"))
    for sr in reader.iterShapeRecords():
        rec = sr.record
        if rec["CYCLE"] == C.WPC_CYCLE and rec["THRESHOLD"] in C.ERO_LEVELS and rec["DAY"] in out:
            g = out[rec["DAY"]]
            inside = contains_xy(make_valid(shape(sr.shape.__geo_interface__)), grid.LON2D, grid.LAT2D)
            g[inside] = np.maximum(g[inside], C.ERO_LEVELS[rec["THRESHOLD"]])
    return out


def flash_flood_lsrs(valid):
    sts = dt.datetime.combine(valid, dt.time(12))
    ets = sts + dt.timedelta(days=1)
    gj = requests.get("https://mesonet.agron.iastate.edu/geojson/lsr.geojson",
                      params=dict(sts=f"{sts:%Y-%m-%dT%H:%MZ}", ets=f"{ets:%Y-%m-%dT%H:%MZ}"), timeout=120).json()
    rows = [f["properties"] for f in gj["features"] if f["properties"].get("typetext") == "FLASH FLOOD"]
    return pd.DataFrame(rows, columns=["lat", "lon"]) if not rows else pd.DataFrame(rows)[["lat", "lon"]]


gefs.download_cycle(init)
gefs.download_extras(init)
mrms.process_antecedent(init.date())
c = gefs.load_cycle(init)
ante = mrms.load_antecedent(init.date())
clim = dataset.load_clim()
bst, feats = model.load()
wpc_cats = wpc_issued(init)
land = grid.land_mask()

for day in C.LEAD_DAYS:
    valid = init.date() + dt.timedelta(days=day - 1)
    F = features.day_features(c, day, valid, clim, ante)
    X = np.column_stack([F[f].ravel() for f in feats])
    prob = plot.smooth_prob(bst.predict(X).reshape(grid.NY, grid.NX))

    mrms.process_day(valid)
    boxes = mrms.load_day_boxes(valid) or {}
    blat = np.concatenate([b[0] for b in boxes.values()]) if boxes else np.array([])
    blon = np.concatenate([b[1] for b in boxes.values()]) if boxes else np.array([])
    lsr = flash_flood_lsrs(valid)

    # quick score against the same observation definition the model was trained on
    obs = grid.points_within(np.r_[blat, lsr.lat.values], np.r_[blon, lsr.lon.values])
    y = obs[land].astype(float)
    p = prob[land]
    line = f"Day {day} valid {valid}: obs coverage {100 * y.mean():.1f}% of land, {len(lsr)} FF LSRs | ML BS {np.mean((p - y) ** 2):.4f}"
    wc = None if wpc_cats is None else wpc_cats[day]
    if wc is not None:
        wp = np.array([0.02, 0.10, 0.27, 0.55, 0.80])[wc[land]]
        line += f" | WPC BS {np.mean((wp - y) ** 2):.4f}"
    print(line)

    title = (f"Day {day}: 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d %Y}"
             f"   (GEFS {init:%Y%m%d} 00Z)")
    print("  " + str(plot.ero_map(prob, title, C.OUTPUT / f"recent_{init:%Y%m%d}_day{day}.png",
                                  reports=lsr, wpc_cat=wc, obs_boxes=(blat, blon))))
