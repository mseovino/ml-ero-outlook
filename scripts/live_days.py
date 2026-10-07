"""One-off: live Day 1-3 outlooks from the 00Z Oct 7 2026 GEFS with both interim models.

WPC's latest posted outlook is drawn alongside when its valid period matches the ML day.
"""
import datetime as dt
import json

import lightgbm as lgb
import numpy as np
import requests
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from ero import config as C, dataset, features, gefs, grid, mrms, plot

INIT = dt.datetime(2026, 10, 7)
WPC_GEOJSON = "https://www.wpc.ncep.noaa.gov/exper/eromap/geojson/Day{day}_Latest.geojson"
LEVEL_OF = {"Marginal": 1, "Slight": 2, "Moderate": 3, "High": 4}


def wpc_latest(day, valid):
    """WPC category grid from the latest posted GeoJSON, or None if it is for a different period."""
    try:
        gj = requests.get(WPC_GEOJSON.format(day=day), timeout=60).json()
    except Exception:
        return None, "unavailable"
    cat = np.zeros((grid.NY, grid.NX), np.uint8)
    issued = None
    for f in gj.get("features", []):
        p = f["properties"]
        if not p.get("START_TIME", "").startswith(valid.strftime("%Y-%m-%d")):
            return None, f"posted outlook is for {p.get('VALID_TIME')}"
        issued = p.get("ISSUE_TIME")
        level = next((v for k, v in LEVEL_OF.items() if p.get("OUTLOOK", "").startswith(k)), 0)
        inside = contains_xy(make_valid(shape(f["geometry"])), grid.LON2D, grid.LAT2D)
        cat[inside] = np.maximum(cat[inside], level)
    return cat, f"issued {issued}"


c = gefs.load_cycle(INIT)
ante = mrms.load_antecedent(INIT.date())
clim = dataset.load_clim()
feats = json.loads((C.MODELS / "features.json").read_text())
land = grid.land_mask()
models = {tag: lgb.Booster(model_file=str(C.MODELS / mf))
          for tag, mf in (("aggressive", "ero_lgbm_aggressive.txt"), ("calibrated", "ero_lgbm.txt"))}

for day in C.LEAD_DAYS:
    valid = INIT.date() + dt.timedelta(days=day - 1)
    F = features.day_features(c, day, valid, clim, ante)
    cat, note = wpc_latest(day, valid)
    print(f"Day {day} valid {valid}: WPC {note}")
    title = (f"Day {day}: 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d %Y}"
             f"   (GEFS {INIT:%Y%m%d} 00Z)")
    for tag, bst in models.items():
        fl = [f for f in feats if bst.num_feature() == len(feats) or f != "mflux850_ngrad"]  # aggressive model predates it
        X = np.column_stack([F[f].ravel() for f in fl])
        prob = plot.smooth_prob(bst.predict(X).reshape(grid.NY, grid.NX))
        cover = {k: round(100 * float((prob[land] >= v).mean()), 1) for k, v in C.ERO_THRESHOLDS.items()}
        print(f"  {tag}: max prob {prob[land].max():.2f}, % land {cover}")
        print("  " + str(plot.ero_map(prob, f"{title}  [{tag} interim model]",
                                      C.OUTPUT / f"live_{INIT:%Y%m%d}_day{day}_{tag}.png", wpc_cat=cat)))
