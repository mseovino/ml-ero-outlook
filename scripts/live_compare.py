"""Side-by-side maps of an archived live blend forecast and WPC's latest posted EROs (when valid periods match).

    python -m scripts.live_compare YYYYMMDD
"""
import datetime as dt
import json
import sys

import numpy as np
import requests
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from ero import config as C, grid, plot

WPC_GEOJSON = "https://www.wpc.ncep.noaa.gov/exper/eromap/geojson/Day{day}_Latest.geojson"
LEVEL_OF = {"Marginal": 1, "Slight": 2, "Moderate": 3, "High": 4}


def wpc_latest(day, valid):
    try:
        gj = requests.get(WPC_GEOJSON.format(day=day), timeout=60).json()
    except Exception:
        return None, "WPC unavailable"
    cat = np.zeros((grid.NY, grid.NX), np.uint8)
    issued = "no risk areas"
    for f in gj.get("features", []):
        p = f["properties"]
        if not p.get("START_TIME", "").startswith(valid.strftime("%Y-%m-%d")):
            return None, f"WPC's posted Day {day} is for {p.get('VALID_TIME')}"
        issued = p.get("ISSUE_TIME")
        lvl = next((v for k, v in LEVEL_OF.items() if p.get("OUTLOOK", "").startswith(k)), 0)
        inside = contains_xy(make_valid(shape(f["geometry"])), grid.LON2D, grid.LAT2D)
        cat[inside] = np.maximum(cat[inside], lvl)
    return cat, f"WPC issued {issued}Z"


def main():
    init = dt.datetime.strptime(sys.argv[1], "%Y%m%d").date()
    d = C.OUTPUT / "live" / sys.argv[1]
    meta = json.loads((d / "meta.json").read_text())
    for day in C.LEAD_DAYS:
        valid = init + dt.timedelta(days=day - 1)
        prob = np.load(d / f"day{day}.npz")["prob"]
        cat, note = wpc_latest(day, valid)
        title = (f"Day {day}: 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d}  "
                 f"(GEFS {init:%Y%m%d} 00Z, blend)  [{note}]")
        out = C.OUTPUT / f"live_compare_{init:%Y%m%d}_day{day}.png"
        plot.ero_map(prob, title, out, wpc_cat=cat, wpc_label="WPC latest posted")
        print(out, "| max ML prob %.2f" % prob[grid.land_mask()].max(), "|", note)
    print("archived", meta["created_utc"])


if __name__ == "__main__":
    main()
