"""Case maps from a scored prediction file: ML (smoothed) vs WPC, with UFVS observations overlaid.

    python -m scripts.case_maps <pred.parquet> <tag> YYYY-MM-DD[:day] ...
Never use this on sealed 2026 predictions before they are formally scored.
"""
import datetime as dt
import sys

import numpy as np
import pandas as pd

from ero import config as C, grid, plot, ufvs


def main():
    path, tag, cases = sys.argv[1], sys.argv[2], sys.argv[3:]
    df = pd.read_parquet(path)
    U = ufvs.load()
    for case in cases:
        date, _, day = case.partition(":")
        day = int(day or 1)
        valid = dt.date.fromisoformat(date)
        init = valid - dt.timedelta(days=day - 1)
        g = df[(df.init == int(init.strftime("%Y%m%d"))) & (df.day == day)]
        if g.empty:
            print(f"{case}: no predictions")
            continue
        prob = np.zeros((grid.NY, grid.NX))
        prob[g.iy, g.ix] = g.prob
        wcat = np.zeros((grid.NY, grid.NX))
        wcat[g.iy, g.ix] = g.wpc_cat.clip(lower=0)
        obs = U.get(int(valid.strftime("%Y%m%d")))
        boxes = (grid.LAT2D[obs], grid.LON2D[obs]) if obs is not None else None
        title = f"Day {day} valid 12Z {valid:%Y-%m-%d}  (GEFS {init:%Y%m%d} 00Z)" + ("" if obs is not None else "  [no UFVS in archive]")
        out = C.OUTPUT / f"case_{tag}_{valid:%Y%m%d}_day{day}.png"
        plot.ero_map(plot.smooth_prob(prob), title, out, wpc_cat=wcat, obs_boxes=boxes,
                     obs_label="UFVS observed (40-km)", obs_size=14)
        print(out)


if __name__ == "__main__":
    main()
