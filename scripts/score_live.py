"""Score archived live forecasts (output/live/<init>/) against UFVS and WPC's 08Z ERO once UFVS is posted.

Appends one row per (init, day) to output/live/scores.csv (skips rows already scored). Safe to run repeatedly.
    python -m scripts.score_live
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid, ufvs, wpc
from ero.verify import WPC_NOMINAL

LIVE = C.OUTPUT / "live"
SCORES = LIVE / "scores.csv"


def main():
    done = set()
    if SCORES.exists():
        prev = pd.read_csv(SCORES)
        done = set(zip(prev.init, prev.day))
    land = grid.land_mask()
    rows = []
    for d in sorted(p for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit()):
        init = dt.datetime.strptime(d.name, "%Y%m%d").date()
        todo = [day for day in C.LEAD_DAYS if (int(d.name), day) not in done]
        if not todo:
            continue
        cats = None
        for day in todo:
            valid = init + dt.timedelta(days=day - 1)
            if valid >= dt.date.today() - dt.timedelta(days=1):
                continue  # verifying period not complete / UFVS not posted yet
            ufvs.download(valid, valid)
            obs = ufvs._rasterize_day(valid)
            if obs is None:
                continue
            if cats is None:
                cats = wpc.issued_for(init)
            prob = np.load(d / f"day{day}.npz")["prob"]
            y = obs[land].astype(float)
            p = prob[land]
            row = dict(init=int(d.name), day=day, valid=valid.isoformat(), event_rate=y.mean(), bs_ml=np.mean((p - y) ** 2))
            if cats is not None:
                row["bs_wpc_nominal"] = np.mean((WPC_NOMINAL[cats[day][land]] - y) ** 2)
            rows.append(row)
    if rows:
        new = pd.DataFrame(rows)
        new.to_csv(SCORES, mode="a", header=not SCORES.exists(), index=False)
        print(new.to_string(index=False))
    allr = pd.read_csv(SCORES) if SCORES.exists() else pd.DataFrame()
    if len(allr):
        print("\nrunning totals by day (ML - WPC nominal Brier; negative = ML better):")
        g = allr.groupby("day").agg(n=("bs_ml", "size"), bs_ml=("bs_ml", "mean"), bs_wpc=("bs_wpc_nominal", "mean"))
        g["diff"] = g.bs_ml - g.bs_wpc
        print(g.to_string())
    else:
        print("nothing scoreable yet")


if __name__ == "__main__":
    main()
