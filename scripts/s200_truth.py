"""Section 200 truths for the test days: Flash Flood Warnings and rain-driven flash flood reports, 2026-10-01..2026-12-20.
    python -m scripts.s200_truth ffw | flash   -> data/processed/s200/{ffw.npz, flash.npz}; checks the overlap with the existing files"""
import datetime as dt
import sys

import numpy as np

from ero import config as C, grid
from scripts import build_ffw_truth as B
from scripts.pp_live import _lsr_rows
from scripts.s124_lsr import classify
from scripts.s198_flash_refit import flash_grids

S, L = C.PROCESSED / "s200", grid.land_mask()
if sys.argv[1] == "ffw":
    B.main(S / "ffw_iem", S / "ffw.npz", dt.date(2026, 10, 1), dt.date(2026, 12, 20))
    a, b = np.load(S / "ffw.npz"), np.load(C.PROCESSED / "ffw_truth.npz")
    da, db = ({int(v): z["obs"][i] for i, v in enumerate(z["dates"])} for z in (a, b))
    k = [v for v in da if v in db and v <= 20261012]
    print(f"warnings: {len(k)} shared days, cells that differ {sum(int((da[v] != db[v]).sum()) for v in k)} of {sum(int(db[v].sum()) for v in k)}")
else:
    rows = []
    d0 = dt.date(2026, 11, 20)
    while d0 <= dt.date(2026, 12, 20):
        d1 = min(d0 + dt.timedelta(days=3), dt.date(2026, 12, 20))
        rows += _lsr_rows([d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1)])
        d0 = d1 + dt.timedelta(days=1)
    df = classify(rows, dt.date(2026, 11, 20), dt.date(2026, 12, 20))
    fl = df[df.cause == "flash_rain"]
    new = {int(d): grid.points_within(g.lat.values.astype(float), g.lon.values.astype(float)) & L for d, g in fl.groupby("eroday")}
    old = flash_grids()
    k = [int(f"{dt.date(2026, 11, 20) + dt.timedelta(days=i):%Y%m%d}") for i in range(5)]
    z = np.zeros_like(L)
    print(f"reports: {len(fl)} new; shared days {k[0]}..{k[-1]}, cells that differ {sum(int((new.get(v, z) != old.get(v, z)).sum()) for v in k)} of {sum(int(old.get(v, z).sum()) for v in k)}")
    o = {v: g for v, g in old.items() if v < 20261125} | {v: g for v, g in new.items() if v >= 20261125}
    np.savez_compressed(S / "flash.npz", **{str(v): g for v, g in o.items()})
