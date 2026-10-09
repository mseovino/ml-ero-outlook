"""For the big TC days in output/tc_coverage.csv: WPC's 08Z Day 1 areas and how much of each verified (informal)."""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid, wpc
from scripts.tc_coverage import mrms_label, ufvs_label

L = grid.land_mask()
d = pd.read_csv(C.OUTPUT / "tc_coverage.csv")
big = d[(d.vmax_max >= 64) | (d.mrms_ver.fillna(0) >= 40) | (d.ufvs_ver.fillna(0) >= 40)]
rows = []
for r in big.itertuples():
    v = dt.date.fromisoformat(r.valid)
    lab, src = ufvs_label(v), "UFVS"
    if lab is None:
        lab, src = mrms_label(v), "MRMS"
    cats = wpc.issued_for(v)
    if cats is None or lab is None:
        continue
    c = cats[1]
    row = dict(storm=r.name, valid=r.valid, speed_kt=r.speed_kt, truth=src, wpc_max=int(c[L].max()))
    for k, nm in ((2, "SLGT"), (3, "MDT"), (4, "HIGH")):
        m = L & (c == k)
        row[f"{nm}_cells"] = int(m.sum())
        row[f"{nm}_verified"] = round(float(lab[m].mean()), 2) if m.sum() else None
    rows.append(row)
    print(row, flush=True)
out = pd.DataFrame(rows)
out.to_csv(C.OUTPUT / "tc_wpc_check.csv", index=False)
print(out.to_string(index=False))
