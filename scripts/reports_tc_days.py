"""Big TC days in the UFVS era: WPC Day 1 MDT/HIGH areas, full truth vs reports-only (informal)."""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid, wpc
from scripts.tc_coverage import ufvs_label

z = np.load(C.PROCESSED / "ufvs_reports.npz")
R = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
L = grid.land_mask()
tcd = pd.read_csv(C.OUTPUT / "tc_coverage.csv")
tot = {}
for r in tcd[tcd.ufvs_ver.fillna(0) >= 20].itertuples():
    d = dt.date.fromisoformat(r.valid)
    full, rp, cats = ufvs_label(d), R.get(int(r.valid.replace("-", ""))), wpc.issued_for(d)
    if full is None or rp is None or cats is None:
        continue
    out = []
    for c, nm in ((2, "SLGT"), (3, "MDT"), (4, "HIGH")):
        k = L & (cats[1] == c)
        if k.sum():
            out.append(f"{nm} full {full[k].mean():.2f} rep {rp[k].mean():.2f} (n={k.sum()})")
            t = tot.setdefault(nm, [0, 0, 0])
            t[0] += full[k].sum(); t[1] += rp[k].sum(); t[2] += k.sum()
    print(f"{r.name:9s} {r.valid}: " + " | ".join(out), flush=True)
for nm, (f, p, n) in tot.items():
    print(f"pooled {nm}: full {f / n:.2f} reports {p / n:.2f} ratio {p / f:.2f} (n={n})")
