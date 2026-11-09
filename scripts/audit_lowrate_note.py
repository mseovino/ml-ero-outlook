import datetime as dt
import numpy as np
from ero import config as C, grid, provisional
from scripts.audit_final_1104 import BOXES, iem_lsr, layers
from scripts.live_twotruth import ffw_grids
from scripts.live_modelb import V20_INPUTS

L = grid.land_mask()
boxes = BOXES + [("20261031", "Arizona", 31.0, 37.0, -115.0, -109.0),
                 ("20261106", "S New England + NJ", 39.0, 43.0, -75.5, -69.5),
                 ("20261106", "N New England", 43.0, 47.5, -75.5, -66.5)]
tot = {"lo": [0, 0, 0, 0], "hi": [0, 0, 0, 0]}
for vs in sorted({b[0] for b in boxes}):
    f = V20_INPUTS / f"{vs}.npz"
    if not f.exists():
        print(vs, "no inputs"); continue
    v = dt.datetime.strptime(vs, "%Y%m%d").date()
    z = np.load(f); rr = z["1_r_hrrr_pk1"].astype(float)
    p = np.load(C.OUTPUT / "live" / vs / "day1_modelb20.npz")["prob"]
    cov = provisional.truth(v)["obs"] & L
    lay = layers(v); lsr = iem_lsr(v)
    g = (grid.points_within(np.array([x["lat"] for x in lsr]), np.array([x["lon"] for x in lsr])) & L) if lsr else np.zeros_like(L)
    imp = (ffw_grids([v])[v] & L) | lay["LSRFLASH"] | lay["LSRREG"] | lay["USGS"] | g
    for b in boxes:
        if b[0] != vs:
            continue
        B = L & (grid.LAT2D >= b[2]) & (grid.LAT2D <= b[3]) & (grid.LON2D >= b[4]) & (grid.LON2D <= b[5]) & (p >= .15) & np.isfinite(rr)
        if not B.any():
            print(f"{vs} {b[1]:36s} no Day 1 SLGT+ cells"); continue
        lo, hi = B & (rr < .35), B & (rr >= .35)
        s = f"{vs} {b[1]:36s} SLGT+ {B.sum():3d}: flagged {lo.sum():3d} ({lo.sum() / B.sum():.0%})"
        for nm, m in (("low", lo), ("high", hi)):
            if m.any():
                s += f" | {nm}-rate cov {cov[m].mean():.2f} imp {imp[m].mean():.2f}"
        print(s)
        for k, m in (("lo", lo), ("hi", hi)):
            tot[k][0] += m.sum(); tot[k][1] += cov[m].sum(); tot[k][2] += imp[m].sum(); tot[k][3] += (imp & m & cov).sum()
for k in tot:
    n, c, i, ic = tot[k]
    print(f"pooled {k}: cells {n} coverage {c / max(n, 1):.2f} impacts {i / max(n, 1):.2f} impact yield (imp|cov) {ic / max(c, 1):.2f}")
