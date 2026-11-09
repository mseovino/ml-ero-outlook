import datetime as dt
import numpy as np
from ero import config as C, grid, provisional
from scripts.audit_final_1104 import BOXES, iem_lsr, layers
from scripts.live_twotruth import ffw_grids

L = grid.land_mask()
boxes = BOXES + [("20261031", "Arizona", 31.0, 37.0, -115.0, -109.0),
                 ("20261106", "S New England + NJ", 39.0, 43.0, -75.5, -69.5),
                 ("20261106", "N New England", 43.0, 47.5, -75.5, -66.5)]
P, Q, Y, LB = [], [], [], []
for vs in sorted({b[0] for b in boxes}):
    fi = C.OUTPUT / "live" / vs / "day1_impact.npz"
    if not fi.exists():
        print(vs, "no impact layer"); continue
    v = dt.datetime.strptime(vs, "%Y%m%d").date()
    q = np.load(fi)["prob"].astype(float)
    p = np.load(C.OUTPUT / "live" / vs / "day1_modelb20.npz")["prob"]
    cov = provisional.truth(v)["obs"] & L
    lay = layers(v); lsr = iem_lsr(v)
    g = (grid.points_within(np.array([x["lat"] for x in lsr]), np.array([x["lon"] for x in lsr])) & L) if lsr else np.zeros_like(L)
    imp = (ffw_grids([v])[v] & L) | lay["LSRFLASH"] | lay["LSRREG"] | lay["USGS"] | g
    for b in boxes:
        if b[0] != vs:
            continue
        B = L & (grid.LAT2D >= b[2]) & (grid.LAT2D <= b[3]) & (grid.LON2D >= b[4]) & (grid.LON2D <= b[5]) & (p >= .15)
        if not B.any():
            m = L & (grid.LAT2D >= b[2]) & (grid.LAT2D <= b[3]) & (grid.LON2D >= b[4]) & (grid.LON2D <= b[5])
            print(f"{vs} {b[1]:36s} no SLGT+ | box impact-layer max {np.nanmax(np.where(m, q, 0)):.2f}, first-guess max {np.nanmax(np.where(m, p, 0)):.2f}, observed impact cells {int((imp & m).sum())}")
            continue
        print(f"{vs} {b[1]:36s} SLGT+ {B.sum():3d}: first guess {p[B].mean():.2f} vs coverage {cov[B].mean():.2f} | "
              f"impact layer {np.nanmean(q[B]):.2f} (max {np.nanmax(q[B]):.2f}) vs impacts {imp[B].mean():.2f} | ratio impact/first guess {np.nanmean(q[B]) / p[B].mean():.2f}")
        P += [p[B].mean()]; Q += [np.nanmean(q[B])]; Y += [imp[B].mean()]; LB += [b[1]]
P, Q, Y = map(np.array, (P, Q, Y))
print(f"\nboxes {len(P)}: corr(first guess, impacts) {np.corrcoef(P, Y)[0, 1]:.2f}; corr(impact layer, impacts) {np.corrcoef(Q, Y)[0, 1]:.2f}; "
      f"corr(impact/first-guess ratio, impacts/coverage-ish) n/a")
