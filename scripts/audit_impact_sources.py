"""Impact-cell sources per AUDIT_CASES box: UFVS report layers only (LSRFLASH | LSRREG | USGS) vs FFW vs IEM flood LSRs.
    python -m scripts.audit_impact_sources -> output/audit_impact_sources.txt
"""
import datetime as dt

import numpy as np

from ero import config as C, grid, provisional
from scripts.audit_final_1104 import BOXES, iem_lsr, layers
from scripts.live_twotruth import ffw_grids

L = grid.land_mask()


def main():
    out = open(C.OUTPUT / "audit_impact_sources.txt", "w", encoding="utf-8")
    boxes = BOXES + [("20261031", "Arizona", 31.0, 37.0, -115.0, -109.0), ("20261106", "S New England + NJ (provisional)", 39.0, 43.0, -75.5, -69.5)]
    for vs in sorted({b[0] for b in boxes}):
        v = dt.datetime.strptime(vs, "%Y%m%d").date()
        t = provisional.truth(v)
        lay = layers(v)
        u = lay["LSRFLASH"] | lay["LSRREG"] | lay["USGS"]
        f = ffw_grids([v])[v] & L
        lsr = iem_lsr(v)
        g = (grid.points_within(np.array([x["lat"] for x in lsr]), np.array([x["lon"] for x in lsr])) & L) if lsr else np.zeros_like(L)
        out.write(f"\nvalid {vs} ({t['source'][:40]}): CONUS UFVS-report cells {u.sum()} | FFW {f.sum()} | IEM LSR {g.sum()} | union {(u | f | g).sum()}\n")
        for b in boxes:
            if b[0] != vs:
                continue
            B = L & (grid.LAT2D >= b[2]) & (grid.LAT2D <= b[3]) & (grid.LON2D >= b[4]) & (grid.LON2D <= b[5])
            out.write(f"  {b[1]:40s} coverage {int((t['obs'] & L & B).sum()):3d} | UFVS reports {int((u & B).sum()):3d} "
                      f"(LSRFLASH {int((lay['LSRFLASH'] & B).sum())}, LSRREG {int((lay['LSRREG'] & B).sum())}, USGS {int((lay['USGS'] & B).sum())}) | "
                      f"FFW {int((f & B).sum()):3d} | IEM LSR {int((g & B).sum()):3d} | union {int(((u | f | g) & B).sum()):3d}\n")
    out.close()
    print(open(C.OUTPUT / "audit_impact_sources.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
