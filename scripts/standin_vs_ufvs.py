"""How does the MRMS FLASH stand-in (regional box thresholds, as used for first looks) compare with WPC's UFVS, by region?
Ratio of verified land cells (stand-in / UFVS masked full) and overlap, Jun 2024+, all days and busy days.
    python -m scripts.standin_vs_ufvs
"""
import datetime as dt

import numpy as np

from ero import config as C, grid, mrms
from scripts.fit_v12r import group_of

L = grid.land_mask()
G = group_of(grid.LAT2D, grid.LON2D)


def standin(d):
    b = mrms.load_day_boxes(d)
    if b is None:
        return None
    lat = np.concatenate([b["ari"][0], b["ffg"][0]])
    lon = np.concatenate([b["ari"][1], b["ffg"][1]])
    o = np.zeros(L.shape, bool)
    if len(lat):
        o |= grid.points_within(lat, lon)
    return o & L


def main():
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    acc = {}
    for v, u in zip(z["dates"], z["obs"].astype(bool)):
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        s = standin(d)
        if s is None:
            continue
        season = "Jun-Sep" if d.month in (6, 7, 8, 9) else "Oct-May"
        for r in ("WEST", "SE", "PLAINS", "MDWST", "NE"):
            R = (G == r) & L
            a = acc.setdefault((r, season), [0, 0, 0])
            a[0] += int((s & R).sum()); a[1] += int((u & R).sum()); a[2] += int((s & u & R).sum())
    print("region / season: stand-in cells, UFVS cells, ratio stand-in/UFVS, share of UFVS cells the stand-in also has")
    for (r, s), (a, b, c) in sorted(acc.items()):
        print(f"  {r:6s} {s}: {a:6d} {b:6d}  ratio {a / max(b, 1):.2f}  overlap {100 * c / max(b, 1):.0f}%")


if __name__ == "__main__":
    main()
