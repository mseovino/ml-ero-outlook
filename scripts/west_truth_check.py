"""Is the truth inflated out west? Agreement between Stage IV-based UFVS hits and MRMS FLASH exceedance, by region.

For each UFVS day with an MRMS FLASH day file (Jun 2024+): cells hit by the Stage IV layers (ST4 > FFG or ST4 > 5-yr ARI)
and cells where MRMS FLASH flags ARI >= 5 yr or QPE/FFG >= 100% (lenient: >= MIN_PIX exceeding 1-km pixels in any
0.1-degree box within 40 km). Reports both directions, by region group and season, so a low West confirmation rate
(Stage IV hits MRMS does not see) would point to Stage IV artifacts inflating the truth there.
    python -m scripts.west_truth_check
"""
import datetime as dt

import numpy as np

from ero import config as C, grid, mrms, ufvs
from scripts.fit_v12r import group_of
from scripts.frozen_mask import FROZEN_SHARE, cell_frozen

MIN_PIX = 5
L = grid.land_mask()
REG = np.where(group_of(grid.LAT2D, grid.LON2D) == "WEST", "West",
               np.where(group_of(grid.LAT2D, grid.LON2D) == "SE", "Southeast", "Rest"))


def mrms_cells(d):
    p = mrms.day_path(d)
    if not p.exists():
        return None
    z = np.load(p)
    box = np.maximum(z["ari"], z["ffg"]) >= MIN_PIX
    iy, ix = np.nonzero(box)
    out = np.zeros(L.shape, bool)
    if len(iy):
        out |= grid.points_within(mrms.BOX_LATS[iy], mrms.BOX_LONS[ix])
    return out & L


def main():
    z = np.load(C.PROCESSED / "ufvs_v2.npz")
    acc = {}
    n = 0
    for d in z["dates"]:
        day = dt.datetime.strptime(str(d), "%Y%m%d").date()
        m = mrms_cells(day)
        if m is None:
            continue
        st4 = ufvs._rasterize_day(day, ["ST4gFFG", "ST4gARI"])
        if st4 is None:
            continue
        st4 &= L
        fz = cell_frozen(day)
        if fz is not None:  # same frozen-precipitation mask as the masked truth (VALIDATION.md section 11)
            st4 &= ~(fz > FROZEN_SHARE)
        n += 1
        season = "Jun-Sep" if day.month in (6, 7, 8, 9) else "Oct-May"
        for r in ("West", "Southeast", "Rest"):
            R = REG == r
            a = acc.setdefault((r, season), [0, 0, 0, 0])
            a[0] += int((st4 & R).sum())
            a[1] += int((st4 & m & R).sum())
            a[2] += int((m & R).sum())
            a[3] += int((m & st4 & R).sum())
    print(f"days compared: {n} (MIN_PIX={MIN_PIX}; frozen-masked Stage IV hits)")
    for (r, s), (s4, both, mm, both2) in sorted(acc.items()):
        print(f"{r:9s} {s}: Stage IV hit cells {s4:6d}, also flagged by MRMS {100 * both / max(s4, 1):4.0f}% | "
              f"MRMS-flagged cells {mm:6d}, also Stage IV hits {100 * both2 / max(mm, 1):4.0f}%", flush=True)


if __name__ == "__main__":
    main()
