"""Section 116: q2 = 2-yr return value of the daily (12Z-12Z) Stage IV cell-mean total per 0.5-deg cell: the median
of the annual maxima over 2002-2024 (years with >= 300 valid days). -> data/processed/st4_q2_cellmean.npz (q2 mm)
    python -m scripts.s116_q2
"""
import numpy as np

from ero import config as C, grid

OUT = C.PROCESSED / "st4_q2_cellmean.npz"


def main():
    z = np.load(C.PROCESSED / "st4_cell_daily.npz")
    d, q = z["dates"], z["q"]
    yrs = d // 10000
    am = []
    for y in range(2002, 2025):
        s = q[yrs == y]
        ok = np.isfinite(s).sum(0) >= 300
        m = np.where(ok, np.nanmax(np.where(np.isfinite(s), s, -1), 0), np.nan)
        am.append(m)
    am = np.array(am)
    q2 = np.nanmedian(am, 0).reshape(grid.NY, grid.NX).astype(np.float32)
    L = grid.land_mask()
    np.savez_compressed(OUT, q2=q2)
    v = q2[L & np.isfinite(q2)]
    print(f"{OUT}: land cells {v.size}, q2 percentiles 5/50/95 = {np.percentile(v, [5, 50, 95]).round(1)} mm")


if __name__ == "__main__":
    main()
