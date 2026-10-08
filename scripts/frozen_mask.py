"""Remove Stage IV-based UFVS observations (ST4 > FFG, ST4 > ARI) where the day's precipitation fell mostly frozen.

Stage IV counts melted snow/ice as liquid, so heavy snow, sleet or freezing rain can exceed FFG/ARI with no flooding.
Frozen share per 0.5-degree cell = mean MRMS frozen fraction (ero/ptype.py) of the 0.1-degree boxes within +-0.25
degrees. LSR and USGS observations are kept everywhere (a flood report in a frozen area can be real: rain on snow,
ice jams). Writes ufvs_v2_masked.npz (all layers) and ufvs_ffg_masked.npz (ST4 > FFG only).
"""
import datetime as dt

import numpy as np

from ero import config as C, grid, mrms, ptype, ufvs

FROZEN_SHARE = 0.5


def cell_frozen(d):
    fr = ptype.frozen_fraction(d)
    if fr is None:
        return None
    out = np.zeros((grid.NY, grid.NX), np.float32)
    for y, la in enumerate(grid.LATS):
        by = np.abs(mrms.BOX_LATS - la) <= 0.25
        sub = fr[by]
        for x, lo in enumerate(grid.LONS):
            v = sub[:, np.abs(mrms.BOX_LONS - lo) <= 0.25]
            out[y, x] = np.nanmean(v) if np.isfinite(v).any() else 0.0
    return out


def main():
    z = np.load(C.PROCESSED / "ufvs_v2.npz")
    dates = z["dates"].tolist()
    land = grid.land_mask()
    keep_all, keep_ffg, removed, total, no_ptype, by_month = [], [], 0, 0, 0, {}
    for v in dates:
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        st4 = ufvs._rasterize_day(d, ["ST4gFFG", "ST4gARI"])
        ffg = ufvs._rasterize_day(d, ["ST4gFFG"])
        rep = ufvs._rasterize_day(d, ["LSRFLASH", "LSRREG", "USGS"])
        st4 = st4 if st4 is not None else np.zeros((grid.NY, grid.NX), bool)
        ffg = ffg if ffg is not None else np.zeros((grid.NY, grid.NX), bool)
        rep = rep if rep is not None else np.zeros((grid.NY, grid.NX), bool)
        fz = cell_frozen(d)
        if fz is None:
            no_ptype += 1
            frozen = np.zeros((grid.NY, grid.NX), bool)
        else:
            frozen = fz > FROZEN_SHARE
        full = st4 | rep
        masked = (st4 & ~frozen) | rep
        keep_all.append(masked)
        keep_ffg.append(ffg & ~frozen)
        r = (full & ~masked & land).sum()
        removed += r
        total += (full & land).sum()
        by_month[v // 100 % 100] = by_month.get(v // 100 % 100, 0) + r
    np.savez_compressed(C.PROCESSED / "ufvs_v2_masked.npz", dates=np.array(dates), obs=np.stack(keep_all).astype(np.uint8))
    np.savez_compressed(C.PROCESSED / "ufvs_ffg_masked.npz", dates=np.array(dates), obs=np.stack(keep_ffg).astype(np.uint8))
    print(f"days {len(dates)} (no precip-type data: {no_ptype}); observed cells removed as frozen: {removed} of {total} "
          f"({removed / total:.1%}); by month: {dict(sorted(by_month.items()))}")


if __name__ == "__main__":
    main()
