"""Frozen-precipitation mask for the TRAINING labels (writes new files; the originals are untouched).

v3 labels (data/processed/labels3.npz): bit 1 = flood report, bit 2 = Stage IV > scaled ARI.
v2 labels (data/processed/labels_2024cal.npz): bit 1 = report, bit 2 = MRMS ARI, bit 4 = MRMS FFG.
Rainfall-based bits are cleared where the day's precipitation fell mostly frozen; report bits are kept.
Frozen: MRMS frozen share > 50% where MRMS precip type exists (2020-10+), otherwise the GEFS proxy graded in
EXPERIMENTS.md (precipitation-weighted 2-m temperature <= +0.5 C) from the GEFS run covering that valid day
(same-day Day 1, else previous day's Day 2, else Day 3). Days with neither keep their labels (counted).
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, gefs3, grid, ptype
from scripts.frozen_mask import FROZEN_SHARE, cell_frozen

T2W_FROZEN = 0.5


def proxy_frozen(d):
    for lead in (1, 2, 3):
        init = dt.datetime(d.year, d.month, d.day) - dt.timedelta(days=lead - 1)
        p = gefs3.cycle_path(init)
        if not p.exists():
            continue
        with np.load(p) as z:
            fh = list(z["fhrs"])
            win = C.day_fhrs(lead)
            if not all(f in fh for f in win):
                continue
            ii = [fh.index(f) for f in win]
            prev = [fh.index(f - 6) if f - 6 in fh else fh.index(f) for f in win]
            w = np.nan_to_num(z["mem5_apcp"][0][ii].astype(np.float32)) + 1e-3
            t2 = 0.5 * (z["ctl_t2m"][ii] + z["ctl_t2m"][prev]) - 273.15
        return (w * t2).sum(0) / w.sum(0) <= T2W_FROZEN, f"gefs_d{lead}"
    return None, "none"


def frozen_for(v):
    d = dt.datetime.strptime(str(v), "%Y%m%d").date()
    if ptype.day_path(d).exists():
        f = cell_frozen(d)
        if f is not None:
            return v, f > FROZEN_SHARE, "mrms"
    m, src = proxy_frozen(d)
    return v, m, src


def mask_file(src, dst, rain_bits):
    z = np.load(C.PROCESSED / src)
    dates, labs = z["dates"], z["labels"].copy()
    key = "labels"
    land = grid.land_mask()
    before = (labs[:, land] & rain_bits > 0).sum()
    srcs = {}
    with ProcessPoolExecutor(8) as ex:
        for i, (v, fz, s) in enumerate(ex.map(frozen_for, dates.tolist(), chunksize=32)):
            srcs[s] = srcs.get(s, 0) + 1
            if fz is not None:
                labs[i][fz] &= np.uint8(~rain_bits & 0xFF)
    after = (labs[:, land] & rain_bits > 0).sum()
    extra = {k: z[k] for k in z.files if k not in ("dates", key)}
    np.savez_compressed(C.PROCESSED / dst, dates=dates, labels=labs, **extra)
    print(f"{src} -> {dst}: {len(dates)} days, frozen source {srcs}; rainfall-based positive cells "
          f"{before:,} -> {after:,} ({1 - after / max(before, 1):.1%} removed)", flush=True)


if __name__ == "__main__":
    mask_file("labels3.npz", "labels3_masked.npz", rain_bits=2)
    mask_file("labels_2024cal.npz", "labels_2024cal_masked.npz", rain_bits=2 | 4)
