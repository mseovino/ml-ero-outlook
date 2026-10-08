"""Model-based frozen-precipitation estimate for training years without MRMS (2002-2020), graded against MRMS.

Proxy per 0.5-deg cell and ERO day: GEFS control 2-m temperature and 850-mb temperature, each weighted by when the
control member's precipitation fell (6-h buckets, Day 1 of the cycle initialized on the valid date). Truth: MRMS
frozen share > 50% (ero/ptype.py, scripts/frozen_mask.py). Graded only on cells with heavy observed rain (Stage IV
24-h max in the cell >= 25 mm), Oct-May, every 2nd day of 2021-01-01 .. 2024-06-14.
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, gefs3, grid, stage4
from ero.features3 import _to_grid
from scripts.frozen_mask import FROZEN_SHARE, cell_frozen


def proxy_fields(init):
    p = gefs3.cycle_path(init)
    if not p.exists():
        return None
    with np.load(p) as z:
        fh = list(z["fhrs"])
        ii = [fh.index(f) for f in C.day_fhrs(1)]
        prev = [fh.index(f - 6) if f - 6 in fh else fh.index(f) for f in C.day_fhrs(1)]
        w = np.nan_to_num(z["mem5_apcp"][0][ii].astype(np.float32)) + 1e-3
        t2 = 0.5 * (z["ctl_t2m"][ii] + z["ctl_t2m"][prev]) - 273.15
        t85 = 0.5 * (z["ctl_t850"][ii] + z["ctl_t850"][prev]) - 273.15
    return (w * t2).sum(0) / w.sum(0), (w * t85).sum(0) / w.sum(0)


def main():
    land = grid.land_mask()
    rows = []
    d = dt.date(2021, 1, 1)
    while d <= dt.date(2024, 6, 14):
        if d.month in (10, 11, 12, 1, 2, 3, 4, 5):
            f = cell_frozen(d)
            x = stage4.load_day(d)
            pf = proxy_fields(dt.datetime(d.year, d.month, d.day))
            if f is not None and x is not None and pf is not None:
                q = _to_grid(x[0])[1]
                m = land & np.isfinite(q) & (q >= 25)
                if m.any():
                    rows.append(pd.DataFrame({"date": d, "frozen": f[m] > FROZEN_SHARE, "t2w": pf[0][m], "t850w": pf[1][m]}))
        d += dt.timedelta(days=2)
    df = pd.concat(rows, ignore_index=True)
    print(f"{len(df):,} heavy-precip cells on {df.date.nunique()} days; MRMS says frozen: {df.frozen.mean():.1%}", flush=True)
    print("\nrule                          flags   recall  precision  (recall = share of MRMS-frozen cells caught)")
    for thr in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0):
        for t85 in (None, 0.0, 1.0, 2.0):
            flag = df.t2w <= thr
            if t85 is not None:
                flag = flag | ((df.t2w <= thr + 2) & (df.t850w <= t85))
            tp = (flag & df.frozen).sum()
            rec, prec = tp / max(df.frozen.sum(), 1), tp / max(flag.sum(), 1)
            name = f"T2w <= {thr:+.1f}" + (f" or (T2w <= {thr + 2:+.1f} & T850w <= {t85:+.1f})" if t85 is not None else "")
            print(f"{name:52s} {flag.mean():6.1%}  {rec:6.1%}   {prec:6.1%}")
    df.to_parquet(C.OUTPUT / "phase_proxy_eval.parquet")


if __name__ == "__main__":
    main()
