"""For given days: of the UFVS-observed cells, how many fell mostly frozen (MRMS PrecipFlag + surface temperature)?"""
import datetime as dt
import sys

import numpy as np

from ero import grid, mrms, ptype, ufvs

U = ufvs.load()
for s in sys.argv[1:]:
    d = dt.datetime.strptime(s, "%Y-%m-%d").date()
    p, e = ptype.process_day(d)
    if p is None:
        print(d, e); continue
    fr = ptype.frozen_fraction(d)
    g = U.get(int(d.strftime("%Y%m%d")))
    if g is None:
        print(d, "no UFVS"); continue
    vals = []
    for y, x in zip(*np.nonzero(g & grid.land_mask())):
        by = np.abs(mrms.BOX_LATS - grid.LATS[y]) <= 0.25
        bx = np.abs(mrms.BOX_LONS - grid.LONS[x]) <= 0.25
        v = fr[np.ix_(by, bx)]
        vals.append(np.nanmean(v) if np.isfinite(v).any() else np.nan)
    v = np.array(vals); ok = np.isfinite(v)
    print(f"{d}: obs cells {len(v)}, typed {ok.sum()}, mostly frozen (>50%) {np.mean(v[ok] > 0.5):.0%}, "
          f"mostly liquid (<20%) {np.mean(v[ok] < 0.2):.0%}", flush=True)
