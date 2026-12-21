"""Section 196, exploratory: what makes a UFVS hit (rain over FFG or a recurrence interval, against flood reports) on Days 4-5 cells by box.
    python -m scripts.s196c_hit_types DIR"""
import datetime as dt
import sys

import numpy as np
import pandas as pd

from ero import config as C, grid, ufvs
from scripts.s193_slight_line import COOL, load

LAY = (["ST4gFFG"], ["ST4gARI"], ["USGS"])   # the UFVS LSRFLASH layer is a copy of USGS (section 156): never use it as a flash flood report


def main(D):
    F, P, F2, P2, REG = load(D)
    W, land = REG["Pacific rest"] | REG["WEST other"], np.load(D + "/live_45.npz")["land"]
    i, j = np.indices(W.shape)
    lat, lon = 50 - .5 * i, -125 + .5 * j
    n = W & (lat >= 37.5) & (lat < 42) & (lon <= -119)
    B = {"N CA coast": n & (lon <= -122.5), "N CA inland": n & (lon > -122.5), "PNW box": land & (lat >= 45) & (lon <= -120),
         "S CA": W & (lon <= -114.5) & (lat < 37.5), "AZ/NM": W & (lon > -114.5) & (lat < 37)}
    rp = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")   # NWS local storm reports, to 11/29/2026
    last = int(rp.eroday.max())
    near = lambda t: {int(d): grid.points_within(x.lat.values.astype(float), x.lon.values.astype(float)) for d, x in t.groupby("eroday")}
    FL, OT = near(rp[rp.cause == "flash_rain"]), near(rp[rp.cause != "flash_rain"])
    z = np.load(C.PROCESSED / "ffw_truth.npz")
    WR = {int(d): a.astype(bool) for d, a in zip(z["dates"], z["obs"])}
    zero = np.zeros(W.shape, bool)
    cache = {}

    def lay(v):
        if v not in cache:
            x = [ufvs._rasterize_day(dt.datetime.strptime(str(v), "%Y%m%d").date(), q) for q in LAY]
            cache[v] = None if any(a is None for a in x) else np.stack([np.nan_to_num(np.asarray(a, float)) > 0 for a in x] + [FL.get(v, zero), OT.get(v, zero), WR.get(v, zero)])
        return cache[v]
    for lab, f, p in (("last season", {k: v for k, v in F.items() if k[0] // 100 % 100 in COOL}, P), ("this season", F2, P2)):
        ks = [k for k in f if k[1] in (4, 5) and (lab == "last season" or k[0] <= last)]
        print(lab)
        for r, R in B.items():
            c = {"PP Slight+": [], "added": [], "our Slight now": []}
            for k in ks:
                g, l = f[k], None
                for q, m in (("added", (g * 1.5 >= .15) & (g < .15) & (g >= .05) & R), ("our Slight now", (g >= .15) & (g < .4) & R),
                             ("PP Slight+", (p[k[0]] >= 2) & (p[k[0]] <= 4) & R & (k[1] == 4))):
                    if m.any() and lay(k[0]) is not None:
                        c[q].append(np.concatenate([lay(k[0])[:, m], np.full((1, m.sum()), k[0])]))
            for q, x in c.items():
                if x:
                    z = np.concatenate(x, 1)
                    a, y = z[:6] > 0, z[6]
                    print(f"  {r:12s} {q:15s} n{y.size:4d} on {len(set(y))} days | rain>FFG {a[0].mean():.0%}, rain>ARI {a[1].mean():.0%} | gauge {a[2].mean():.0%} | flash flood LSR {a[3].mean():.0%}, other flood LSR {a[4].mean():.0%}, FFW {a[5].mean():.0%} | rain only {((a[0] | a[1]) & ~a[2:].any(0)).mean():.0%}")
                else:
                    print(f"  {r:12s} {q:15s} none")
    print("days with a missing layer:", [k for k, x in cache.items() if x is None])


if __name__ == "__main__":
    main(sys.argv[1])
