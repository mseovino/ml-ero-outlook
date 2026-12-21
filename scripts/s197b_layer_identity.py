"""Section 197b (audit): what are the UFVS point layers? Match each layer's points to NWS storm reports by type, distance and day, and look at
how often the same point repeats (gauges repeat, reports do not).
    python -m scripts.s197b_layer_identity"""
import collections
import datetime as dt

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ero import config as C, grid
from scripts.s197_ufvs_flash_gap import points

DAYS = [d for d in pd.date_range("2024-07-01", "2026-11-28").strftime("%Y%m%d").astype(int)]


def main():
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[r.eroday >= 20240625]
    r["lon"], r["lat"] = r.lon.astype(float), r.lat.astype(float)
    G = {(int(d), t): x[["lon", "lat"]].values for (d, t), x in r.groupby(["eroday", "typetext"])}
    types = sorted(r.typetext.unique())
    for l in ("LSRREG", "USGS", "LSRFLASH", "ST4gARI"):
        tot, near, shift, rep, days, dec = 0, collections.Counter(), collections.Counter(), 0, 0, collections.Counter()
        prev = None
        for v in DAYS:
            p = points(l, v)
            if p is None:
                prev = None
                continue
            days += 1
            if len(p):
                tot += len(p)
                for x in p[:50, 0]:
                    dec[min(len(f"{x:.6f}".rstrip("0").split(".")[1]), 6)] += 1
                d0 = dt.datetime.strptime(str(v), "%Y%m%d")
                for t in types:
                    if (v, t) in G:
                        near[t] += int((cKDTree(G[v, t]).query(p)[0] < .03).sum())
                for s in (-2, -1, 0, 1, 2):
                    w = int((d0 + dt.timedelta(days=s)).strftime("%Y%m%d"))
                    a = [G[w, t] for t in ("FLOOD", "FLASH FLOOD") if (w, t) in G]
                    if a:
                        shift[s] += int((cKDTree(np.concatenate(a)).query(p)[0] < .03).sum())
                if prev is not None and len(prev):
                    rep += int((cKDTree(prev).query(p)[0] < .001).sum())
            prev = p
        print(f"\n{l}: {days} days with a file, {tot} points; same point the day before {rep / max(tot, 1):.0%}; decimals in lon {dict(dec.most_common(4))}")
        print("  within .03 deg of a same-day report of type: " + ", ".join(f"{t} {near[t] / max(tot, 1):.0%}" for t in types))
        print("  within .03 deg of any flood / flash flood report, by day shift: " + ", ".join(f"{s:+d}: {shift[s] / max(tot, 1):.0%}" for s in (-2, -1, 0, 1, 2)))
    # the other way round: which real reports are in LSRREG, by type and distance
    for t in ("FLASH FLOOD", "FLOOD", "HEAVY RAIN"):
        n, h = 0, np.zeros(4)
        for v in DAYS:
            p = points("LSRREG", v)
            if p is None or (v, t) not in G:
                continue
            q = G[v, t]
            n += len(q)
            if len(p):
                d = cKDTree(p).query(q)[0]
                h += [(d < x).sum() for x in (.01, .03, .1, .36)]
        print(f"{t}: {n} reports; nearest LSRREG point within .01 / .03 / .1 / .36 deg: " + " / ".join(f"{x / n:.0%}" for x in h))


if __name__ == "__main__":
    main()
