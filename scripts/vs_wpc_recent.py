"""First guess (00Z, modelb20) vs WPC 08Z issuance of the same date, Days 3-5: recent pairs and area statistics."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import datetime as dt
import numpy as np
import pandas as pd
from ero import grid
from scripts.fit_v12r import group_of

L = grid.land_mask()
G = group_of(grid.LAT2D, grid.LON2D)
NM = ["none", "MRGL", "SLGT", "MDT", "HIGH"]


def ours(init, day):
    try:
        return np.load(f"output/live/{init:%Y%m%d}/day{day}_modelb20.npz")["cat"].astype(int)
    except FileNotFoundError:
        return None


def wpc(init, day, cyc=8):
    try:
        z = np.load(f"data/processed/wpc_cycles/wpc_{init:%Y%m%d}.npz")
        return z[f"c{cyc:02d}_d{day}"].astype(int)
    except (FileNotFoundError, KeyError):
        return None


def regmax(c):
    return " ".join(f"{r}:{NM[int(c[L & (G == r)].max())]}" for r in ("WEST", "PLAINS", "MDWST", "SE", "NE"))


print("A. Valid 10/29 - 11/1, Days 3-5 (ours 00Z first guess vs WPC 08Z, same issue date)")
for valid in pd.date_range("2026-10-29", "2026-11-01"):
    for day in (3, 4, 5):
        init = valid - dt.timedelta(days=day - 1)
        o, w = ours(init, day), wpc(init, day)
        tag = f"valid {valid:%m/%d} Day {day} (issued {init:%m/%d})"
        if o is None:
            print(f"  {tag}: no first guess yet"); continue
        if w is None:
            print(f"  {tag}: WPC 08Z not in the local archive | ours SLGT+ {int((L & (o >= 2)).sum())} cells, {regmax(o)}"); continue
        both = L & (o >= 2) & (w >= 2)
        print(f"  {tag}: SLGT+ cells ours {int((L & (o >= 2)).sum())} / WPC {int((L & (w >= 2)).sum())} (overlap {int(both.sum())}); "
              f"MRGL+ ours {int((L & (o >= 1)).sum())} / WPC {int((L & (w >= 1)).sum())}")
        print(f"      ours: {regmax(o)}")
        print(f"      WPC : {regmax(w)}")
        for r in ("WEST", "PLAINS", "MDWST", "SE", "NE"):
            m = L & (G == r)
            lo, hi = int((m & (w - o >= 2)).sum()), int((m & (o - w >= 2)).sum())
            if lo or hi:
                print(f"      {r}: cells WPC >= 2 categories above us {lo}, us >= 2 above WPC {hi}")

print("\nB. Issue dates 10/11 - 10/27: SLGT+ / MRGL+ land cells, sum over dates (ours / WPC), and agreement")
rows = []
for init in pd.date_range("2026-10-11", "2026-10-27"):
    for day in (1, 2, 3, 4, 5):
        o, w = ours(init, day), wpc(init, day)
        if o is None or w is None:
            continue
        rows.append(dict(init=init, day=day, o2=int((L & (o >= 2)).sum()), w2=int((L & (w >= 2)).sum()),
                         o1=int((L & (o >= 1)).sum()), w1=int((L & (w >= 1)).sum()),
                         hit2=int((L & (o >= 2) & (w >= 2)).sum()),
                         wdays2=int((w >= 2)[L].any()), odays2=int((o >= 2)[L].any()),
                         wbig=int((L & (w - o >= 2)).sum()), obig=int((L & (o - w >= 2)).sum())))
d = pd.DataFrame(rows)
for day, g in d.groupby("day"):
    print(f"  Day {day}: n={len(g)} issuances; SLGT+ cells ours {g.o2.sum()} / WPC {g.w2.sum()} (ratio {g.o2.sum() / max(g.w2.sum(), 1):.2f}); "
          f"MRGL+ ours {g.o1.sum()} / WPC {g.w1.sum()} ({g.o1.sum() / max(g.w1.sum(), 1):.2f}); "
          f"share of WPC SLGT+ we also have SLGT+ {g.hit2.sum() / max(g.w2.sum(), 1):.2f}; "
          f"dates with any SLGT+ ours {g.odays2.sum()} / WPC {g.wdays2.sum()}; cells off by >= 2 cats: WPC higher {g.wbig.sum()}, ours higher {g.obig.sum()}")
