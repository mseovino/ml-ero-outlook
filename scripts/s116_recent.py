"""Section 116.3 input: r3 = 3-day Stage IV cell-mean total ending 12Z on init - 1 (the same latency as the 30-day
wetness d30) divided by q2 (2-yr daily cell-mean, nearest-cell fill). Per 00Z init.
    python -m scripts.s116_recent   -> data/processed/s116_recent.npz (keys "<init>_r3")
"""
import datetime as dt

import numpy as np

from ero import config as C, grid
from scripts.s116_feats import q2_filled

OUT = C.PROCESSED / "s116_recent.npz"


def r3_grid(init, idx, q, q2):
    last = init - dt.timedelta(days=2)
    days = [int(f"{last - dt.timedelta(days=k):%Y%m%d}") for k in range(3)]
    rows = [idx[d] for d in days if d in idx]
    if len(rows) < 3:
        return None
    s = np.nansum(q[rows], 0).reshape(grid.NY, grid.NX)
    return np.clip(s / q2, 0, 10).astype(np.float32)


def main():
    from scripts.s115_overlay import init_map
    z = np.load(C.PROCESSED / "st4_cell_daily.npz")
    idx = {int(v): i for i, v in enumerate(z["dates"])}
    q = z["q"]
    q2 = q2_filled()
    inits = sorted(set(init_map().values()) | {int(f"{dt.date(2026, 10, 14) + dt.timedelta(days=k):%Y%m%d}") for k in range(42)})
    out = {}
    for i in inits:
        g = r3_grid(dt.date(i // 10000, i // 100 % 100, i % 100), idx, q, q2)
        if g is not None:
            out[f"{i}_r3"] = g
    np.savez_compressed(OUT, **out)
    print(f"{OUT}: {len(out)} of {len(inits)} inits")


if __name__ == "__main__":
    main()
