"""Raw (undilated) observed 100-yr hit cells per day, 2002-07-01..2025-12-31: Stage IV cell max (24 h or 6 h) >= Atlas 14
100-yr, land cells. Lets any target radius be derived without re-reading Stage IV (Model B v0.4 prep).
    python -m scripts.modelb_rawhits     -> data/processed/modelb_rawhits_2002_2025.npz (valid, hit_valid, hit_cell)
"""
import datetime as dt

import numpy as np

from ero import atlas14, config as C, features3, grid, stage4

OUT = C.PROCESSED / "modelb_rawhits_2002_2025.npz"


def main():
    a14, L = atlas14.load(), grid.land_mask()
    valid, hv, hc = [], [], []
    d = dt.date(2002, 7, 1)
    while d <= dt.date(2025, 12, 31):
        x = stage4.load_day(d)
        if x is not None:
            q24 = features3._to_grid(x[0].astype(np.float32))[1]
            q6 = features3._to_grid(x[1].astype(np.float32))[1]
            with np.errstate(invalid="ignore"):
                hit = L & ((q24 >= a14["ari100_24h"]) | (q6 >= a14["ari100_6h"]))
            v = int(f"{d:%Y%m%d}")
            valid.append(v)
            k = np.flatnonzero(hit)
            hv.append(np.full(len(k), v)); hc.append(k)
        d += dt.timedelta(days=1)
    np.savez_compressed(OUT, valid=np.array(valid), hit_valid=np.concatenate(hv), hit_cell=np.concatenate(hc))
    print(f"saved {OUT}: {len(valid)} days, {sum(len(k) for k in hc)} hit cells", flush=True)


if __name__ == "__main__":
    main()
