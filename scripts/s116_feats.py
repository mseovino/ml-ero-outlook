"""Section 116 inputs per (00Z init, lead day): rel = AIGEFS member-mean 24-h QPF / q2 (2-yr daily cell-mean
Stage IV, nearest-cell fill where Stage IV is too sparse) and e25 = AIFS ENS P(24-h > 25 mm); NaN where missing.
    python -m scripts.s116_feats   -> data/processed/s116_feats.npz (keys "<init>_<day>_rel", "<init>_<day>_e25")
"""
import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid, stack

OUT = C.PROCESSED / "s116_feats.npz"


def q2_filled():
    q2 = np.load(C.PROCESSED / "st4_q2_cellmean.npz")["q2"]
    bad = ~np.isfinite(q2) | (q2 <= 1)
    idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return q2[tuple(idx)]


def grids(init, day, q2):
    f = stack.ai_fields(init, day)
    rel = np.clip(f["aigefs_mean"] * 25.4 / q2, 0, 5) if "aigefs_mean" in f else None
    return rel, f.get("aifsens_ep_p25")


def main():
    from scripts.s115_overlay import init_map
    q2 = q2_filled()
    inits = sorted(set(init_map().values()))
    inits += [int(f"{dt.date(2026, 10, 14) + dt.timedelta(days=k):%Y%m%d}") for k in range(42)]
    out = {}
    for i in sorted(set(inits)):
        t = dt.datetime.strptime(str(i), "%Y%m%d")
        for d in range(1, 6):
            rel, e25 = grids(t, d, q2)
            if rel is not None:
                out[f"{i}_{d}_rel"] = rel.astype(np.float32)
            if e25 is not None:
                out[f"{i}_{d}_e25"] = np.asarray(e25, np.float32)
    np.savez_compressed(OUT, **out)
    n = len({k[:8] for k in out})
    print(f"{OUT}: {len(out)} grids over {n} inits")


if __name__ == "__main__":
    main()
