"""Section 54 (F): per-cell 5th percentile of the 5-km 1-, 3- and 6-h FFG (00Z mosaic) from the archived raw GRIB
(data/raw/ffg), same cell assignment as ero/ffg.py -> data/processed/ffg_q05/ffg_<YYYYMMDD>.npz (ffg1_q05, ffg3_q05,
ffg6_q05, mm). Resumable.
    python -m scripts.ffg_q05
"""
import datetime as dt

import eccodes
import numpy as np

from ero import config as C, ffg, grid

OUT = C.PROCESSED / "ffg_q05"


def one(raw, out):
    res = {}
    with open(raw, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                step = eccodes.codes_get(h, "stepRange")
                if step not in ffg.DURS:
                    continue
                v = eccodes.codes_get_values(h)
                flat = ffg._cell_index(h)
                ok = (flat >= 0) & (v > 0) & (v < 2000)
                q = np.full(grid.NY * grid.NX, np.nan, np.float32)
                order = np.argsort(flat[ok], kind="stable")
                cells, vals = flat[ok][order], v[ok][order]
                bounds = np.flatnonzero(np.diff(cells)) + 1
                for c, chunk in zip(cells[np.r_[0, bounds]], np.split(vals, bounds)):
                    q[c] = np.percentile(chunk, 5)
                res[ffg.DURS[step] + "_q05"] = q.reshape(grid.NY, grid.NX)
            finally:
                eccodes.codes_release(h)
    if res:
        np.savez_compressed(out, **res)
    return bool(res)


def q05_for(d):
    """Live: the 5th-percentile file for date d (00Z mosaic), built from the raw GRIB (downloaded if needed); None if
    the mosaic is unavailable."""
    OUT.mkdir(exist_ok=True)
    out = OUT / f"ffg_{d:%Y%m%d}.npz"
    if out.exists():
        return out
    raw = ffg.download(dt.datetime(d.year, d.month, d.day, 0))
    if raw is None:
        return None
    from ero.gefs import _ECCODES_LOCK
    with _ECCODES_LOCK:
        ok = one(raw, out)
    return out if ok else None


def main():
    OUT.mkdir(exist_ok=True)
    n = 0
    for raw in sorted(ffg.RAW.glob("5kmffg_*00.grb2")):
        d = raw.stem.split("_")[1][:8]
        out = OUT / f"ffg_{d}.npz"
        if out.exists():
            continue
        n += one(raw, out)
    print(f"built {n}; total {len(list(OUT.glob('ffg_*.npz')))}")


if __name__ == "__main__":
    main()
