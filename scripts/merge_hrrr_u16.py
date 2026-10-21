"""Section 49: HRRR files for the 16Z update = the archived 06Z run (data/processed/hrrr) + the 12Z run
(data/processed/hrrr_12), same layout as the live informal update writes -> data/processed/hrrr_u16/hrrr_d1_<D>.npz.
    python -m scripts.merge_hrrr_u16
"""
import datetime as dt

import numpy as np

from ero import config as C

A, B, OUT = C.PROCESSED / "hrrr", C.PROCESSED / "hrrr_12", C.PROCESSED / "hrrr_u16"


def main():
    OUT.mkdir(exist_ok=True)
    n = skip = 0
    for pb in sorted(B.glob("hrrr_d1_*.npz")):
        d = dt.datetime.strptime(pb.stem[-8:], "%Y%m%d").date()
        pa, po = A / pb.name, OUT / pb.name
        if po.exists() or not pa.exists():
            skip += 1
            continue
        za, zb = np.load(pa), np.load(pb)
        r06 = f"{d:%Y%m%d}06"
        if f"{r06}_mean" not in za.files:
            skip += 1
            continue
        out = {f"{r06}_mean": za[f"{r06}_mean"], f"{r06}_max": za[f"{r06}_max"]}
        out.update({k: zb[k] for k in zb.files if k.endswith(("_mean", "_max"))})
        miss06 = int(np.isnan(za[f"{r06}_mean"].astype(np.float32)).all(axis=(1, 2)).sum())
        np.savez_compressed(po, missing=int(zb["missing"]) + miss06, **out)
        n += 1
    print(f"merged {n}, skipped {skip}")


if __name__ == "__main__":
    main()
