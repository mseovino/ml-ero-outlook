"""Section 49b (U+06): the v1.2 Day 1 design from the 06Z cycle - the frozen v1.0 base (scripts/predict_base_2026.py,
plan v10) run on the 06Z GEFS with the Day 1 window shifted 6 h (f06-f30), smoothed exactly as fit_v12.load does
(verify.smooth_oof), and the v1.2 AI / GEFS-agreement fields from the 06Z AIGEFS, the 06Z AIFS ENS ep (Day 1 window =
its steps 12-36, 18Z-18Z, as pre-registered) and the 06Z GEFS. Cached per init in data/processed/update16_06/.
    V2A_TAG=2run python -m scripts.update16_06      (build the cache; resumable)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid, stack

OUT = C.PROCESSED / "update16_06"
SHIFT = 6


def _patch():
    orig = C.day_fhrs
    if getattr(C, "_shifted06", False):
        return
    C.day_fhrs = lambda day: [h - SHIFT for h in orig(day)]
    C._shifted06 = True


def build(inits):
    from ero import verify
    from scripts.predict_base_2026 import PLAN, _init_worker, one
    _patch()
    _init_worker(PLAN["v10"])
    OUT.mkdir(exist_ok=True)
    for k, s in enumerate(inits, 1):
        out = OUT / f"{s}.npz"
        if out.exists():
            continue
        d = dt.datetime.strptime(str(s), "%Y%m%d")
        init = d.replace(hour=6)
        try:
            rows = one(init)
            rows = rows[rows.day == 1].reset_index(drop=True)
            rows["init"] = int(s)
            sm = verify.smooth_oof(rows)
            base = np.full((grid.NY, grid.NX), np.nan, np.float32)
            base[rows.iy.values, rows.ix.values] = sm
            f = stack.v12_fields(init, 1)
            np.savez_compressed(out, base=base, **{k2: np.asarray(v, np.float32) for k2, v in f.items()})
            st = "ok"
        except Exception as e:
            st = f"FAILED {str(e)[:120]}"
        if k % 25 == 0 or st != "ok":
            print(f"[{k}/{len(inits)}] {s} {st}", flush=True)
    print("== update16_06 cache done", flush=True)


def matrix_06(df, X12):
    """X12 (v1.2 design + add-on columns, as in fit_v20) with the Day 1 rows' v1.2 design replaced by the 06Z one
    where the cache exists; other rows unchanged."""
    X = X12.copy()
    nv = len(stack.V12_FEATS)
    d1 = np.flatnonzero((df.day == 1).to_numpy())
    n = 0
    for init, j in df.iloc[d1].groupby("init").indices.items():
        p = OUT / f"{init}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        rows = d1[j]
        iy, ix = df.iy.values[rows], df.ix.values[rows]
        fields = {k: z[k][iy, ix] for k in stack.V12_FEATS if k != "base"}
        X[rows, :nv] = stack.v12_design(np.nan_to_num(z["base"][iy, ix]), fields)
        n += len(rows)
    print(f"U+06 design: {n} of {len(d1)} Day 1 rows from the 06Z cycle", flush=True)
    return X


if __name__ == "__main__":
    from scripts import fit_v12
    df, _ = fit_v12.load("v10")
    build(sorted(df.init.unique().tolist()))
