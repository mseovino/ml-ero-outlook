"""Precompute v1.2 inputs (ero/stack.py v12_fields) for every 00Z init 2025-07-02 .. 2026-10-06, Days 1-5.
Writes data/processed/v12_inputs/<init>.npz with arrays '<day>_<feature>' (float16). Resumable."""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, stack

OUT = C.PROCESSED / "v12_inputs"
OUT.mkdir(parents=True, exist_ok=True)


def one(init):
    p = OUT / f"{init:%Y%m%d}.npz"
    if p.exists():
        return init, "exists"
    arrs = {}
    for day in (1, 2, 3, 4, 5):
        for k, v in stack.v12_fields(init, day).items():
            arrs[f"{day}_{k}"] = np.asarray(v, np.float16)
    tmp = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(tmp, **arrs)
    tmp.replace(p)
    miss = {k: bool(arrs[f"1_{k}"][0, 0]) for k in ("aifsens_missing", "aigefs_missing", "gefs_missing")}
    return init, miss


if __name__ == "__main__":
    d0, d1 = dt.date(2025, 7, 2), dt.date(2026, 10, 6)
    inits = [dt.datetime(d.year, d.month, d.day) for d in (d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1))]
    with ProcessPoolExecutor(4) as ex:
        for k, (init, r) in enumerate(ex.map(one, inits), 1):
            if k % 25 == 0 or (isinstance(r, dict) and any(r.values())):
                print(f"[{k}/{len(inits)}] {init:%Y-%m-%d} {r}", flush=True)
    print("== DONE v12 inputs", flush=True)
