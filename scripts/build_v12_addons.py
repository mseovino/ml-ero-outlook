"""Precompute v1.2 add-on inputs (A: precip type / freezing level, B: NHC OFCL track) for 00Z inits
2025-07-02 .. 2026-10-06, Days 1-5 -> data/processed/v12_addons/<init>.npz ('<day>_<feature>', float32)."""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, nhc, stack

OUT = C.PROCESSED / "v12_addons"
OUT.mkdir(parents=True, exist_ok=True)


def one(init):
    p = OUT / f"{init:%Y%m%d}.npz"
    if p.exists():
        return "exists"
    arrs = {}
    for day in (1, 2, 3, 4, 5):
        for k, v in {**stack.ptype_fields(init, day), **nhc.fields(init, day)}.items():
            arrs[f"{day}_{k}"] = np.asarray(v, np.float32)
    tmp = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(tmp, **arrs)
    tmp.replace(p)
    return "tc" if (arrs["1_nhc_dist_km"] < 500).any() or (arrs["3_nhc_dist_km"] < 500).any() else "ok"


if __name__ == "__main__":
    d0, d1 = dt.date(2025, 7, 2), dt.date(2026, 10, 6)
    inits = [dt.datetime(d.year, d.month, d.day) for d in (d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1))]
    nhc.ofcl()
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, inits))
    print({r: res.count(r) for r in set(res)})
    print("== DONE v12 addons", flush=True)
