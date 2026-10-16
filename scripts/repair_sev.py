"""Repair the Model B severity column of the early-detection cache (bug found 2026-10-16: early_detect.phase_a wrote
severity through positions of the Days 1-3 sub-frame into the full cache, so z["sev"] sat on the wrong rows).

Recomputes severity exactly as the fixed phase_a, checks every other array is untouched, keeps the old cache as
early_detect_preds_sevbug.npz (renamed, not deleted) and writes the repaired cache in its place.
    V2A_TAG=2run python -m scripts.repair_sev
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import json

import numpy as np

from ero import config as C, grid
from scripts.early_detect import CACHE

OLD = C.PROCESSED / "early_detect_preds_sevbug.npz"


def main():
    if OLD.exists():
        raise SystemExit(f"{OLD.name} exists: the cache was already repaired")
    from scripts import live_modelb as LB
    z = np.load(CACHE)
    arrs = {k: z[k] for k in z.files}
    z.close()
    m = json.load(open(C.MODELS / "modelb_v04d_r100_lgbm.json"))
    L = grid.land_mask()
    iy0, ix0 = np.nonzero(L)
    pos = np.full((grid.NY, grid.NX), -1)
    pos[iy0, ix0] = np.arange(len(iy0))
    init, day, iy, ix = arrs["init"], arrs["day"], arrs["iy"], arrs["ix"]
    sev = np.full(len(day), np.nan)
    keys = {}
    for k in np.flatnonzero(day <= 3):
        keys.setdefault((int(init[k]), int(day[k])), []).append(k)
    for n, ((i0, d), rows) in enumerate(sorted(keys.items())):
        rows = np.array(rows)
        try:
            X, siy, six = LB.design(dt.datetime.strptime(str(i0), "%Y%m%d"), d, m["cols"])
        except Exception as e:
            print("severity skipped", i0, d, e, flush=True)
            continue
        s, _ = LB.severity(m, d, X)
        g = np.full((grid.NY, grid.NX), np.nan)
        g[siy, six] = s
        k = pos[iy[rows], ix[rows]]
        ok = k >= 0
        sev[rows[ok]] = s[k[ok]]
        assert np.allclose(sev[rows[ok]], g[iy[rows[ok]], ix[rows[ok]]], equal_nan=True)  # cell-keyed cross-check
        if n % 300 == 0:
            print(f"{n}/{len(keys)}", flush=True)
    old = arrs["sev"]
    print(f"finite old {np.isfinite(old).sum()} new {np.isfinite(sev).sum()}; rows changed "
          f"{int((~np.isclose(old, sev, equal_nan=True)).sum())} of {len(sev)}", flush=True)
    a, b = np.isfinite(old), np.isfinite(sev)
    print(f"old finite on Days 4-5 rows: {int((a & (day >= 4)).sum())}; new: {int((b & (day >= 4)).sum())}", flush=True)
    assert not OLD.exists()
    CACHE.rename(OLD)
    arrs["sev"] = sev
    tmp = CACHE.with_name(CACHE.stem + ".partial.npz")
    np.savez_compressed(tmp, **arrs)
    chk = np.load(tmp)
    for k in arrs:
        if k != "sev":
            assert np.array_equal(chk[k], np.load(OLD)[k], equal_nan=True), k
    chk.close()
    tmp.replace(CACHE)
    print(f"repaired {CACHE}; old kept as {OLD.name}")


if __name__ == "__main__":
    main()
