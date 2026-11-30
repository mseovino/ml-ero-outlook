"""Section 123: T0 cache = the update20 (T1) cache with every GEFS-derived key rebuilt from the 06Z GEFS (windows -6 h);
AI keys (06Z) unchanged. -> data/processed/update20_06/<D>.npz
    V2A_TAG=2run python -m scripts.s123_u06_inputs     (resumable)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import sys

import numpy as np

from ero import config as C, grid
from scripts import update20_inputs as U

OUT = C.PROCESSED / "update20_06"


def one(s):
    from ero import gefs, verify
    from scripts.build_sev_inputs import window
    from scripts.predict_base_2026 import one as base_one
    out = OUT / f"{s}.npz"
    if out.exists():
        return "exists"
    src = U.OUT / f"{s}.npz"
    if not src.exists():
        return "no T1 cache"
    R = dict(np.load(src))
    d = dt.datetime.strptime(str(s), "%Y%m%d")
    i06 = d.replace(hour=6)
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    U._shift(6)
    try:
        try:
            rows = base_one(i06)
        except FileNotFoundError:
            return "no 06Z GEFS"
        rows = rows[rows.day.isin([2, 3])].reset_index(drop=True)
        rows["init"] = int(s)
        sm = verify.smooth_oof(rows)
        for day in (2, 3):
            b = nan.copy()
            m = (rows.day == day).to_numpy()
            b[rows.iy.values[m], rows.ix.values[m]] = sm[m]
            R[f"{day}_base"] = b
        c = gefs.load_cycle(i06, ext=False)
        fh = list(c["fhrs"])
        for day in U.DAYS:
            win = C.day_fhrs(day)
            if not all(h in fh for h in win):
                return f"06Z GEFS lacks Day {day} hours"
            wi = [fh.index(h) for h in win]
            f = lambda k: np.nan_to_num(c[k].astype(np.float32))
            R[f"{day}_cape_max"] = f("mean_cape")[wi].max(0)
            R[f"{day}_pwat_mean"] = f("mean_pwat")[wi].mean(0)
            w5 = window(c["mem_apcp"][:5], fh, day)
            R[f"{day}_g5_mean24_in"] = w5.sum(1).mean(0) / 25.4 if w5 is not None else nan
            if day in (2, 3):
                q = np.nan_to_num(c["mem_apcp"][:, wi].astype(np.float32)).sum(1)
                R[f"{day}_gefs_agree"] = (q > 25.4).mean(0)
    finally:
        U._shift(0)
    OUT.mkdir(exist_ok=True)
    part = out.with_name(out.stem + ".partial.npz")
    np.savez_compressed(part, **{k: np.asarray(v, np.float32) for k, v in R.items()})
    part.replace(out)
    return "ok"


def main():
    from scripts.predict_base_2026 import PLAN, _init_worker
    _init_worker(PLAN["v10"])
    res = {}
    for p in sorted(U.OUT.glob("*.npz")):
        s = p.stem
        try:
            r = one(s)
        except Exception as e:
            U._shift(0)
            r = f"FAILED {type(e).__name__}: {str(e)[:100]}"
            print(s, r, flush=True)
        res[r.split(":")[0]] = res.get(r.split(":")[0], 0) + 1
    print(f"== update20_06 {res}", flush=True)


if __name__ == "__main__":
    main()
