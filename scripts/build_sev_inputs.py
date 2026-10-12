"""Model B severity inputs (VALIDATION.md section 27) per 00Z init 2021-01-01 .. 2026-10-10, Days 1-5.

Against NOAA Atlas 14 100-yr amounts (A24 = 24 h, A6 = 6 h; mm, 0.5-deg cell means). Keys "<day>_<name>":
  gf_* (GEFS 31 members) and ag_* (AIGEFS 31 members, Jun 2025+):
     p50_24, p100_24 : share of members with 24-h total >= 0.5*A24 / >= A24
     p50_6,  p100_6  : share of members with peak 6-h >= 0.5*A6 / >= A6
     rmax24, rmax6   : max over members of 24-h / A24 and peak 6-h / A6
     mean24_in       : member-mean 24-h total (in)
  hr_* (Day 1 only, HRRR 18Z D-1 + 00Z runs): r24 (mean of runs, 24-h cell-mean / A24), r6 (max of runs, peak 6-h
     cell-mean / A6), rpx24 (max of runs, sum of hourly cell-max / A24)
  5x5 neighbourhood maxima (_n5) of gf_rmax24, gf_rmax6, ag_rmax24, hr_rpx24.
Missing sources are NaN. Output data/processed/sev_inputs/<init>.npz. Resumable, 4 processes.
    python -m scripts.build_sev_inputs
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import aiens, atlas14, config as C, gefs, grid

OUT = C.PROCESSED / "sev_inputs"
OUT.mkdir(parents=True, exist_ok=True)
_A = {}


def _init():
    a = atlas14.load()
    _A["24"], _A["6"] = a["ari100_24h"], a["ari100_6h"]


def window(arr, fhrs, day):
    fh = list(fhrs)
    win = C.day_fhrs(int(day))
    if not all(h in fh for h in win):
        return None
    return np.nan_to_num(arr[:, [fh.index(h) for h in win]].astype(np.float32))


def ens_stats(m6, prefix):
    tot, peak = m6.sum(1), m6.max(1)
    a24, a6 = _A["24"], _A["6"]
    with np.errstate(invalid="ignore", divide="ignore"):
        r24, r6 = tot / a24, peak / a6
    return {f"{prefix}_p50_24": (r24 >= 0.5).mean(0), f"{prefix}_p100_24": (r24 >= 1).mean(0),
            f"{prefix}_p50_6": (r6 >= 0.5).mean(0), f"{prefix}_p100_6": (r6 >= 1).mean(0),
            f"{prefix}_rmax24": np.nanmax(r24, 0), f"{prefix}_rmax6": np.nanmax(r6, 0),
            f"{prefix}_mean24_in": tot.mean(0) / 25.4}


def hrrr_stats(d):
    p = C.PROCESSED / "hrrr" / f"hrrr_d1_{d:%Y%m%d}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    runs = sorted({k[:10] for k in z.files if k.endswith("_mean") and k[8:10] in ("18", "00")})
    r24, r6, rpx = [], [], []
    for r in runs:
        m = np.nan_to_num(z[r + "_mean"].astype(np.float32))
        x = np.nan_to_num(z[r + "_max"].astype(np.float32))
        c = np.cumsum(np.concatenate([np.zeros((1,) + m.shape[1:], np.float32), m]), 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r24.append(m.sum(0) / _A["24"]); r6.append((c[6:] - c[:-6]).max(0) / _A["6"]); rpx.append(x.sum(0) / _A["24"])
    if not runs:
        return None
    return {"hr_r24": np.nanmean(r24, 0), "hr_r6": np.nanmax(r6, 0), "hr_rpx24": np.nanmax(rpx, 0)}


def one(init):
    p = OUT / f"{init:%Y%m%d}.npz"
    if p.exists():
        return "exists"
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    try:
        c = gefs.load_cycle(init, ext=True)
    except FileNotFoundError:
        c = None
    ap = aiens.path("aigefs", init)
    ag = np.load(ap) if ap.exists() else None
    out = {}
    names = ["p50_24", "p100_24", "p50_6", "p100_6", "rmax24", "rmax6", "mean24_in"]
    for day in (1, 2, 3, 4, 5):
        F = {}
        for prefix, src in (("gf", c), ("ag", ag)):
            w = window(src["mem_apcp"], src["fhrs"], day) if src is not None else None
            F.update(ens_stats(w, prefix) if w is not None else {f"{prefix}_{n}": nan for n in names})
        if day == 1:
            h = hrrr_stats(init.date())
            F.update(h if h is not None else {"hr_r24": nan, "hr_r6": nan, "hr_rpx24": nan})
        for k in ("gf_rmax24", "gf_rmax6", "ag_rmax24", "hr_rpx24"):
            if k in F:
                F[k + "_n5"] = np.where(np.isnan(F[k]), np.nan,
                                        ndi.maximum_filter(np.nan_to_num(F[k], nan=-1), 5, mode="nearest"))
        for k, v in F.items():
            out[f"{day}_{k}"] = np.asarray(v, np.float32)
    part = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(part, **out)
    part.replace(p)
    return "ok" if c is not None else "no_gefs"


def main(a=dt.date(2021, 1, 1), b=dt.date(2026, 10, 10)):
    inits = [dt.datetime(x.year, x.month, x.day) for x in (a + dt.timedelta(days=k) for k in range((b - a).days + 1))]
    with ProcessPoolExecutor(4, initializer=_init) as ex:
        res = list(ex.map(one, inits, chunksize=8))
    print({r: res.count(r) for r in set(res)})
    print("== DONE sev inputs", flush=True)


if __name__ == "__main__":
    main()
