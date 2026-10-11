"""QC of the v2.0 data pulls (HRRR time-lagged Day 1 set, AIFS Single, FFG).

1. Completeness: HRRR missing hourly fields; AIFS/FFG day coverage.
2. AIFS lead convention: is tp6 at lead L the rain over (L-6, L] ("preceding") or [L, L+6) ("following")? Compare the
   Day 1 window (12Z D .. 12Z D+1) built both ways with Stage IV 24-h totals over CONUS for ~120 random days; the right
   convention must correlate clearly better.
3. HRRR timing: correlation of the HRRR 24-h total (each run) with Stage IV for the same window vs the window shifted
   by +-1 day.
4. Event spot checks: Helene (valid 2024-09-26) and Isaias (valid 2026-10-09) maxima.
    python -m scripts.v2data_qc
"""
import datetime as dt
import glob

import numpy as np

from ero import config as C, grid, stage4
from scripts.check_vday_copies import st4_score  # noqa: F401  (keeps import path consistent)

L = grid.land_mask()
rng = np.random.default_rng(3)


def st4_24h(d):
    x = stage4.load_day(d)
    if x is None:
        return None
    from ero import features3
    g = features3._to_grid(x[0].astype(np.float32))[0]
    return g


def aifs_day1(d, convention):
    p = C.PROCESSED / "aifs_single" / f"aifs_{d:%Y%m%d}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    tp, lead = z["tp6"].astype(np.float32), list(z["lead_h"])
    want = (18, 24, 30, 36) if convention == "preceding" else (12, 18, 24, 30)
    if not all(w in lead for w in want):
        return None
    tot = sum(tp[lead.index(w)] for w in want)
    lat, lon = z["lat"], z["lon"]
    out = np.full(L.shape, np.nan, np.float32)
    for i, la in enumerate(grid.LATS):
        r = np.abs(lat - la) <= 0.125 + 1e-6
        if not r.any():
            continue
        for j, lo in enumerate(grid.LONS):
            c = np.abs(lon - lo) <= 0.125 + 1e-6
            if c.any():
                out[i, j] = np.nanmean(tot[np.ix_(r, c)])
    return out


def corr(a, b):
    m = L & np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 100 else np.nan


def main():
    files = sorted(glob.glob(str(C.PROCESSED / "hrrr" / "hrrr_d1_*.npz")))
    miss = [int(np.load(f)["missing"]) for f in files]
    print(f"HRRR: {len(files)} days; days with any missing hourly field: {sum(m > 0 for m in miss)}; "
          f"total missing {sum(miss)} of {72 * len(files)}")
    print(f"AIFS: {len(glob.glob(str(C.PROCESSED / 'aifs_single' / 'aifs_*.npz')))} inits; "
          f"FFG: {len(glob.glob(str(C.PROCESSED / 'ffg' / 'ffg_*.npz')))} days")
    a_days = sorted(dt.datetime.strptime(f[-12:-4], "%Y%m%d").date() for f in glob.glob(str(C.PROCESSED / "aifs_single" / "aifs_*.npz")))
    pick = sorted(rng.choice(len(a_days), 120, replace=False))
    cp, cf = [], []
    for k in pick:
        d = a_days[k]
        s = st4_24h(d)
        if s is None or np.nanmax(s) < 25:
            continue
        cp.append(corr(aifs_day1(d, "preceding"), s))
        cf.append(corr(aifs_day1(d, "following"), s))
    print(f"AIFS lead convention vs Stage IV (n={len(cp)} days): 'preceding' r {np.nanmean(cp):.3f}, 'following' r "
          f"{np.nanmean(cf):.3f}; preceding better on {100 * np.mean(np.array(cp) > np.array(cf)):.0f}% of days")
    h_days = [dt.datetime.strptime(f[-12:-4], "%Y%m%d").date() for f in files]
    hp = sorted(rng.choice(len(h_days), 120, replace=False))
    r0, rm, rpl = [], [], []
    for k in hp:
        d = h_days[k]
        z = np.load(files[k])
        run = [x for x in z.files if x.endswith("00_mean")]
        if not run:
            continue
        tot = np.nansum(z[run[0]].astype(np.float32), 0)
        s0, sm, sp = st4_24h(d), st4_24h(d - dt.timedelta(days=1)), st4_24h(d + dt.timedelta(days=1))
        if s0 is None or sm is None or sp is None or np.nanmax(s0) < 25:
            continue
        r0.append(corr(tot, s0)); rm.append(corr(tot, sm)); rpl.append(corr(tot, sp))
    print(f"HRRR 00Z run 24-h total vs Stage IV (n={len(r0)}): same window r {np.nanmean(r0):.3f}, day before "
          f"{np.nanmean(rm):.3f}, day after {np.nanmean(rpl):.3f}")
    for d, nm, box in ((dt.date(2024, 9, 26), "Helene", (33, 37, -84, -80)), (dt.date(2026, 10, 9), "Isaias", (29.5, 31.5, -87.5, -84))):
        R = L & (grid.LAT2D >= box[0]) & (grid.LAT2D <= box[1]) & (grid.LON2D >= box[2]) & (grid.LON2D <= box[3])
        s = st4_24h(d)
        line = f"{nm} {d}: Stage IV cell-mean max {np.nanmax(s[R]) if s is not None else float('nan'):.0f} mm"
        a = aifs_day1(d, "preceding")
        if a is not None:
            line += f" | AIFS Day 1 max {np.nanmax(a[R]):.0f} mm"
        hf = C.PROCESSED / "hrrr" / f"hrrr_d1_{d:%Y%m%d}.npz"
        if hf.exists():
            z = np.load(hf)
            for k in [x for x in z.files if x.endswith("_mean")]:
                line += f" | HRRR {k[8:10]}Z max {np.nanmax(np.nansum(z[k].astype(np.float32), 0)[R]):.0f} mm"
        print(line)


if __name__ == "__main__":
    main()
