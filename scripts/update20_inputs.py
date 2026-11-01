"""Daytime-update test (forecaster's request 2026-11-01; T1 ~16:50Z / T2 ~18:30Z Days 2-3 update): per-init caches of
the Days 2-3 inputs rebuilt from the cycles available at update time, keyed by the 00Z init date D whose Days 2-3 they
replace (same valid days). Each source's day window is the 00Z window moved to that cycle's forecast hours
(12Z: -12 h; 06Z: -6 h), as scripts/update16_06.py does for the 06Z cycle.
  12Z D GEFS (T1, T2): v1.0 base (plan v10, smoothed as fit_v12.load), gefs_agree, GEFS 5-member mean 24-h (antecedent
                       columns), ensemble-mean CAPE max / PW mean (map regime and gate inputs)
  06Z D AIGEFS / AIFS ENS ep (T1, T2; 12Z AIGEFS arrives 19:17Z, 12Z AIFS ENS 20:23Z): v1.2 AI fields, AIGEFS peak 6-h
  AIFS Single: 06Z D (T1) and 12Z D (T2, in by 18:24Z): window total and peak 6-h
  FFG: the 00Z D mosaic (as the 00Z run; FFG changes slowly and there is no 12Z FFG history)
-> data/processed/update20/<D>.npz, keys "<day>_<name>" (and "<day>_aifs_tot_t1/_t2", "<day>_aifs_pk6_t1/_t2").
    V2A_TAG=2run python -m scripts.update20_inputs [START END]       (resumable)
    V2A_TAG=2run python -m scripts.update20_inputs d1 [START END]    (Day 1 16Z option (a) inputs -> update16a/)
    V2A_TAG=2run python -m scripts.update20_inputs d45 [START END]   (Days 4-5 inputs -> update45/: 12Z GEFS d15 base,
        gefs_agree, ext CAPE max, member peak 6-h; 06Z AIFS ENS ep; 00Z AIGEFS (06Z history stops at f90, 12Z arrives
        19:17Z); the EPS is the 00Z D run's file)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid, stack

OUT = C.PROCESSED / "update20"
DAYS = (1, 2, 3)  # Day 1 window of the 12Z / 06Z cycles is only needed for the Day 2 antecedent columns
_ORIG = C.day_fhrs


def _shift(h):
    C.day_fhrs = (lambda day: [x - h for x in _ORIG(day)]) if h else _ORIG


def _aifs(init, days):
    from scripts.build_v20_inputs import AIFS, WIN, aifs_to_grid
    p = AIFS / f"aifs_{init:%Y%m%d%H}.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    lead, tp = list(z["lead_h"]), z["tp6"].astype(np.float32)
    sh = init.hour
    out = {}
    for d in days:
        hrs = [h - sh for h in WIN[d]]
        if not all(h in lead for h in hrs):
            continue
        g = [aifs_to_grid(tp[lead.index(h)], z["lat"], z["lon"]) for h in hrs]
        out[d] = (np.sum(g, 0), np.max(g, 0))
    return out


def one(s):
    from ero import aiens, gefs, verify
    from scripts.predict_base_2026 import one as base_one
    from scripts.build_sev_inputs import window
    out = OUT / f"{s}.npz"
    if out.exists():
        return "exists"
    d = dt.datetime.strptime(str(s), "%Y%m%d")
    i12, i06 = d.replace(hour=12), d.replace(hour=6)
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    R = {}
    # 12Z GEFS
    _shift(12)
    try:
        rows = base_one(i12)
    except FileNotFoundError:
        _shift(0)
        return "no 12Z GEFS"
    rows = rows[rows.day.isin([2, 3])].reset_index(drop=True)
    rows["init"] = int(s)
    sm = verify.smooth_oof(rows)
    for day in (2, 3):
        b = nan.copy()
        m = (rows.day == day).to_numpy()
        b[rows.iy.values[m], rows.ix.values[m]] = sm[m]
        R[f"{day}_base"] = b
    c = gefs.load_cycle(i12, ext=True)
    fh = list(c["fhrs"])
    for day in DAYS:
        win = C.day_fhrs(day)
        wi = [fh.index(h) for h in win]
        f = lambda k: np.nan_to_num(c[k].astype(np.float32))
        R[f"{day}_cape_max"] = f("mean_cape")[wi].max(0)
        R[f"{day}_pwat_mean"] = f("mean_pwat")[wi].mean(0)
        w5 = window(c["mem_apcp"][:5], fh, day)
        R[f"{day}_g5_mean24_in"] = w5.sum(1).mean(0) / 25.4 if w5 is not None else nan
        if day in (2, 3):
            q = np.nan_to_num(c["mem_apcp"][:, wi].astype(np.float32)).sum(1)
            R[f"{day}_gefs_agree"] = (q > 25.4).mean(0)
    # 06Z AI ensembles
    _shift(6)
    for day in (2, 3):
        f = stack.ai_fields(i06, day)
        for k, v in f.items():
            R[f"{day}_{k}"] = np.asarray(v, np.float32)
        p = aiens.path("aigefs", i06)
        R[f"{day}_aigefs_std"] = R[f"{day}_ag_peak6"] = nan
        if p.exists():
            with np.load(p) as z:
                fa = list(z["fhrs"])
                win = C.day_fhrs(day)
                if all(h in fa for h in win):
                    m6 = np.nan_to_num(z["mem_apcp"][:, [fa.index(h) for h in win]].astype(np.float32))
                    R[f"{day}_aigefs_std"] = m6.sum(1).std(0) / 25.4
                    R[f"{day}_ag_peak6"] = m6.max(1).mean(0) / 25.4
    _shift(0)
    # AIFS Single: 06Z (T1), 12Z (T2)
    for tag, ii in (("t1", i06), ("t2", i12)):
        a = _aifs(ii, DAYS)
        for day in DAYS:
            tot, pk = a.get(day, (nan, nan))
            R[f"{day}_aifs_tot_{tag}"], R[f"{day}_aifs_pk6_{tag}"] = tot, pk
    out.parent.mkdir(exist_ok=True)
    part = out.with_name(out.stem + ".partial.npz")
    np.savez_compressed(part, **{k: np.asarray(v, np.float32) for k, v in R.items()})
    part.replace(out)
    return "ok"


OUT16 = C.PROCESSED / "update16a"


def one16(s):
    """Day 1 16Z option (a): the 06Z D GEFS / AIGEFS / AIFS Single Day 1 inputs (window -6 h) -> update16a/<D>.npz
    (the v1.2 design from the 06Z cycle is data/processed/update16_06, section 49b)."""
    from ero import aiens, gefs
    from scripts.build_sev_inputs import window
    out = OUT16 / f"{s}.npz"
    if out.exists():
        return "exists"
    d = dt.datetime.strptime(str(s), "%Y%m%d")
    i06 = d.replace(hour=6)
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    R = {}
    _shift(6)
    try:
        c = gefs.load_cycle(i06, ext=False)
    except FileNotFoundError:
        _shift(0)
        return "no 06Z GEFS"
    fh = list(c["fhrs"])
    wi = [fh.index(h) for h in C.day_fhrs(1)]
    f = lambda k: np.nan_to_num(c[k].astype(np.float32))
    R["1_cape_max"] = f("mean_cape")[wi].max(0)
    R["1_pwat_mean"] = f("mean_pwat")[wi].mean(0)
    w5 = window(c["mem_apcp"][:5], fh, 1)
    R["1_g5_mean24_in"] = w5.sum(1).mean(0) / 25.4 if w5 is not None else nan
    R["1_ag_peak6"] = nan
    p = aiens.path("aigefs", i06)
    if p.exists():
        with np.load(p) as z:
            fa = list(z["fhrs"])
            win = C.day_fhrs(1)
            if all(h in fa for h in win):
                R["1_ag_peak6"] = np.nan_to_num(z["mem_apcp"][:, [fa.index(h) for h in win]].astype(np.float32)).max(1).mean(0) / 25.4
    _shift(0)
    tot, pk = _aifs(i06, (1,)).get(1, (nan, nan))
    R["1_aifs_tot"], R["1_aifs_pk6"] = tot, pk
    out.parent.mkdir(exist_ok=True)
    part = out.with_name(out.stem + ".partial.npz")
    np.savez_compressed(part, **{k: np.asarray(v, np.float32) for k, v in R.items()})
    part.replace(out)
    return "ok"


def main16(a, b):
    res = {}
    for k in range((b - a).days + 1):
        s = f"{a + dt.timedelta(days=k):%Y%m%d}"
        try:
            r = one16(s)
        except Exception as e:
            _shift(0)
            r = f"FAILED {type(e).__name__}: {str(e)[:100]}"
            print(s, r, flush=True)
        res[r] = res.get(r, 0) + 1
    print(f"== update16a inputs {res}", flush=True)


OUT45 = C.PROCESSED / "update45"


def one45(s):
    from ero import aiens, gefs, verify
    from scripts.predict_base_2026 import one as base_one
    out = OUT45 / f"{s}.npz"
    if out.exists():
        return "exists"
    d = dt.datetime.strptime(str(s), "%Y%m%d")
    i12, i06 = d.replace(hour=12), d.replace(hour=6)
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    R = {}
    _shift(12)
    try:
        rows = base_one(i12)
        c = gefs.load_cycle(i12, ext=True)
    except FileNotFoundError:
        _shift(0)
        return "no 12Z GEFS"
    rows = rows[rows.day.isin([4, 5])].reset_index(drop=True)
    if not len(rows):
        _shift(0)
        return "no Days 4-5 rows (12Z extension missing)"
    rows["init"] = int(s)
    sm = verify.smooth_oof(rows)
    fh = list(c["fhrs"])
    for day in (4, 5):
        b = nan.copy()
        m = (rows.day == day).to_numpy()
        b[rows.iy.values[m], rows.ix.values[m]] = sm[m]
        R[f"{day}_base"] = b
        win = C.day_fhrs(day)
        ii = [fh.index(h) for h in win if h in fh]
        R[f"{day}_cape_max"] = np.nan_to_num(c["mean_cape"][ii]).max(0) if ii else nan
        if all(h in fh for h in win):
            m6 = np.nan_to_num(c["mem_apcp"][:, [fh.index(h) for h in win]].astype(np.float32))
            R[f"{day}_gefs_agree"] = (m6.sum(1) > 25.4).mean(0)
            R[f"{day}_gf_peak6"] = m6.max(1).mean(0) / 25.4
        else:
            R[f"{day}_gefs_agree"] = R[f"{day}_gf_peak6"] = nan
    # AIFS ENS ep: 06Z D (its day index = the 06Z run's 24-h windows, as for Days 2-3). AIGEFS: the 00Z D run - the 06Z
    # history stops at f90 and the 12Z run arrives 19:17Z, so Days 4-5 keep the nightly's AIGEFS (stack.ai_fields).
    _shift(0)
    pe = aiens.path("aifsens_ep", i06)
    for day in (4, 5):
        f = stack.ai_fields(d, day)  # 00Z: AIGEFS keys (and ep keys, replaced below)
        if pe.exists():
            with np.load(pe) as z:
                th = list(z["thresholds_mm"])
                for t in (25, 50, 100):
                    f[f"aifsens_ep_p{t}"] = z["prob"][th.index(t), day - 1].astype(np.float32) / 100
            for t in (25, 50, 100):
                k = f"aifsens_ep_p{t}"
                f[k + "_nmax"] = ndi.maximum_filter(f[k], size=5, mode="nearest")
            f["aifsens_missing"] = np.zeros((grid.NY, grid.NX), np.float32)
        else:
            for k in [k for k in f if k.startswith("aifsens")]:
                f[k] = nan if k != "aifsens_missing" else np.ones((grid.NY, grid.NX), np.float32)
        for k, v in f.items():
            R[f"{day}_{k}"] = np.asarray(v, np.float32)
        R[f"{day}_aigefs_std"] = R[f"{day}_ag_peak6"] = nan
        p = aiens.path("aigefs", d)
        if p.exists():
            with np.load(p) as z:
                fa = list(z["fhrs"])
                win = C.day_fhrs(day)
                if all(h in fa for h in win):
                    m6 = np.nan_to_num(z["mem_apcp"][:, [fa.index(h) for h in win]].astype(np.float32))
                    R[f"{day}_aigefs_std"] = m6.sum(1).std(0) / 25.4
                    R[f"{day}_ag_peak6"] = m6.max(1).mean(0) / 25.4
    out.parent.mkdir(exist_ok=True)
    part = out.with_name(out.stem + ".partial.npz")
    np.savez_compressed(part, **{k: np.asarray(v, np.float32) for k, v in R.items()})
    part.replace(out)
    return "ok"


def main45(a, b):
    from scripts.predict_base_2026 import PLAN, _init_worker
    _init_worker(PLAN["v10"])
    res = {}
    for k in range((b - a).days + 1):
        s = f"{a + dt.timedelta(days=k):%Y%m%d}"
        try:
            r = one45(s)
        except Exception as e:
            _shift(0)
            r = f"FAILED {type(e).__name__}: {str(e)[:100]}"
        res[r] = res.get(r, 0) + 1
        if (k + 1) % 50 == 0 or not r.startswith(("ok", "exists")):
            print(f"[{k + 1}] {s} {r}", flush=True)
    print(f"== update45 inputs {res}", flush=True)


def main(a, b):
    from scripts.predict_base_2026 import PLAN, _init_worker
    _init_worker(PLAN["v10"])
    days = [a + dt.timedelta(days=k) for k in range((b - a).days + 1)]
    res = {}
    for k, d in enumerate(days, 1):
        s = f"{d:%Y%m%d}"
        try:
            r = one(s)
        except Exception as e:
            _shift(0)
            r = f"FAILED {type(e).__name__}: {str(e)[:100]}"
        res[r] = res.get(r, 0) + 1
        if k % 25 == 0 or not r.startswith(("ok", "exists")):
            print(f"[{k}/{len(days)}] {s} {r}", flush=True)
    print(f"== update20 inputs {res}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    run = {"d1": main16, "d45": main45}.get(args[0] if args else "", main)
    args = args[1:] if args[:1] in (["d1"], ["d45"]) else args
    a = dt.date.fromisoformat(args[0]) if args else dt.date(2025, 7, 2)
    b = dt.date.fromisoformat(args[1]) if len(args) > 1 else dt.date(2026, 10, 8)
    run(a, b)
