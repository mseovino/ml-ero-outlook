"""v1.4 inputs (VALIDATION.md section 19): rainfall-rate and local-extremity features from AIGEFS and GEFS members.

For each 00Z init 2025-07-02 .. 2026-10-06 and Days 1-5 -> data/processed/v14_inputs/<init>.npz ('<day>_<feature>').
Thresholds: forward empirical 5-yr ARI from Stage IV through 2024-05-31 (never saw the test years).
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import aiens, config as C, features3, gefs, grid

OUT = C.PROCESSED / "v14_inputs"
OUT.mkdir(parents=True, exist_ok=True)
ARI = C.PROCESSED / "stage4" / "ari5_empirical_forward_fit20240531.npz"
FEATS = ["ag_peak6", "ag_p6gt1", "ag_p6gt2", "ag_conc", "ag_pari6", "ag_pari24",
         "gf_peak6", "gf_p6gt1", "gf_p6gt2", "gf_conc", "gf_pari6", "gf_pari24", "ante_x_agp6"]
NMAX = ["ag_p6gt1", "ag_pari6", "ag_pari24", "gf_pari6"]
_W = {}


def _init():
    with np.load(ARI) as z:
        _W["ari6"] = features3._to_grid(z["q6"].astype(np.float32))[0]
        _W["ari24"] = features3._to_grid(z["q24"].astype(np.float32))[0]


def member_stats(m6, prefix):
    """m6: (members, 4, NY, NX) 6-h amounts in mm for the ERO day."""
    peak, tot = m6.max(1), m6.sum(1)
    conc = np.where(tot > 12.7, peak / np.maximum(tot, 1e-6), np.nan)
    a6, a24 = _W["ari6"], _W["ari24"]
    return {f"{prefix}_peak6": peak.mean(0) / 25.4, f"{prefix}_p6gt1": (peak > 25.4).mean(0),
            f"{prefix}_p6gt2": (peak > 50.8).mean(0), f"{prefix}_conc": np.nanmean(conc, 0),
            f"{prefix}_pari6": np.where(np.isfinite(a6), (peak > a6).mean(0), np.nan),
            f"{prefix}_pari24": np.where(np.isfinite(a24), (tot > a24).mean(0), np.nan)}


def window(arr, fhrs, day):
    fh = list(fhrs)
    win = C.day_fhrs(int(day))
    if not all(h in fh for h in win):
        return None
    return np.nan_to_num(arr[:, [fh.index(h) for h in win]].astype(np.float32))


def one(init):
    p = OUT / f"{init:%Y%m%d}.npz"
    if p.exists():
        return "exists"
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    ap = aiens.path("aigefs", init)
    ag = np.load(ap) if ap.exists() else None
    try:
        c = gefs.load_cycle(init, ext=True)
    except FileNotFoundError:
        c = None
    ante = features3.antecedent_stage4(init.date())["st4_q72_mean"] / 25.4
    out = {}
    for day in (1, 2, 3, 4, 5):
        F = {}
        w = window(ag["mem_apcp"], ag["fhrs"], day) if ag is not None else None
        F.update(member_stats(w, "ag") if w is not None else {k: nan for k in FEATS if k.startswith("ag_")})
        w = window(c["mem_apcp"], c["fhrs"], day) if c is not None else None
        F.update(member_stats(w, "gf") if w is not None else {k: nan for k in FEATS if k.startswith("gf_")})
        F["ante_x_agp6"] = np.nan_to_num(ante) * np.nan_to_num(F["ag_p6gt1"])
        for k in NMAX:
            F[k + "_nmax"] = np.where(np.isnan(F[k]), np.nan, ndi.maximum_filter(np.nan_to_num(F[k], nan=-1), 5,
                                                                                 mode="nearest"))
        for k, v in F.items():
            out[f"{day}_{k}"] = np.asarray(v, np.float32)
    tmp = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(p)
    return "ok" if ag is not None else "no_aigefs"


if __name__ == "__main__":
    d0, d1 = dt.date(2025, 7, 2), dt.date(2026, 10, 6)
    inits = [dt.datetime(d.year, d.month, d.day) for d in (d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1))]
    with ProcessPoolExecutor(4, initializer=_init) as ex:
        res = list(ex.map(one, inits))
    print({r: res.count(r) for r in set(res)})
    print("== DONE v14 inputs", flush=True)
