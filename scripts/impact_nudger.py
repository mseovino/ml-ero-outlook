"""Stage-2 impact nudger (VALIDATION.md 152 / 155): a LightGBM correction to the Candidate C logit of the impact-scale
calibration, Days 1-3, applied only on valid months in nudger.json "apply_months" (Jun-Sep) and only when
models/impact_nudger/ENABLE exists. Three seeds, each with its own isotonic map; the output is their mean.
Inputs per init (all from the 00Z run or earlier): ingredient fields (scripts/ne_fix, data/processed/ingr_inputs),
v2.0 inputs (AIFS / AIGEFS / HRRR / FFG), ECMWF HRES and ENS MU CAPE from the previous 12Z run (scripts/ecmwf_cape,
scripts/ecmwf_ens_cape), and six columns of the live v2.0 U2 design (saved by live_v20 as nudger_u2_day<d>.npz).
Missing inputs stay NaN (LightGBM's missing branch), as in training.
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

DIR = C.MODELS / "impact_nudger"
EXTRA = ["cl_speed", "corfidi", "llj_speed", "rain_motion", "peak_frac", "comb_cape_max", "ec_ens_cape_mean", "pwat_mean",
         "aifs_tot_n7max", "aifs_axis_focus_24h", "aifs_axis_focus_6h", "aifs_minus_ag_qpf24h", "aifs_24h_to_ffg6", "ffg6",
         "aifs_pk6_x_logcape", "r_aifs_pk6_x_pwat", "hrrr_minus_aifs_24h"]
U2 = ["r_hrrr_pk1", "r_hrrr_pk3", "r_aifs_pk6", "r_ag_pk6", "aifsens_ep_p50", "aigefs_std"]
NAN = lambda: np.full((grid.NY, grid.NX), np.nan, np.float32)
sig = lambda z: 1 / (1 + np.exp(-z))


def enabled(valid_month, d=DIR):
    if not (d / "ENABLE").exists() or not (d / "nudger.json").exists():
        return False
    return valid_month in json.loads((d / "nudger.json").read_text())["apply_months"]


def extra_grids(day, v20, ingr, ec, ece, ag_mean_in):
    """The 17 EXTRA features as (NY, NX) grids, computed exactly as the training cache (Antigravity build_d13_cache).
    v20 / ingr / ec / ece: npz-like objects or None; ag_mean_in: AIGEFS 24-h mean (in) grid or None."""
    g = lambda f, k: f[k].astype(np.float32) if (f is not None and k in f.files) else None
    F = {k: NAN() for k in EXTRA}
    a24, a6, ffg6 = g(v20, f"{day}_aifs_tot"), g(v20, f"{day}_aifs_pk6"), g(v20, f"{day}_ffg6")
    for k in ("cl_speed", "corfidi", "llj_speed", "rain_motion", "peak_frac", "pwat_mean"):
        x = g(ingr, f"{day}_{k}")
        if x is not None:
            F[k] = x
    cape = g(ingr, f"{day}_cape_max")
    ecc = g(ec, f"{day}_ec_cape_max")
    comb = np.fmax(cape if cape is not None else NAN(), ecc if ecc is not None else NAN())
    F["comb_cape_max"] = comb
    x = g(ece, f"{day}_ens_mean")
    if x is not None:
        F["ec_ens_cape_mean"] = x
    if a24 is not None:
        c = np.nan_to_num(a24, nan=0.0)
        F["aifs_tot_n7max"] = ndi.maximum_filter(c, size=7, mode="nearest")
        F["aifs_axis_focus_24h"] = np.where(np.isfinite(a24), c / np.maximum(ndi.uniform_filter(c, size=7, mode="nearest"), 2.5), np.nan)
        if ag_mean_in is not None:
            F["aifs_minus_ag_qpf24h"] = a24 / 25.4 - ag_mean_in
        if day == 1:
            h = g(v20, "1_hrrr_tot")
            if h is not None:
                F["hrrr_minus_aifs_24h"] = (h - a24) / 25.4
        if ffg6 is not None:
            F["aifs_24h_to_ffg6"] = a24 / np.maximum(ffg6, 5.0)
    if a6 is not None:
        c6 = np.nan_to_num(a6, nan=0.0)
        F["aifs_axis_focus_6h"] = np.where(np.isfinite(a6), c6 / np.maximum(ndi.uniform_filter(c6, size=7, mode="nearest"), 1.5), np.nan)
    if ffg6 is not None:
        F["ffg6"] = ffg6
    a6v = np.maximum(np.nan_to_num(a6 if a6 is not None else NAN(), nan=0.0), 0.0)
    F["aifs_pk6_x_logcape"] = np.log1p(a6v) * np.log1p(np.maximum(np.nan_to_num(comb, nan=0.0), 0.0))
    if a6 is not None and ffg6 is not None:
        r = np.where(np.isfinite(a6) & np.isfinite(ffg6), a6 / np.maximum(ffg6, 1e-3), np.nan)
    else:
        r = NAN()
    pw = F["pwat_mean"]
    F["r_aifs_pk6_x_pwat"] = r * (np.nan_to_num(pw, nan=25.0) / 50.0)
    return {k: np.asarray(v, np.float32) for k, v in F.items()}


def apply(p, z, fac, d30, u, valid_month, day, phys, d=DIR):
    """Nudged calibrated probability for the cells m = isfinite(p) & land.
    p, z, fac, d30, u: 1-D arrays over those cells (first guess, Candidate C logit, office factor, dryness, urban);
    phys: (n, 23) array in EXTRA + U2 order. Returns the 1-D nudged probability (mean of the seeds)."""
    import lightgbm as lgb
    meta = json.loads((d / "nudger.json").read_text())
    lp = np.log(np.clip(p, 1e-3, 0.999) / (1 - np.clip(p, 1e-3, 0.999)))
    cool = np.full(len(p), float(valid_month in (10, 11, 12, 1, 2, 3, 4, 5)), np.float32)
    X = np.column_stack([z, lp, p, u, d30, fac, cool, phys]).astype(np.float32)
    out = []
    for s, sm in meta["days"][str(day)]["seeds"].items():
        b = lgb.Booster(model_file=str(d / sm["booster"]))
        raw = sig(z + b.predict(X, raw_score=True))
        out.append(np.interp(raw, sm["iso_x"], sm["iso_y"]))
    return np.mean(out, 0)


def live_cal(init, probs, valid_of, d30, run_dir, d=DIR):
    """{day: nudged calibrated grid} for the Days 1-3 of one live init (str YYYYMMDD) whose valid month is enabled,
    plus a status dict. Days not enabled, or any failure, are left out (the caller then uses Candidate C)."""
    import datetime as dt
    from ero import stack
    from scripts.impact_overlay import L, _feats, _strata_grid
    model = json.loads((C.MODELS / "impact_overlay.json").read_text())
    out, st = {}, {}
    days = [k for k in (1, 2, 3) if k in probs and enabled(valid_of[k] // 100 % 100, d)]
    if not days:
        return out, st
    d0 = dt.datetime.strptime(init, "%Y%m%d")
    for mod in ("ecmwf_cape", "ecmwf_ens_cape"):   # previous 12Z run; quick no-op when the file exists
        try:
            __import__(f"scripts.{mod}", fromlist=["one"]).one(d0.date())
        except Exception as e:
            st[mod] = f"failed ({str(e)[:80]})"
    try:   # ingredient fields (also built by the dormant section 55b path; built here when absent)
        from scripts.ne_fix import OUT_DIR as INGR, build_one
        if not (INGR / f"{init}.npz").exists():
            build_one(int(init))
    except Exception as e:
        st["ingr_build"] = f"failed ({str(e)[:80]})"
    ld = lambda sub: np.load(C.PROCESSED / sub / f"{init}.npz") if (C.PROCESSED / sub / f"{init}.npz").exists() else None
    v20 = ld("v20_inputs_live_2run") or ld("v20_inputs_live")
    ingr, ec, ece = ld("ingr_inputs"), ld("ec_cape"), ld("ec_ens_cape")
    st["inputs"] = {k: v is not None for k, v in (("v20", v20), ("ingr", ingr), ("ec_cape", ec), ("ec_ens_cape", ece))}
    if not all(st["inputs"].values()):   # section 155 check: without ECMWF CAPE the nudger drops ~3/4 of its MDT and without
        st["fallback"] = "required input missing: Candidate C"   # the ingredients it triples MDT -> keep Candidate C
        st["days"] = []
        return out, st
    U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
    fac = np.array(model["cell_factor"], float).reshape(grid.NY, grid.NX)
    regs = np.array(model["cell_region"], object).reshape(grid.NY, grid.NX)
    d30g = np.nan_to_num(d30)
    for day in days:
        try:
            p = probs[day].astype(np.float32)
            m = np.isfinite(p) & L
            ag = stack.ai_fields(d0, day).get("aigefs_mean")
            F = extra_grids(day, v20, ingr, ec, ece, ag)
            bad = [k for k in ("ec_ens_cape_mean", "pwat_mean", "cl_speed", "aifs_tot_n7max") if np.isnan(F[k][m]).mean() > 0.5]
            if bad:   # a required field mostly missing for this day: Candidate C for this day
                st.setdefault("day_fallback", {})[str(day)] = bad
                continue
            fu = run_dir / f"nudger_u2_day{day}.npz"
            if fu.exists():
                with np.load(fu) as zu:
                    u2 = zu["cols"].reshape(grid.NY, grid.NX, -1)[m]
            else:   # no U2 design columns from live_v20 (FFG / urban fallback that day): Candidate C for this day
                st.setdefault("u2_missing", []).append(day)
                continue
            phys = np.hstack([np.column_stack([F[k][m] for k in EXTRA]), u2])
            X = _feats(p[m], U[m], d30g[m], fac[m], _strata_grid(valid_of[day], regs)[m], model["strata"])
            dm = model["days"][str(day)]
            z = X @ np.array(dm["coef"]) + dm["intercept"]
            g = np.full(p.shape, np.nan)
            g[m] = apply(p[m], z, fac[m], d30g[m], U[m], valid_of[day] // 100 % 100, day, phys, d)
            out[day] = g
        except Exception as e:
            st.setdefault("failed", {})[str(day)] = str(e)[:100]
    st["days"] = sorted(out)
    return out, st
