"""v2.0 HFA (VALIDATION.md section 54, passed 2026-10-23): extra Stage B columns - HRRR placement (H, Day 1), low-end FFG
(F, Days 1-3), forecast antecedent (A, Days 2-3). grid_columns() is the single definition used by the backtest
(scripts/new_inputs54.py via extra_columns), the final fit and the live run (scripts/live_v20.py), so the transforms
cannot drift.
    V2A_TAG=2run python -m scripts.hfa fit      -> models/stack_v20_hfa_2run.json (+ data/processed/hfa_oof.npz)
    V2A_TAG=2run python -m scripts.hfa maps     -> models/lowrate_cal_hfa.json (R-east + 36c maps refit on HFA)
    V2A_TAG=2run python -m scripts.hfa fit_ens / maps_ens  -> the section 55b seasonal stack (HFA + ECMWF ENS instability,
        models/stack_v20_hfa_ens_2run.json) and its maps (models/lowrate_cal_hfa_ens.json); used on the valid months in
        models/V20_SEASONAL.json (Jun-Sep)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import hashlib
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

NAMES = ["h_hrrr_tot_n3", "h_d_hrrr_gefs", "h_d_hrrr_gefs_n3", "f_ffg1_q05", "f_ffg3_q05", "f_r_aifs_pk6_q05",
         "f_r_hrrr_pk1_q05", "a_gefs_prev", "a_gefs_prev_n3", "a_aifs_prev"]
MODEL = C.MODELS / "stack_v20_hfa_2run.json"
MAPS = C.MODELS / "lowrate_cal_hfa.json"
OOF = C.PROCESSED / "hfa_oof.npz"
MODEL_ENS = C.MODELS / "stack_v20_hfa_ens_2run.json"
MAPS_ENS = C.MODELS / "lowrate_cal_hfa_ens.json"
OOF_ENS = C.PROCESSED / "hfa_ens_oof.npz"
MODEL_U = C.MODELS / "stack_v20_hfa_u_2run.json"  # section 56: HFA + U2 urban columns
MAPS_U = C.MODELS / "lowrate_cal_hfa_u.json"
OOF_U = C.PROCESSED / "hfa_u_oof.npz"
URBAN_NAMES = ["u_frac", "u_frac_n3", "u_x_r_aifs_pk6", "u_x_r_ag_pk6"]
MODEL_RQ = C.MODELS / "stack_v20_hfa_u_rq_2run.json"  # section 117 Q1: HFA + U2 + climatology-relative AIGEFS QPF
MAPS_RQ = C.MODELS / "lowrate_cal_hfa_u_rq.json"
OOF_RQ = C.PROCESSED / "hfa_u_rq_oof.npz"
RQ_NAMES = ["rq_ag", "rq_ag_missing"]
Q2_FILE = C.PROCESSED / "st4_q2_filled.npz"  # static: 2-yr daily Stage IV cell-mean (section 116.1), nearest-cell filled


def q2_grid():
    if not Q2_FILE.exists():
        from scripts.s116_feats import q2_filled
        np.savez_compressed(Q2_FILE, q2=q2_filled().astype(np.float32))
    return np.load(Q2_FILE)["q2"].astype(np.float64)


def rel_from_fields(aigefs_mean_in, q2):
    """Section 117 Q1 columns (n, 2) from the AIGEFS member-mean 24-h QPF (inches; NaN = missing) on the same cells."""
    rel = np.clip(np.asarray(aigefs_mean_in, np.float64) * 25.4 / q2, 0, 5)
    return np.column_stack([np.log1p(np.nan_to_num(rel, nan=0.0)), (~np.isfinite(rel)).astype(float)]).astype(np.float32)


def rq_columns(init, day):
    """Live: (NY*NX, 2) Q1 columns for one 00Z init / lead day (AIGEFS via ero.stack.ai_fields, as the backtest)."""
    from ero import stack
    f = stack.ai_fields(init, day)
    am = f.get("aigefs_mean")
    if am is None:
        am = np.full((grid.NY, grid.NX), np.nan)
    return rel_from_fields(am.ravel(), q2_grid().ravel())


def urban_columns(iy, ix, r_aifs_pk6, r_ag_pk6):
    """(n, 4) section 56 U2 columns for cells (iy, ix); r_* = the clipped v2.0 Stage B columns (scripts/fit_v20.columns)."""
    from scripts.urban_grid import load
    uf, un = load()
    u, u3 = uf[iy, ix].astype(np.float32), un[iy, ix].astype(np.float32)
    return np.column_stack([u, u3, u * r_aifs_pk6, u * r_ag_pk6]).astype(np.float32)
SEASONAL = C.MODELS / "V20_SEASONAL.json"  # {"months": [6, 7, 8, 9], "stack": ..., "lowrate": ..., "section": "55b"}


def seasonal(valid):
    """The seasonal config if it applies to this valid date (by valid month), else None."""
    if not SEASONAL.exists():
        return None
    cfg = json.loads(SEASONAL.read_text())
    return cfg if valid.month in cfg["months"] else None


def grid_columns(day, v20, sev5, ffgq):
    """(NY*NX, 10) float32. v20 / sev5 / ffgq: getters key -> (NY, NX) array or None (v2.0 inputs file with
    "<day>_<name>" keys, sev5_inputs, ffg_q05)."""
    n = grid.NY * grid.NX
    M = np.zeros((n, len(NAMES)), np.float32)
    l1 = lambda mm: np.log1p(np.maximum(np.nan_to_num(mm), 0) / 25.4)
    col = lambda name, a: M.__setitem__((slice(None), NAMES.index(name)), np.asarray(a, np.float32).ravel())
    if day == 1:
        ht, gm = v20("1_hrrr_tot"), sev5("1_g5_mean24_in")
        if ht is not None:
            lh = l1(ht)
            col("h_hrrr_tot_n3", ndi.maximum_filter(lh, size=3))
            if gm is not None:
                dd = lh - np.log1p(np.maximum(np.nan_to_num(gm), 0))
                col("h_d_hrrr_gefs", dd)
                col("h_d_hrrr_gefs_n3", ndi.maximum_filter(dd, size=3))
    f1, f3, f6 = ffgq("ffg1_q05"), ffgq("ffg3_q05"), ffgq("ffg6_q05")
    if f1 is not None:
        col("f_ffg1_q05", l1(f1))
        col("f_ffg3_q05", l1(f3))
        pk6 = v20(f"{day}_aifs_pk6")
        if pk6 is not None:
            col("f_r_aifs_pk6_q05", np.clip(np.nan_to_num(pk6 / np.where(f6 > 0, f6, np.nan)), 0, 5))
        if day == 1:
            pk1 = v20("1_hrrr_pk1")
            if pk1 is not None:
                col("f_r_hrrr_pk1_q05", np.clip(np.nan_to_num(pk1 / np.where(f1 > 0, f1, np.nan)), 0, 5))
    if day in (2, 3):
        gp, ap = sev5(f"{day - 1}_g5_mean24_in"), v20(f"{day - 1}_aifs_tot")
        if gp is not None:
            lg = np.log1p(np.maximum(np.nan_to_num(gp), 0))
            col("a_gefs_prev", lg)
            col("a_gefs_prev_n3", ndi.maximum_filter(lg, size=3))
        if ap is not None:
            col("a_aifs_prev", l1(ap))
    return M


def getter(path):
    z = np.load(path) if path is not None and path.exists() else None
    return lambda k: z[k].astype(float) if z is not None and k in z.files else None


def extra_columns(df, v20_dir=None):
    """Backtest rows (aligned with df) of the 10 HFA columns."""
    from scripts import fit_v20
    v20_dir = v20_dir or C.PROCESSED / f"v20_inputs{fit_v20.SFX}"
    M = np.zeros((len(df), len(NAMES)), np.float32)
    for init, idx in df.groupby("init").indices.items():
        g20, g5 = getter(v20_dir / f"{init}.npz"), getter(C.PROCESSED / "sev5_inputs" / f"{init}.npz")
        gq = getter(C.PROCESSED / "ffg_q05" / f"ffg_{init}.npz")
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows = idx[j]
            G = grid_columns(int(day), g20, g5, gq)
            M[rows] = G[df.iy.values[rows] * grid.NX + df.ix.values[rows]]
    return M


Q05_OVER_MEDIAN = 0.84  # typical 5th percentile / median of the 5-km FFG in a cell (backtest, 1-h and 3-h)


def live_columns(init, day, v20_file):
    """Live: (columns, status) for one init/day; builds the GEFS sev5 inputs and the FFG 5th percentile when missing.
    If the 00Z FFG mosaic is unavailable, the cell-median FFG of the v2.0 inputs x 0.84 stands in (zeros would read as
    extremely low FFG); status says which was used."""
    from scripts import build_sev5_inputs as S5, build_sev_inputs as B, ffg_q05
    d = init.date()
    s5 = C.PROCESSED / "sev5_inputs" / f"{d:%Y%m%d}.npz"
    sev5_err = None
    if not s5.exists():
        try:
            if not B._A:  # Atlas 14 grids (as live_modelb.design); missing before 2026-10-24 -> sev5 never built live
                B._init()
            S5.one(d)
        except Exception as e:
            sev5_err = str(e)[:100]
    try:
        q = ffg_q05.q05_for(d)
    except Exception:
        q = None
    g20 = getter(v20_file)
    status = {"ffg_q05": "ok" if q is not None else "median x 0.84",
              "sev5": "ok" if s5.exists() else f"missing ({sev5_err or 'no GEFS cycle'})"}
    if q is not None:
        gq = getter(q)
    else:
        med = {k: g20(f"{day}_{k}") for k in ("ffg1", "ffg3", "ffg6")}
        gq = lambda k: None if med.get(k[:4]) is None else med[k[:4]] * Q05_OVER_MEDIAN
        if med["ffg1"] is None:
            status["ffg_q05"] = "missing (F columns zero)"
    return grid_columns(day, g20, getter(s5), gq), status


def fit(ens=False, urban=False, rq=False):
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    from ero import stack
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)  # official masked UFVS, as the live v2.0
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df), extra_columns(df)])
    model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + fit_v20.NAMES + NAMES, "base": "v10",
             "variant": "v2.0 HFA (section 54): + HRRR placement, low-end FFG, forecast antecedent", "hfa": True, "days": {}}
    if ens:  # section 55b seasonal stack: + ECMWF ENS instability (scripts/fit_v20ec.extra, as the section 48 shadow)
        from scripts.ec_instability import ec_columns
        from scripts.fit_v20ec import NAMES as EC_NAMES, extra
        from scripts.ne_analogs import frame
        fr = frame()
        gf = np.full(len(df), np.nan, np.float32)
        gf[fr.k.values] = fr.cape_max.to_numpy(np.float32)
        X = np.hstack([X, extra("ens", ec_columns(df[["init", "day", "iy", "ix"]], "ens").get, gf)])
        model.update(feats=model["feats"] + EC_NAMES["ens"], ens=True,
                     variant="v2.0 HFA + ECMWF ENS instability (section 55b seasonal stack, Jun-Sep valid days)")
    if urban:  # section 56 U2
        from scripts import fit_v20 as F20
        off = Xc.shape[1] + A.shape[1]
        X = np.hstack([X, urban_columns(df.iy.values, df.ix.values, X[:, off + F20.NAMES.index("r_aifs_pk6")],
                                        X[:, off + F20.NAMES.index("r_ag_pk6")])])
        model.update(feats=model["feats"] + URBAN_NAMES, urban=True,
                     variant="v2.0 HFA + urban (section 56 U2): + HRRR placement, low-end FFG, forecast antecedent, urban fraction")
    if rq:  # section 117 Q1 (requires urban)
        assert urban
        Fz = np.load(C.PROCESSED / "s116_feats.npz")
        am = np.full(len(df), np.nan)
        q2 = q2_grid()
        for (i0, d0), idx in df.groupby(["init", "day"]).indices.items():
            k = f"{i0}_{d0}_rel"
            if k in Fz.files:  # stored as rel = AIGEFS mean (mm) / q2 -> back to inches for rel_from_fields
                am[idx] = Fz[k][df.iy.values[idx], df.ix.values[idx]] * q2[df.iy.values[idx], df.ix.values[idx]] / 25.4
        X = np.hstack([X, rel_from_fields(am, q2[df.iy.values, df.ix.values])])
        model.update(feats=model["feats"] + RQ_NAMES, rq=True,
                     variant="v2.0 HFA + urban + relative QPF (section 117 Q1): + log1p(AIGEFS mean / 2-yr daily Stage IV)")
    oof = z["p_v20"].astype(float).copy()
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        p, _, _, mapping = fit_v20.preds(X, y, df, day, True)
        m = (df.day == day).to_numpy() & np.isfinite(z["p_v20"])
        oof[m] = p[m]
        dd = (df.day == day).to_numpy()
        lr = fit_v20.fit(X[dd], y[dd])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], **mapping}
        print(f"day {day} done", flush=True)
    assert all(len(w["coef"]) == len(model["feats"]) for w in model["days"].values()), "coefficients vs feature names"
    mp, op = (MODEL_ENS, OOF_ENS) if ens else (MODEL_RQ, OOF_RQ) if rq else (MODEL_U, OOF_U) if urban else (MODEL, OOF)
    mp.write_text(json.dumps(model, indent=1), encoding="utf-8")
    np.savez_compressed(op, p_v20=oof)
    print(f"saved {mp} sha256 {hashlib.sha256(mp.read_bytes()).hexdigest()}; out-of-sample v2.0 -> {op}", flush=True)


def maps(ens=False, urban=False, rq=False):
    """Refit the live low-rate maps (R-east regional, section 36b; WEST Oct-May seasonal, section 36c) on the HFA
    out-of-sample v2.0, exactly as scripts/deploy_v2w.py / deploy_s36c.py did on the old v2.0."""
    from scripts.early_detect import CACHE
    from scripts.lowrate_cal import CANDS, K, fit_map, full_maps, regime
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    oof = np.load(OOF_ENS if ens else OOF_RQ if rq else OOF_U if urban else OOF)["p_v20"]
    fr = frame()
    fr["p_v20"] = oof[fr.k.values]
    regional = full_maps(fr)  # official labels, as deployed (R-east)
    yw, _ = truth_labels("ufvs_v2w_masked", np.load(CACHE))
    fw = fr.copy()
    fw["label"] = yw[fw.k.values]
    cool = [10, 11, 12, 1, 2, 3, 4, 5]
    seasonal = {}
    for day in (1, 2, 3):
        d = fw[(fw.day == day) & (fw.p_v20 >= 0.05) & (fw.region == "WEST") & fw.month.isin(cool)]
        d = d[regime(day, d).to_numpy()]
        seasonal[str(day)] = list(fit_map(d.p_v20.values, d.label.values, d.valid.values))
    old = json.loads((C.MODELS / "lowrate_cal.json").read_text())
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    tag = ("55b (refit on HFA + ECMWF ENS, seasonal stack)" if ens else "117 (refit on HFA + urban + relative QPF)" if rq
           else "56 (refit on HFA + urban)" if urban else "54 (refit on HFA)")
    cfg = {**old, "maps": regional, "K": K, "section": f"{tag}: 36b R-east", "deployed_utc": now,
           "seasonal": {"WEST": {**old["seasonal"]["WEST"], "maps": seasonal, "section": f"{tag}: 36c",
                                 "deployed_utc": now}}}
    assert cfg["candidate"] == "R-east" and list(CANDS["R-east"]) == cfg["groups"]
    mp = MAPS_ENS if ens else MAPS_RQ if rq else MAPS_U if urban else MAPS
    mp.write_text(json.dumps(cfg, indent=1))
    print(f"saved {mp} sha256 {hashlib.sha256(mp.read_bytes()).hexdigest()}")
    print("regional: " + "; ".join(f"{k} {a:+.2f},{b:.2f}" for k, (a, b) in regional.items() if k.split('_')[1] in cfg["groups"]))
    print("seasonal WEST: " + "; ".join(f"{k} {a:+.2f},{b:.2f}" for k, (a, b) in seasonal.items()))


if __name__ == "__main__":
    {"fit": fit, "maps": maps, "fit_ens": lambda: fit(True), "maps_ens": lambda: maps(True),
     "fit_u": lambda: fit(urban=True), "maps_u": lambda: maps(urban=True),
     "fit_rq": lambda: fit(urban=True, rq=True), "maps_rq": lambda: maps(urban=True, rq=True)}[sys.argv[1]]()
