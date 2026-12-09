"""Live v2.0 for one 00Z init (shadow; VALIDATION.md section 26). Writes day{1,2,3}_v20.npz + maps + meta_v20.json.

Steps: HRRR time-lagged set (18Z D-1, 00Z D, 06Z D if fully posted) -> data/processed/hrrr_live; FFG 00Z mosaic;
AIFS Single from ECMWF open data; AIGEFS rate inputs (v1.4 builder, live folder); Stage A probability; Stage B inputs
(same builder and transforms as the backtest); Stage B stack. Variant: "3run" (uses 06Z; falls back to the 2-run
models if any 06Z hour is missing) or "2run" (18Z + 00Z only). Every step's outcome is recorded in the meta file.
    python -m scripts.live_v20 --init 2026-10-09 --out output/v20_shadow/20261009 [--variant 2run]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import aifs_single, config as C, features3, ffg, grid, plot, stack
from scripts import build_v20_inputs as B20
from scripts.fit_v20 import NAMES, columns
from scripts.live_v12 import addon_A
from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows

HRRR_LIVE = C.PROCESSED / "hrrr_live"
V14_LIVE = C.PROCESSED / "v14_live"
VARIANT_FILE = C.MODELS / "V20_VARIANT"  # contains "2run" or "3run"; written once section 26 decides


def load_v20l():
    """v2.0L shadow (VALIDATION.md section 31a): same inputs as v2.0 2-run, LightGBM stack. Switch models/ENABLE_V20L."""
    mp = C.MODELS / "stack_v20l_shadow_2run.json"
    m = json.loads(mp.read_text())
    boosters = {}
    for d, w in m["days"].items():
        fp = C.MODELS / w["lgbm_file"]
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == w["lgbm_sha256"], fp
        boosters[d] = lgb.Booster(model_file=str(fp))
    return m, boosters, hashlib.sha256(mp.read_bytes()).hexdigest()


def models(tag):
    sfx = "_2run" if tag == "2run" else ""
    sel = C.MODELS / "V20_STACK"  # section 36: names the stack to use (e.g. stack_v20_v2w_2run.json) for the 2-run variant
    mb = C.MODELS / (sel.read_text().strip() if tag == "2run" and sel.exists() else f"stack_v20_shadow{sfx}.json")
    ma = C.MODELS / f"v2a_hrrr_lgbm{sfx}.txt"
    return json.loads(mb.read_text()), lgb.Booster(model_file=str(ma)), mb, ma


def fetch_hrrr(d, hdir=None, lags=None):
    """Hourly HRRR for the Day 1 window into HRRR_LIVE (re-fetched each run; returns per-run missing hours).
    lags (hours before 12Z D): default the nightly 18Z/00Z/06Z; the informal 16Z update uses (6, 0) = 06Z and 12Z."""
    from scripts import hrrr_pull
    hdir = hdir or HRRR_LIVE
    hdir.mkdir(parents=True, exist_ok=True)
    saved, saved_lags = hrrr_pull.OUT, hrrr_pull.LAGS
    hrrr_pull.OUT = hdir
    if lags is not None:
        hrrr_pull.LAGS = lags
    try:
        p = hrrr_pull.out_path(d)
        if p.exists():
            p.unlink()  # live copy is always rebuilt (an earlier attempt may have run before 06Z posted)
        hrrr_pull.one_day(d)
    finally:
        hrrr_pull.OUT, hrrr_pull.LAGS = saved, saved_lags
    z = np.load(hdir / f"hrrr_d1_{d:%Y%m%d}.npz")
    return {k[8:10]: int(np.isnan(z[k].astype(np.float32)).all(axis=(1, 2)).sum()) for k in z.files if k.endswith("_mean")}


def stage_a(d, booster, hours, hdir=None):
    from scripts.fit_v2a import day_features
    rows = day_features(d, hours=hours, hrrr_dir=hdir or HRRR_LIVE)
    feats = booster.feature_name()
    p = booster.predict(rows[feats])
    g = np.zeros((grid.NY, grid.NX), np.float32)
    g[rows.iy.values, rows.ix.values] = p
    return g


def run(init, out, variant=None, update=None):
    """update="16z" (informal, 2026-10-21): Day 1 HRRR inputs from the 06Z + 12Z HRRR (in place of 18Z + 00Z), written
    to separate folders (hrrr_u16, v2a_live_2run_u16, v20_inputs_live_2run_u16); everything else from the 00Z run."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    variant = variant or (VARIANT_FILE.read_text().strip() if VARIANT_FILE.exists() else "3run")
    d = init.date()
    s = f"{init:%Y%m%d}"
    meta = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "init": f"{init:%Y-%m-%d %HZ}",
            "variant_requested": variant}
    hdir = C.PROCESSED / "hrrr_u16" if update == "16z" else HRRR_LIVE
    miss = fetch_hrrr(d, hdir, lags=(6, 0) if update == "16z" else None)
    meta["hrrr_missing_hours_by_run"] = miss
    use = "3run" if variant == "3run" and miss.get("06", 24) == 0 and miss.get("00", 24) == 0 and miss.get("18", 24) == 0 \
        else "2run"
    if update == "16z":
        use = "2run"  # models trained on 2 HRRR runs (18Z + 00Z); applied informally to 06Z + 12Z
    if update == "16z" and (miss.get("06", 24) or miss.get("12", 24)):
        meta["warning"] = "06Z/12Z HRRR incomplete; Stage A inputs degraded"
        meta.setdefault("input_warnings", []).append(f"Day 1: {meta['warning']} (missing hours by run {miss})")  # 2026-11-30
    if update is None and (miss.get("00", 24) or miss.get("18", 24)):
        meta["warning"] = "18Z/00Z HRRR incomplete; Stage A inputs degraded"
        # 2026-11-09 audit: run health reads input_warnings only; without this a one-run HRRR day was COMPLETE
        meta.setdefault("input_warnings", []).append(
            f"Day 1: {meta['warning']} (missing hours by run {miss})")
    meta["variant_used"] = use
    hours = ("06", "12") if update == "16z" else ("18", "00", "06") if use == "3run" else ("18", "00")
    mb, booster, mb_path, ma_path = models(use)
    meta["models"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (mb_path, ma_path)}
    meta["ffg"] = "ok" if ffg.process_day(d) else "missing"
    try:
        if os.environ.get("ERO_EARLY"):  # the early run (~05Z) starts before the 00Z AIFS Single is posted (~05:40Z)
            _, meta["aifs_single"] = aifs_single.download_fallback(init)
        else:
            aifs_single.download(init)
            meta["aifs_single"] = "ok"
    except Exception as e:
        meta["aifs_single"] = f"missing ({str(e)[:80]})"
    from scripts import build_v14_inputs as B14
    B14._init()
    saved_b14 = B14.OUT
    B14.OUT = V14_LIVE
    V14_LIVE.mkdir(exist_ok=True)
    try:
        B14.one(init)
    finally:
        B14.OUT = saved_b14
    pa = stage_a(d, booster, hours, hdir)
    sfx = ("_2run" if use == "2run" else "") + ("_u16" if update == "16z" else "")
    pdir = C.PROCESSED / f"v2a_live{sfx}"
    pdir.mkdir(exist_ok=True)
    np.savez_compressed(pdir / f"p_{s}.npz", p=pa)
    idir = C.PROCESSED / f"v20_inputs_live{sfx}"
    B20.one(init, out_dir=idir, hrrr_dir=hdir, v2a_dir=pdir, v14_dir=V14_LIVE, hours=hours)
    f = np.load(idir / f"{s}.npz")
    _init_worker(PLAN[mb["base"]])
    rows = base_rows(init)
    L = grid.land_mask()
    maxes = {}
    v20l, maxes_l = None, {}
    if (C.MODELS / "ENABLE_V20L").exists() and update is None:
        try:
            if use != "2run":
                raise RuntimeError("v2.0L is trained on 2-run inputs only")
            v20l = load_v20l()
            meta["v20l_model_sha256"] = v20l[2]
        except Exception as e:
            meta["v20l"] = f"skipped ({str(e)[:100]})"
            v20l = None
    v20d, maxes_d = None, {}
    if (C.MODELS / "ENABLE_V20D").exists() and use == "2run" and update is None:
        try:  # section 40b shadow: v2.0 + dryness; never affects the v2.0 output
            from scripts.build_dryness import dryness_for
            mdp = C.MODELS / "stack_v20_dry_2run.json"
            dg = dryness_for(init)
            v20d = (json.loads(mdp.read_text()), np.column_stack([dg["d30"].ravel(), dg["d60"].ravel(), dg["d_missing"].ravel()]))
            meta["v20d_model_sha256"] = hashlib.sha256(mdp.read_bytes()).hexdigest()
        except Exception as e:
            meta["v20d"] = f"skipped ({str(e)[:100]})"
            v20d = None
    v20x, maxes_x = {}, {}
    for kind, flag in (("ec", "ENABLE_V20EC"), ("ens", "ENABLE_V20ENS")):
        if (C.MODELS / flag).exists() and use == "2run" and update is None:
            try:  # section 48 shadows: v2.0 + ECMWF MUCAPE (previous 12Z run); never affect the v2.0 output
                from scripts import ecmwf_cape, ecmwf_ens_cape
                from scripts.fit_v20ec import OUT as ECM
                mod = ecmwf_cape if kind == "ec" else ecmwf_ens_cape
                mod.one(d)
                v20x[kind] = (json.loads(ECM[kind].read_text()), np.load(mod.OUT / f"{s}.npz"))
                meta[f"v20{kind}_model_sha256"] = hashlib.sha256(ECM[kind].read_bytes()).hexdigest()
            except Exception as e:
                meta[f"v20{kind}"] = f"skipped ({str(e)[:100]})"
    v20cpc, maxes_c, pct_cpc = None, {}, None
    if (C.MODELS / "ENABLE_V20CPC").exists() and use == "2run" and update is None:
        try:  # section 97 shadow: v2.0 HFA + U2 + CPC soil moisture outside the West (S2E, S1E); never affects the v2.0 output
            from scripts import cpc97
            from scripts.cpc_soil import live_grid
            pct_cpc, meta["v20cpc_input"] = live_grid(int(s))
            v20cpc = {k: json.loads(cpc97.MODEL[k].read_text()) for k in cpc97.KINDS}
            meta["v20cpc_model_sha256"] = {k: hashlib.sha256(cpc97.MODEL[k].read_bytes()).hexdigest() for k in cpc97.KINDS}
        except Exception as e:
            meta["v20cpc"] = f"skipped ({str(e)[:100]})"
            v20cpc = None
    s112, maxes_s = None, {}
    if (C.MODELS / "ENABLE_S112").exists() and use == "2run" and update is None:
        try:  # section 113 shadow: P(impact) and P(impact or FFG exceedance) on the live HFA + urban design; never affects v2.0
            s112 = {k: json.loads((C.MODELS / f"stack_s112_{k}.json").read_text()) for k in ("I", "U")}
            meta["s112_model_sha256"] = {k: hashlib.sha256((C.MODELS / f"stack_s112_{k}.json").read_bytes()).hexdigest() for k in ("I", "U")}
        except Exception as e:
            meta["s112"] = f"skipped ({str(e)[:100]})"
            s112 = None
    if v20x:
        from scripts.ne_fix import OUT_DIR as INGR, build_one
        if not (INGR / f"{s}.npz").exists():
            build_one(int(s))
        ingr = np.load(INGR / f"{s}.npz")
    for day in (1, 2, 3):
        r = rows[rows.day == day]
        base = np.zeros((grid.NY, grid.NX), np.float32)
        base[r.iy.values, r.ix.values] = r.prob.values
        base = plot.smooth_prob(base)
        fl = stack.v12_fields(init, day)
        X12 = np.hstack([stack.v12_design(base.ravel(), {k: v.ravel() for k, v in fl.items()}),
                         addon_A(init, day).reshape(-1, 3)])
        g = lambda k: f[f"{day}_{k}"].ravel() if f"{day}_{k}" in f.files else None
        X = np.hstack([X12, columns(g, day, grid.NY * grid.NX)])  # the shadows below extend this base X
        # input health (2026-10-24): land-cell coverage of the feeds behind the Stage B columns; < 50% -> warning
        # (missing values become 0, which the model saw in training, but it should never be silent)
        Lr = L.ravel()
        cov = {k: (round(float(np.isfinite(g(k)[Lr]).mean()), 3) if g(k) is not None else 0.0)
               for k in (("p_hrrr", "r_hrrr_pk1") if day == 1 else ()) + ("r_aifs_pk6", "r_ag_pk6", "ffg6")}
        meta.setdefault("input_coverage", {})[str(day)] = cov
        for k, v in cov.items():
            if v < 0.5:
                meta.setdefault("input_warnings", []).append(f"Day {day}: {k} on {v:.0%} of land cells")
        used = mb_path.name  # the Stage B stack behind this day's grid (live_modelb picks the matching maps)
        H_u = None  # HFA + urban columns of this day (section 97 shadow base), set only when the U2 path ran
        if mb.get("hfa"):  # section 54 (HFA): + HRRR placement, low-end FFG, forecast antecedent (scripts/hfa.py)
            from scripts import hfa
            H, st = hfa.live_columns(init, day, idir / f"{s}.npz")
            meta.setdefault("hfa_inputs", {})[str(day)] = st
            if st["ffg_q05"].startswith("missing"):  # no FFG at all: the pre-HFA v2.0 for this day
                fb = json.loads((C.MODELS / f"stack_v20_shadow_{use}.json").read_text())
                used = f"stack_v20_shadow_{use}.json"
                meta["hfa_inputs"][str(day)]["fallback"] = fb.get("variant", "stack_v20_shadow")
                p = np.where(L, stack.predict(fb, day, X).reshape(grid.NY, grid.NX), 0).astype(np.float32)
            else:
                H_hfa = H  # the seasonal stack (section 55b) was fitted on HFA without the urban columns
                mday = mb
                if mb.get("urban"):  # section 56 U2: urban fraction + urban x AI peak-rain / FFG ratios (scripts/hfa.urban_columns)
                    try:
                        off = X12.shape[1]
                        iy0, ix0 = np.divmod(np.arange(grid.NY * grid.NX), grid.NX)
                        H = np.hstack([H, hfa.urban_columns(iy0, ix0, X[:, off + NAMES.index("r_aifs_pk6")], X[:, off + NAMES.index("r_ag_pk6")])])
                        H_u = H
                    except Exception as e:  # urban grid unavailable: plain HFA for this day
                        mday = json.loads(hfa.MODEL.read_text())
                        used = hfa.MODEL.name
                        meta["hfa_inputs"][str(day)]["urban"] = f"failed, plain HFA ({str(e)[:100]})"
                H_live = H
                if mday.get("rq"):  # section 117 Q1: + climatology-relative AIGEFS QPF (scripts/hfa.rq_columns)
                    try:
                        H_live = np.hstack([H, hfa.rq_columns(init, day)])
                        meta["hfa_inputs"][str(day)]["rq"] = "ok"
                    except Exception as e:  # q2 or AIGEFS path failed: HFA + urban for this day
                        mday = json.loads(hfa.MODEL_U.read_text())
                        used = hfa.MODEL_U.name
                        meta["hfa_inputs"][str(day)]["rq"] = f"failed, HFA + urban ({str(e)[:100]})"
                p = np.where(L, stack.predict(mday, day, np.hstack([X, H_live])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
                if update is None and day <= 3:   # section 155: six U2 design columns for the impact nudger (inputs only)
                    try:
                        from scripts.impact_nudger import U2 as NU2
                        fe, XH_ = mday.get("feats") or [], np.hstack([X, H_live])
                        if len(fe) == XH_.shape[1] and all(k in fe for k in NU2):
                            np.savez_compressed(out / f"nudger_u2_day{day}.npz", names=np.array(NU2),
                                                cols=XH_[:, [fe.index(k) for k in NU2]].astype(np.float32))
                    except Exception as e:
                        meta.setdefault("nudger_u2_failed", {})[str(day)] = str(e)[:100]
                cfg = hfa.seasonal((init + dt.timedelta(days=day - 1)).date()) if use == "2run" else None
                if cfg is not None:  # section 55b: Jun-Sep valid days use HFA + ECMWF ENS instability (models/V20_SEASONAL.json)
                    try:
                        from scripts import ecmwf_ens_cape
                        from scripts.fit_v20ec import extra
                        from scripts.ne_fix import OUT_DIR as INGR, build_one
                        ms = json.loads((C.MODELS / cfg["stack"]).read_text())
                        ecmwf_ens_cape.one(d)
                        fz = np.load(ecmwf_ens_cape.OUT / f"{s}.npz")
                        if not (INGR / f"{s}.npz").exists():
                            build_one(int(s))
                        gcape = np.load(INGR / f"{s}.npz")[f"{day}_cape_max"].astype(np.float32).ravel()
                        E = extra("ens", lambda k: fz[f"{day}_{k}"].ravel() if f"{day}_{k}" in fz.files else None, gcape)
                        p = np.where(L, stack.predict(ms, day, np.hstack([X, H_hfa, E])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
                        meta["hfa_inputs"][str(day)]["seasonal"] = f"{cfg['section']}: {cfg['stack']}"
                        used = cfg["stack"]
                    except Exception as e:  # ECMWF ENS unavailable: plain HFA for this day
                        meta["hfa_inputs"][str(day)]["seasonal"] = f"failed, plain HFA ({str(e)[:100]})"
        else:
            p = np.where(L, stack.predict(mb, day, X).reshape(grid.NY, grid.NX), 0).astype(np.float32)
        np.savez_compressed(out / f"day{day}_v20.npz", prob=p, stack=np.array(used))
        meta.setdefault("stack_by_day", {})[str(day)] = used
        if v20cpc is not None:
            try:
                if H_u is None:
                    raise RuntimeError("no HFA + urban columns this day (FFG missing or urban failed)")
                off = X12.shape[1]
                for kind, mk in v20cpc.items():
                    Cc = cpc97.grid_columns(kind, pct_cpc, X[:, off + NAMES.index("r_aifs_pk6")], X[:, off + NAMES.index("r_ag_pk6")])
                    pc = np.where(L, stack.predict(mk, day, np.hstack([X, H_u, Cc])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
                    np.savez_compressed(out / f"day{day}_v20{cpc97.KINDS[kind]}.npz", prob=pc, stack=np.array(cpc97.MODEL[kind].name))
                    maxes_c.setdefault(kind, {})[day] = round(float(pc[L].max()), 3)
            except Exception as e:   # this day only; later days still run (2026-11-30)
                meta.setdefault("v20cpc_failed", {})[str(day)] = str(e)[:100]
                meta.setdefault("shadow_warnings", []).append(f"Day {day}: v20cpc failed ({str(e)[:80]})")
        if s112 is not None:
            try:
                if H_u is None:
                    raise RuntimeError("no HFA + urban columns this day (FFG missing or urban failed)")
                XH = np.hstack([X, H_u])
                pr = {k: np.where(L, stack.predict(s112[k], day, XH).reshape(grid.NY, grid.NX), 0).astype(np.float32) for k in ("I", "U")}
                np.savez_compressed(out / f"day{day}_s112.npz", pI=pr["I"], pU=pr["U"])
                for w, tag in ((0.25, "w25"), (0.50, "w50")):
                    pw = (w * pr["I"] + (1 - w) * pr["U"]).astype(np.float32)
                    np.savez_compressed(out / f"day{day}_v20s112{tag}.npz", prob=pw, stack=np.array("stack_s112_I+U"))
                    maxes_s.setdefault(tag, {})[day] = round(float(pw[L].max()), 3)
                if used == mb_path.name:  # parity guard (113.1): the live stack on the shadow's design (XH) must reproduce p
                    if H_live.shape[1] != H_u.shape[1]:   # live stack has extra (rq) columns: XH is not its design
                        meta.setdefault("s112_parity", {})[str(day)] = "n/a (live stack has rq columns)"
                    else:   # 2026-11-30: was recomputed on the live design itself, so it could never fail
                        pp = np.where(L, stack.predict(mday, day, XH).reshape(grid.NY, grid.NX), 0).astype(np.float32)
                        dmax = float(np.max(np.abs(pp - p)))
                        meta.setdefault("s112_parity", {})[str(day)] = dmax
                        if dmax >= 1e-5:
                            meta.setdefault("shadow_warnings", []).append(f"Day {day}: s112 parity {dmax:.2e} (shadow path differs from live)")
            except Exception as e:   # this day only; later days still run (2026-11-30)
                meta.setdefault("s112_failed", {})[str(day)] = str(e)[:100]
                meta.setdefault("shadow_warnings", []).append(f"Day {day}: s112 failed ({str(e)[:80]})")
        if v20d is not None:
            try:
                pd_ = np.where(L, stack.predict(v20d[0], day, np.hstack([X, v20d[1]])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
                np.savez_compressed(out / f"day{day}_v20d.npz", prob=pd_)
                maxes_d[day] = round(float(pd_[L].max()), 3)
            except Exception as e:
                meta["v20d"] = f"failed day {day} ({str(e)[:100]})"
                v20d = None
        for kind, (mx, fz) in list(v20x.items()):
            try:
                from scripts.fit_v20ec import extra

                def get(k, fz=fz):
                    if k.endswith("_n"):
                        g0 = fz[f"{day}_{k[:-2]}"] if f"{day}_{k[:-2]}" in fz.files else None
                        if g0 is None:
                            return None
                        nb = ndi.maximum_filter(np.nan_to_num(g0, nan=-1.0), size=3).astype(np.float32)
                        nb[nb < 0] = np.nan
                        return nb.ravel()
                    return fz[f"{day}_{k}"].ravel() if f"{day}_{k}" in fz.files else None
                E = extra(kind, get, ingr[f"{day}_cape_max"].astype(np.float32).ravel())
                px = np.where(L, stack.predict(mx, day, np.hstack([X, E])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
                np.savez_compressed(out / f"day{day}_v20{kind}.npz", prob=px)
                maxes_x.setdefault(kind, {})[day] = round(float(px[L].max()), 3)
            except Exception as e:
                meta[f"v20{kind}"] = f"failed day {day} ({str(e)[:100]})"
                v20x.pop(kind)
        v = init + dt.timedelta(days=day - 1)
        plot.ero_map(p, f"v2.0 (shadow, {use}) Day {day}: 12Z {v:%a %b %d} - 12Z {v + dt.timedelta(days=1):%a %b %d}",
                     out / f"day{day}_v20.png", internal=True)
        maxes[day] = round(float(p[L].max()), 3)
        if v20l is not None:
            try:  # never affects the v2.0 output above
                w = v20l[0]["days"][str(day)]
                pl = np.interp(v20l[1][str(day)].predict(X), w["calib_x"], w["calib_y"]).reshape(grid.NY, grid.NX)
                pl = np.where(L, pl, 0).astype(np.float32)
                np.savez_compressed(out / f"day{day}_v20l.npz", prob=pl)
                plot.ero_map(pl, f"v2.0L (shadow) Day {day}: 12Z {v:%a %b %d} - 12Z {v + dt.timedelta(days=1):%a %b %d}",
                             out / f"day{day}_v20l.png", internal=True)
                maxes_l[day] = round(float(pl[L].max()), 3)
            except Exception as e:
                meta["v20l"] = f"failed day {day} ({str(e)[:100]})"
                v20l = None
    if maxes_l:
        meta["v20l_max_prob"] = maxes_l
    meta["max_prob"] = maxes
    for dd, st in meta.get("hfa_inputs", {}).items():  # HFA / urban / seasonal fallbacks are warnings too
        for k, v in st.items():
            if not (v == "ok" or (k == "seasonal" and not str(v).startswith("failed"))):
                meta.setdefault("input_warnings", []).append(f"Day {dd}: {k} {v}")
    if maxes_d:
        meta["v20d_max_prob"] = maxes_d
    for kind, mxs in maxes_x.items():
        meta[f"v20{kind}_max_prob"] = mxs
    if maxes_c:
        meta["v20cpc_max_prob"] = maxes_c
    if maxes_s:
        meta["s112_max_prob"] = maxes_s
    (out / "meta_v20.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"v2.0 ({use}) written to {out}: " + ", ".join(f"day{k} max {v:.2f}" for k, v in maxes.items()), flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=["2run", "3run"])
    a = ap.parse_args()
    run(dt.datetime.combine(a.init, dt.time(0)), a.out, a.variant)
