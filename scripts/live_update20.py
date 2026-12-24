"""Days 2-3 daytime update, experimental (VALIDATION.md section 86 T1 + sections 87/87b Q; forecaster's OK 2026-11-01 for
the probability layer, 2026-11-02 for its category outlines): the current Days 1-3 stack (v2.0 HFA + urban) refit on
the inputs available at ~16:50Z - 12Z GEFS, 06Z AIGEFS / AIFS ENS ep / AIFS Single, 00Z FFG - then the live Model B pipeline (low-rate maps refitted on the T1
out-of-sample predictions, then Q (section 87/87b: quantile match to the 00Z first guess, before any doctrine rule),
G-conv / D2b with the 12Z GEFS CAPE, Model B, small-area rule). Categories shown since 2026-11-02 (sections 87 / 87b,
forecaster's OK); the issued first guess is unchanged.
    V2A_TAG=2run python -m scripts.live_update20 fit         -> models/stack_u20t1.json, models/lowrate_cal_u20t1.json
    V2A_TAG=2run python -m scripts.live_update20 [YYYY-MM-DD]  -> output/updates/<D>_u20/day{2,3}_modelb20.npz
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import hashlib
import json
import shutil
import sys

import numpy as np

from ero import config as C, grid, stack

MODEL = C.MODELS / "stack_u20t1.json"
MAPS = C.MODELS / "lowrate_cal_u20t1.json"
QMAP = C.MODELS / "qmap_u20t1.json"  # section 87/87b Q tables (live in the afternoon update since 2026-11-02)
LIVE, UPD = C.OUTPUT / "live", C.OUTPUT / "updates"
V20_U = C.PROCESSED / "v20_inputs_live_u20"
INGR_U = C.PROCESSED / "ingr_inputs_u20"
FH = list(range(6, 91, 6))
XFH = [6, 18, 30, 42, 54, 66, 78, 90]


def t1_v20(src, cache, dst):
    """The 00Z v2.0 inputs file with the T1 rate keys (06Z AIFS Single, 06Z AIGEFS peak 6-h), as update20_test.write_v20."""
    f, u = dict(np.load(src)), np.load(cache)
    for d in (1, 2, 3):
        f[f"{d}_aifs_tot"], f[f"{d}_aifs_pk6"] = u[f"{d}_aifs_tot_t1"], u[f"{d}_aifs_pk6_t1"]
        f[f"{d}_r_aifs_pk6"] = f[f"{d}_aifs_pk6"] / f[f"{d}_ffg6"]
        if f"{d}_ag_peak6" in u.files:
            f[f"{d}_r_ag_pk6"] = u[f"{d}_ag_peak6"] * 25.4 / f[f"{d}_ffg6"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **{k: np.asarray(v, np.float32) for k, v in f.items()})


def t1_ingr(src, cache, dst):
    f, u = dict(np.load(src)), np.load(cache)
    for d in (2, 3):
        for k in ("cape_max", "pwat_mean"):
            f[f"{d}_{k}"] = u[f"{d}_{k}"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **{k: np.asarray(v, np.float32) for k, v in f.items()})


def grid_X(init, day, cache, v20_file, q05_file):
    """Full design matrix (NY*NX rows) for one Days 2-3 grid, identical in construction to the section 86 T1 rows."""
    from scripts import hfa
    from scripts.fit_v20 import NAMES, columns
    from scripts.live_v12 import addon_A
    from ero.stack import V12_BASE, V12_FEATS, v12_design
    from scipy import ndimage as ndi
    u, f = np.load(cache), np.load(v20_file)
    g = {k: u[f"{day}_{k}"].astype(np.float32) for k in V12_BASE}
    g.update({k: u[f"{day}_{k}"] for k in ("aifsens_missing", "aigefs_missing")})
    g["gefs_missing"] = np.full((grid.NY, grid.NX), float(np.isnan(g["gefs_agree"]).all()), np.float32)
    for k in V12_BASE:
        g[k + "_nmax"] = np.where(np.isnan(g[k]), np.nan, ndi.maximum_filter(np.nan_to_num(g[k], nan=-1), size=5, mode="nearest"))
    X12 = v12_design(np.nan_to_num(u[f"{day}_base"]).ravel(), {k: g[k].ravel() for k in V12_FEATS if k != "base"})
    X12 = np.hstack([X12, addon_A(init, day).reshape(-1, 3)])
    gv = lambda k: f[f"{day}_{k}"].ravel() if f"{day}_{k}" in f.files else None
    X = np.hstack([X12, columns(gv, day, grid.NY * grid.NX)])
    g5 = lambda k: u[k].astype(float) if k.endswith("g5_mean24_in") and k in u.files else None
    H = hfa.grid_columns(day, hfa.getter(v20_file), g5, hfa.getter(q05_file))
    off = X12.shape[1]
    iy0, ix0 = np.divmod(np.arange(grid.NY * grid.NX), grid.NX)
    U = hfa.urban_columns(iy0, ix0, X[:, off + NAMES.index("r_aifs_pk6")], X[:, off + NAMES.index("r_ag_pk6")])
    return np.hstack([X, H, U])


def t1_frame(fr, m23):
    """frame() with the T1 v2.0 inputs and the 12Z GEFS CAPE / PWAT on the Days 2-3 update rows (section 86 frame_for)."""
    from scripts.ne_analogs import V20
    from scripts.update20_test import U20
    fr = fr.copy()
    sel = np.flatnonzero(fr.day.isin([2, 3]).to_numpy() & m23[fr.k.values])
    for init, j in fr.iloc[sel].groupby("init").indices.items():
        rr = sel[j]
        v, c = np.load(C.PROCESSED / "v20_inputs_u20t1" / f"{init}.npz"), np.load(U20 / f"{init}.npz")
        for day, jj in fr.iloc[rr].groupby("day").indices.items():
            r2 = rr[jj]
            iy, ix = fr.iy.values[r2], fr.ix.values[r2]
            for k in V20:
                if f"{int(day)}_{k}" in v.files:
                    fr.iloc[r2, fr.columns.get_loc(k)] = v[f"{int(day)}_{k}"][iy, ix]
            for k in ("cape_max", "pwat_mean"):
                if f"{int(day)}_{k}" in c.files:
                    fr.iloc[r2, fr.columns.get_loc(k)] = c[f"{int(day)}_{k}"][iy, ix]
    return fr


def fit():
    """Frozen T1 stack (all rows, capped map from the fit-period out-of-sample predictions, as hfa.fit) and its low-rate
    maps (as hfa.maps, on the T1 out-of-sample predictions and the T1 regime inputs)."""
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
    from scripts import fit_v12, fit_v20, hfa
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix
    from scripts.lowrate_cal import CANDS, K, fit_map, full_maps, regime
    from scripts.ne_analogs import V20, frame
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    from scripts.update20_test import U20, hfa_rows, x12_rows
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    X12, have = x12_rows(df, Xc, (2, 3))
    sfx0 = fit_v20.SFX
    fit_v20.SFX = "_u20t1"
    V = fit_v20.v20_matrix(df)
    fit_v20.SFX = sfx0

    def g5(i):
        p = U20 / f"{i}.npz"
        if not p.exists():
            return None
        u = np.load(p)
        return lambda k: u[k].astype(float) if k.endswith("g5_mean24_in") and k in u.files else None
    X = np.hstack([X12, A, V, hfa_rows(df, C.PROCESSED / "v20_inputs_u20t1", g5)])
    off = Xc.shape[1] + A.shape[1]
    X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                        X[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
    base = json.loads(hfa.MODEL_U.read_text())
    model = {"feats": base["feats"], "base": "v10", "hfa": True, "urban": True, "days": {},
             "variant": "Days 2-3 update T1 (VALIDATION.md section 86): v2.0 HFA + urban refit on 12Z GEFS + 06Z AI inputs; display only"}
    oof = np.load(hfa.OOF_U)["p_v20"].astype(float)
    m23 = have & np.isfinite(z["p_v20"])
    for day in (2, 3):
        fit_v12.rng = np.random.default_rng(0)
        p, _, _, mapping = fit_v20.preds(X, y, df, day, True)
        mm = m23 & (df.day == day).to_numpy()
        oof[mm] = p[mm]
        dd = (df.day == day).to_numpy() & have
        lr = fit_v20.fit(X[dd], y[dd])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], **mapping}
    assert all(len(w["coef"]) == len(model["feats"]) for w in model["days"].values())
    MODEL.write_text(json.dumps(model, indent=1), encoding="utf-8")
    np.savez_compressed(C.PROCESSED / "u20t1_oof.npz", p_v20=oof)
    # maps on the T1 out-of-sample predictions with the T1 regime inputs (Days 2-3 rows)
    fr = t1_frame(frame(), m23)
    fr["p_v20"] = oof[fr.k.values]
    regional = full_maps(fr)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fw = fr.copy()
    fw["label"] = yw[fw.k.values]
    seasonal = {}
    for day in (1, 2, 3):
        d = fw[(fw.day == day) & (fw.p_v20 >= 0.05) & (fw.region == "WEST") & fw.month.isin([10, 11, 12, 1, 2, 3, 4, 5])]
        d = d[regime(day, d).to_numpy()]
        seasonal[str(day)] = list(fit_map(d.p_v20.values, d.label.values, d.valid.values))
    old = json.loads((C.MODELS / "lowrate_cal.json").read_text())
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    cfg = {**old, "maps": regional, "K": K, "section": "86 T1 (Days 2-3 update, display only): 36b R-east", "deployed_utc": now,
           "seasonal": {"WEST": {**old["seasonal"]["WEST"], "maps": seasonal, "section": "86 T1: 36c", "deployed_utc": now}}}
    assert cfg["candidate"] == "R-east" and list(CANDS["R-east"]) == cfg["groups"]
    MAPS.write_text(json.dumps(cfg, indent=1))
    for p in (MODEL, MAPS):
        print(f"saved {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}", flush=True)


def fit_q():
    """Section 87b Q tables: per (day, region, season) the T1 update's probability before any doctrine rule (T1
    out-of-sample + the deployed low-rate maps, LOMO) vs the 00Z first guess's (hfa_u_oof, same maps), all section 87
    rows; stored as the mid-rank levels of the update's 1001 quantiles and the 00Z's 1001 quantiles (as update87_test.qmap)."""
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
    from scripts import fit_v12, hfa
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12r import group_of
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    from scripts.update20_test import x12_rows
    from scripts.update87_test import QS, REGS, WARM
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    _, have = x12_rows(df, Xc, (2, 3))
    m23 = have & np.isfinite(z["p_v20"])
    raw0 = np.load(hfa.OOF_U)["p_v20"].astype(float)
    rT = np.load(C.PROCESSED / "u20t1_oof.npz")["p_v20"].astype(float)

    def dep(f, raw):
        f = f.copy()
        f["p_v20"] = raw[f.k.values]
        return deployed(f, raw, yw)
    fr = frame()
    dep0, depT = dep(fr, raw0), dep(t1_frame(fr, m23), rT)
    grp = group_of(grid.LATS[z["iy"]], grid.LONS[z["ix"]])
    warm = np.isin((z["valid"] // 100) % 100, WARM)
    tables = {}
    for d in (2, 3):
        for reg in REGS:
            for ws in (False, True):
                g = m23 & (z["day"] == d) & (grp == reg) & (warm == ws) & np.isfinite(depT) & np.isfinite(dep0)
                if g.sum() < 1000:
                    continue
                xu, x0 = np.quantile(depT[g], QS), np.quantile(dep0[g], QS)
                uv, first = np.unique(xu, return_index=True)
                last = np.r_[first[1:] - 1, len(xu) - 1]
                tables[f"{d}_{reg}_{'warm' if ws else 'cool'}"] = {"n": int(g.sum()), "uv": uv.tolist(),
                                                                  "lev": ((QS[first] + QS[last]) / 2).tolist(), "x0": x0.tolist()}
    QMAP.write_text(json.dumps({"section": "87 / 87b (Q before doctrine)", "warm_months": list(WARM),
                                "fitted_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "tables": tables}), encoding="utf-8")
    print(f"saved {QMAP} ({len(tables)} tables) sha256 {hashlib.sha256(QMAP.read_bytes()).hexdigest()}", flush=True)
    return dep0, depT, m23, z, grp


def q_apply(init, day, pa, cfg=None):
    """Q on one land grid (section 87b live order: after the low-rate maps, before doctrine). Returns (prob, info)."""
    from scripts.fit_v12r import group_of
    cfg = cfg or json.loads(QMAP.read_text())
    season = "warm" if (init + dt.timedelta(days=day - 1)).month in cfg["warm_months"] else "cool"
    grp = group_of(grid.LAT2D, grid.LON2D)
    L = grid.land_mask()
    out = pa.astype(float).copy()
    n = 0
    for reg in np.unique(grp[L]):
        t = cfg["tables"].get(f"{day}_{reg}_{season}")
        m = L & (grp == reg) & np.isfinite(out)
        if t is None or not m.any():
            continue
        out[m] = np.interp(np.interp(out[m], t["uv"], t["lev"]), np.linspace(0, 1, len(t["x0"])), t["x0"])
        n += int(m.sum())
    return out.astype(np.float32), f"Q ({season}): {n} cells, max {float(pa[L].max()):.2f}->{float(out[L].max()):.2f}"


def q_lowrate(orig):
    """live_modelb.lowrate followed by Q for Days 2-3 - patched in only by the 87b harness (and, if the forecaster
    approves, by the display-only update); doctrine, the HIGH gate and the small-area rule run after it unchanged."""
    def f(init, day, pa, maps=None):
        p, info = orig(init, day, pa, maps)
        if day in (2, 3):
            p, qi = q_apply(init, day, p)
            info = f"{info}; {qi}"
        return p, info
    return f


AG_AGES = tuple(range(6, 55, 6))   # hours an AIGEFS may be older than the 06Z run, newest first: up to 54 h (VALIDATION 261; forecaster OK 2026-12-24)


def fetch(init):
    from ero import aiens, aifs_single, gefs, gefs3
    i12, i06 = init.replace(hour=12), init.replace(hour=6)
    st = {}
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    # AIGEFS: the stand-in at once (forecaster 2026-12-24: in 53 days a late 06Z run never came between 16:50Z and 18:30Z).
    # The two ECMWF AI feeds still wait for the fresh run until 17:30Z (or an on-demand past date)
    late = now >= init.replace(hour=17, minute=30)
    lags = (lambda *l: l) if late else (lambda *l: ())
    for name, fn in (("gefs_12z", lambda: gefs.download_cycle(i12, fhrs=FH)),
                     ("gefs_12z_extras", lambda: gefs.download_extras(i12, xfhrs=XFH)),
                     ("gefs3_12z", lambda: gefs3.download_operational_cycle(i12, fhrs=FH)),
                     ("aigefs_06z", lambda: _lagged(lambda lag: aiens.download_aigefs(i06, fhrs=FH, lag=lag), AG_AGES, aiens.path("aigefs", i06), i06)),
                     ("aifsens_ep_06z", lambda: _lagged(lambda lag: aiens.download_ep("aifsens_ep", i06, lag=lag), lags(12), aiens.path("aifsens_ep", i06), i06)),
                     ("aifs_single_06z", lambda: _lagged(lambda lag: aifs_single.download(i06, lag=lag), lags(6, 12), aifs_single.OUT / f"aifs_{i06:%Y%m%d%H}.npz", i06))):
        try:
            note = fn()
            st[name] = note if isinstance(note, str) else "ok"   # downloads return paths; only _lagged returns a str note
        except Exception as e:
            st[name] = f"FAILED ({str(e)[:120]})"
    return st


def _standin(path, init):
    """Hours by which a saved AI file is older than `init` (0 = the run itself, or no file)."""
    if not path.exists():
        return 0
    with np.load(path) as z:
        run = str(z["lagged_from"]) if "lagged_from" in z.files else ""
    return int((init - dt.datetime.strptime(run, "%Y%m%d%H")).total_seconds() // 3600) if run else 0


def _lagged(get, lags, path, init):
    """06Z AI run, else the most recent earlier run shifted in time (the nightly's AI fallback, 2026-10-21; added to the
    update 2026-12-09: 9 of 39 updates since 11/01 were lost to a missing 06Z AIGEFS). None = fresh, else a note.
    A stand-in saved by an earlier try is set aside: the fresh run wins if it is there now, else the stand-in stays and is
    still reported as one (the downloads return any file already saved)."""
    old, keep = _standin(path, init), path.with_name(path.name + ".standin")
    if old:
        path.replace(keep)
    try:
        get(0)
        keep.unlink(missing_ok=True)
        return None
    except Exception as e0:
        if old:
            keep.replace(path)
            return f"lagged {old} h ({str(e0)[:80]})"
        for lag in lags:
            try:
                get(lag)
                return f"lagged {lag} h ({str(e0)[:80]})"
            except Exception:
                continue
        raise


def run(init):
    from scripts import ffg_q05, live_modelb, ne_fix
    from scripts import update20_inputs as U
    from scripts.predict_base_2026 import PLAN, _init_worker
    s = f"{init:%Y%m%d}"
    archive = LIVE / s
    src_v20 = C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz"
    src_ing = ne_fix.OUT_DIR / f"{s}.npz"
    if not (archive.exists() and src_v20.exists() and src_ing.exists()):
        raise SystemExit(f"{s}: the 00Z run's archive / inputs are missing; the nightly run must come first")
    out = UPD / f"{s}_u20"
    if out.exists():
        shutil.rmtree(out)   # a finished update was moved aside by safe_run
    out.mkdir(parents=True)
    meta = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "init": f"{init:%Y-%m-%d} 00Z",
            "update": "Days 2-3 update T1+Q (12Z GEFS, 06Z AIGEFS / AIFS ENS / AIFS Single, 00Z FFG); experimental, categories on the afternoon layer (sections 87/87b)",
            "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(), "maps_sha256": hashlib.sha256(MAPS.read_bytes()).hexdigest(),
            "qmap_sha256": hashlib.sha256(QMAP.read_bytes()).hexdigest()}
    meta["inputs"] = fetch(init)
    bad = [k for k, v in meta["inputs"].items() if v != "ok" and not v.startswith("lagged")]
    meta["lagged_inputs"] = {k: v for k, v in meta["inputs"].items() if v.startswith("lagged")}
    cache = U.OUT / f"{s}.npz"
    if cache.exists():
        cache.unlink()
    _init_worker(PLAN["v10"])
    meta["cache"] = U.one(s)
    if bad or meta["cache"] != "ok":
        meta["status"] = f"not produced: inputs {bad or 'ok'}, cache {meta['cache']}"
        (out / "meta_update.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        raise SystemExit(meta["status"])
    t1_v20(src_v20, cache, V20_U / f"{s}.npz")
    t1_ingr(src_ing, cache, INGR_U / f"{s}.npz")
    q = ffg_q05.q05_for(init.date())
    model = json.loads(MODEL.read_text())
    L = grid.land_mask()
    for day in (2, 3):
        X = grid_X(init, day, cache, V20_U / f"{s}.npz", q)
        p = np.where(L, stack.predict(model, day, X).reshape(grid.NY, grid.NX), 0).astype(np.float32)
        np.savez_compressed(out / f"day{day}_v20.npz", prob=p, stack=np.array(MODEL.name))
    saved = live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR, live_modelb.lowrate
    live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR = V20_U, MAPS, INGR_U
    live_modelb.lowrate = q_lowrate(saved[3])  # low-rate maps -> Q; doctrine, HIGH gate, small-area rule unchanged after it
    try:
        live_modelb.run(init, out, v12_dir=archive, v20_dir=out, base="v20")
    finally:
        live_modelb.V20_INPUTS, live_modelb.LOWRATE, ne_fix.OUT_DIR, live_modelb.lowrate = saved
    for p in out.glob("day[145]*"):
        p.unlink()  # Days 2-3 only (live_modelb also re-derives the 00Z Days 4-5)
    meta["max_prob"], meta["invariants"] = {}, {}
    mb = json.loads((out / "meta_modelb20.json").read_text())
    for day in (2, 3):
        with np.load(out / f"day{day}_modelb20.npz") as zz:
            meta["max_prob"][str(day)] = round(float(zz["prob"][L].max()), 3)
            md = mb["days"][str(day)]
            assert "Q (" in (md["lowrate_map"] or ""), f"day {day}: Q did not run before doctrine"
            v = {"governed_above_0.39": int((zz["capped"] & L & (zz["prob"] > 0.39 + 1e-6)).sum()),  # section 87b P3
                 "high_category_mismatch": int(((zz["prob"] >= 0.70) != (zz["cat"] == 4))[L].sum()),
                 "high_not_gated": int((L & (zz["prob"] >= 0.70)).sum()) - md["modelb_high_cells"]}
            meta["invariants"][str(day)] = v
            assert not any(v.values()), f"day {day}: doctrine invariant violated {v}"
    meta["status"] = "ok"
    (out / "meta_update.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"Days 2-3 update written to {out}: {meta['max_prob']}", flush=True)


def _finished(p):
    try:
        return json.loads((p / "meta_update.json").read_text()).get("status") == "ok"
    except Exception:
        return False


def safe_run(init):
    """run(), keeping a finished update of the same day until the new one is finished too (2026-12-24 audit)."""
    out = UPD / f"{init:%Y%m%d}_u20"
    keep = out.with_name(out.name + ".keep")   # not a name any other step looks for

    def restore():
        if out.exists():
            shutil.rmtree(out)
        keep.rename(out)
    if keep.exists():   # an earlier attempt was killed half way
        shutil.rmtree(keep) if _finished(out) else restore()
    if _finished(out):
        out.rename(keep)
    try:
        run(init)
    except BaseException:
        if keep.exists():
            restore()
            print(f"{init:%Y%m%d}: new update failed; the earlier one is kept", flush=True)
        raise
    if keep.exists():
        shutil.rmtree(keep)


if __name__ == "__main__":
    if sys.argv[1:2] == ["fit"]:
        fit()
    elif sys.argv[1:2] == ["fitq"]:
        fit_q()
    else:
        d = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.datetime.now(dt.timezone.utc).date()
        safe_run(dt.datetime.combine(d, dt.time(0)))
