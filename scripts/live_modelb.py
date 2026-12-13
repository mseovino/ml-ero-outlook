"""Model B SHADOW = the FIRST GUESS (VALIDATION.md section 32): v1.2 categories with a merit-based HIGH gate, Days 1-5
(Days 4-5 have no severity model: v1.2 with HIGH capped at MDT).

severity = P(Stage IV >= Atlas 14 100-yr within 100 km) from the configured Model B fit (GEFS 5-member inputs,
scripts/build_sev5_inputs.py; LightGBM member(s) averaged, isotonic map). Categories = live v1.2 at 5/15/40/70%, except:
HIGH only where severity >= that lead's tau, v1.2 >= 40% and the HIGH patch has >= 3 connected land cells (8-neighbour,
as the viewer); a v1.2 >= 70% cell that fails the gate is shown as MDT. Leads without a robust tau get no HIGH.
Config: models/modelb_shadow.json {"model": "<fit json>", "high_days": [...]}; switch models/ENABLE_MODELB.
Writes day{N}_modelb.npz (prob = category-consistent display probability, severity, cat, tau), maps, meta_modelb.json.
base="v20" (2026-10-13, user OK): the same gate on v2.0 (Days 1-3; Days 4-5 from v1.2) -> day{N}_modelb20.npz,
meta_modelb20.json ("First guess B").
Needs day{N}_v12.npz in the same folder (run after v1.2).
    python -m scripts.live_modelb --init YYYY-MM-DD --out DIR [--v12 DIR]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero.categories import EDGES
from ero import atlas14, config as C, grid, plot

CONFIG = C.MODELS / "modelb_shadow.json"
ENABLE = C.MODELS / "ENABLE_MODELB"
THR = list(EDGES)                 # ero/categories.py
MIN_CELLS = 3
NAMES = ["g5_p50_24", "g5_p100_24", "g5_p50_6", "g5_p100_6", "g5_rmax24", "g5_rmax6", "g5_mean24_in", "g5_rmax24_n5",
         "g5_rmax6_n5"]  # = scripts/fit_modelb3.NAMES


def design(init, day, cols):
    """Rows for land cells (grid.land_mask order), built exactly as scripts/fit_modelb3.table."""
    from scripts import build_sev5_inputs as S5, build_sev_inputs as B
    if not B._A:
        B._init()
    d = init.date()
    p = S5.OUT / f"{d:%Y%m%d}.npz"
    if not p.exists():
        S5.one(d)
    z = np.load(p)
    L = grid.land_mask()
    iy, ix = np.nonzero(L)
    X = np.column_stack([z[f"{day}_{n}"][iy, ix] for n in NAMES])
    miss = ~np.isfinite(X[:, NAMES.index("g5_p50_24")]) | np.isnan(X).all(1)
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=5.0), 0, 5)
    valid = d + dt.timedelta(days=day - 1)
    m = valid.month
    a14 = atlas14.load()
    extra = [miss, a14["a14_missing"][iy, ix].astype(bool), np.full(len(iy), np.sin(2 * np.pi * m / 12)),
             np.full(len(iy), np.cos(2 * np.pi * m / 12))]
    if "src_reforecast" in cols:
        extra.append(np.zeros(len(iy)))  # live = operational GEFS
    X = np.hstack([X, np.column_stack(extra)]).astype(np.float32)
    assert X.shape[1] == len(cols), (X.shape, len(cols))
    return X, iy, ix


def severity(m, day, X):
    import lightgbm as lgb
    w = m["days"][str(day)]
    files = w.get("lgbm_files") or [w["lgbm_file"]]
    raw = np.mean([lgb.Booster(model_file=str(C.MODELS / f)).predict(X) for f in files], axis=0)
    return np.interp(raw, w["calib_x"], w["calib_y"]), w.get("tau")


def gate(pa, sev, tau, eligible):
    """(display prob, category, high mask, n gated-down cells, n upgraded cells)."""
    L = grid.land_mask()
    cat = np.searchsorted(THR, pa, side="right")
    high = np.zeros(pa.shape, bool)
    if eligible and tau is not None:
        cand = L & (sev >= tau) & (pa >= 0.40)
        lab, n = ndi.label(cand, structure=np.ones((3, 3)))
        if n:
            sizes = np.bincount(lab.ravel())
            high = np.isin(lab, np.flatnonzero(sizes[1:] >= MIN_CELLS) + 1)
    gated = (cat == 4) & ~high
    upgraded = high & (cat < 4)
    cat = np.where(high, 4, np.where(cat == 4, 3, cat))
    prob = np.where(high, np.maximum(pa, 0.70), np.where(pa >= 0.70, 0.69, pa)).astype(np.float32)
    return prob, cat.astype(np.int8), high, int((gated & L).sum()), int((upgraded & L).sum())


def small_rule(p, min_cells=15, max_peak=0.25, buf_km=60.0):
    """Remove isolated first-guess areas: groups of >= 5% cells (60 km buffer) with < 15 cells and a peak < 25%."""
    m = (p >= 0.05) & grid.land_mask()
    if not m.any():
        return p
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=buf_km) & grid.land_mask()
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    out = p.copy()
    for k in range(1, n + 1):
        g = (lab == k) & m
        if g.sum() < min_cells and p[g].max() < max_peak:
            out[g] = np.minimum(out[g], 0.049)
    return out.astype(p.dtype)


def sev_map(sev, tau, title, path):
    import matplotlib.pyplot as plt
    proj = plot.ccrs.LambertConformal(central_longitude=-96, standard_parallels=(33, 45))
    fig = plt.figure(figsize=(9.5, 6.4))
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    plot._base(ax, title)
    lons, lats, f = plot._upsample(sev)
    levels = [0.05, 0.15, 0.30, 0.50, 1.01]
    ax.contourf(lons, lats, f, levels=levels, colors=["#c6dbef", "#6baed6", "#2171b5", "#08306b"], transform=plot.PC,
                alpha=0.85)
    if tau is not None:
        ax.contour(lons, lats, f, levels=[tau], colors="m", linewidths=1.6, transform=plot.PC)
    ax.text(0.01, 0.01, "P(>= 100-yr rain within 100 km): 5/15/30/50%" + (f"; magenta = HIGH bar ({tau:.2f})" if tau else
            "; no robust HIGH bar at this lead"), transform=ax.transAxes, fontsize=8)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


LOWRATE = C.MODELS / "lowrate_cal.json"


V20_INPUTS = C.PROCESSED / "v20_inputs_live_2run"  # the informal 16Z update points this at its own HRRR-refreshed inputs


def lowrate(init, day, pa, maps=None):
    """Section 35/36 low-rate regional map on the live v2.0 grid (only when models/lowrate_cal.json has "live": true).
    maps: another map file fitted for a different v2.0 stack (section 55b seasonal stack). Inputs missing -> cell not
    in the regime -> unchanged. Returns (prob, info)."""
    mfile = maps or LOWRATE
    if not mfile.exists():
        return pa, "no map file"
    cfg = json.loads(mfile.read_text())
    if not cfg.get("live"):
        return pa, "map not live"
    from scripts.fit_v12r import group_of
    from scripts.lowrate_cal import apply_map, regime
    from scripts.ne_fix import OUT_DIR as INGR, build_one
    ii = int(f"{init:%Y%m%d}")
    vp = V20_INPUTS / f"{ii}.npz"
    if not vp.exists():
        return pa, "no live v2.0 inputs"
    v = np.load(vp)
    g = {k: (v[f"{day}_{k}"] if f"{day}_{k}" in v.files else np.full(pa.shape, np.nan)) for k in
         ("p_hrrr", "r_hrrr_pk1", "r_hrrr_pk3", "r_ag_pk6", "r_aifs_pk6")}
    if day >= 2:
        if not (INGR / f"{ii}.npz").exists():
            build_one(ii)
        g["cape_max"] = np.load(INGR / f"{ii}.npz")[f"{day}_cape_max"] if (INGR / f"{ii}.npz").exists()             else np.full(pa.shape, np.nan)
    m = regime(day, g, partial=True) & (pa >= 0.05)  # one missing AI feed no longer disables the maps (2026-10-21)
    grp = group_of(grid.LAT2D, grid.LON2D)
    out = pa.copy()
    month = (init + dt.timedelta(days=day - 1)).month
    # section 144 (2026-12-04, forecaster OK): the regional (R-east) maps are off on these valid months, whichever map
    # file is live; the switch lives in models/lowrate_cal.json "regional_off_months"
    base_cfg = json.loads(LOWRATE.read_text()) if LOWRATE.exists() else {}
    off = month in base_cfg.get("regional_off_months", [])
    for reg in ([] if off else cfg["groups"]):
        a, b = cfg["maps"][f"{day}_{reg}"]
        mm = m & (grp == reg)
        out[mm] = apply_map(pa[mm], a, b, cfg["lower_only"])
    for reg, sc in cfg.get("seasonal", {}).items():  # section 36c: e.g. WEST Oct-May, lower only
        if month in sc["months"] and f"{day}" in sc["maps"]:
            a, b = sc["maps"][f"{day}"]
            mm = m & (grp == reg)
            out[mm] = apply_map(out[mm], a, b, True)
    return out.astype(np.float32), (f"{cfg['candidate']}{' (regional maps off this month, 144)' if off else ''}: "
                                    f"{int(m.sum())} regime cells, max {float(pa.max()):.2f}->{float(out.max()):.2f}")


DOCTRINE = C.MODELS / "doctrine_gate.json"


def doctrine(init, day, pa, sev, tau, elig, keep=None, miss=None):
    """Section 42 G-conv (adopted 2026-10-15): cells >= 15% -> 0.14 where GEFS day-max CAPE < 50 J/kg and rates are
    below the doctrine (Day 1 HRRR peak 1-h < 12.7 mm; Days 2-3 max(AIFS, AIGEFS peak 6-h) < 25.4 mm). Exempt: WEST
    west of 117W, Model B HIGH candidates (severity >= tau and >= 40%). Missing inputs -> unchanged.
    keep: optional list; the probability the cap acts on is appended (interactive map, 2026-10-30).
    miss: optional list; the number of land cells >= 15% (outside the exemptions) where CAPE or the rate is missing,
    so the rule could not be judged there, is appended (run health, 2026-11-09). Probabilities are not affected."""
    if keep is not None:
        keep.append(pa)
    if not DOCTRINE.exists() or not json.loads(DOCTRINE.read_text()).get("live"):
        return pa, "off"
    ceiling = json.loads(DOCTRINE.read_text()).get("ceiling")  # D2b (section 71, Days 1-3 since 2026-10-30): limit to Slight
    if os.environ.get("ERO_NO_CEILING"):  # reproducing runs made before D2b (map backfill)
        ceiling = None
    from scripts.fit_v12r import group_of
    from scripts.ne_fix import OUT_DIR as INGR, build_one
    ii = int(f"{init:%Y%m%d}")
    vp = V20_INPUTS / f"{ii}.npz"
    if not vp.exists():
        return pa, "no live v2.0 inputs"
    if not (INGR / f"{ii}.npz").exists():
        build_one(ii)
    if not (INGR / f"{ii}.npz").exists():
        return pa, "no ingredient file"
    v, ing = np.load(vp), np.load(INGR / f"{ii}.npz")
    g = lambda k: v[f"{day}_{k}"].astype(float) if f"{day}_{k}" in v.files else np.full(pa.shape, np.nan)
    cape = ing[f"{day}_cape_max"].astype(float)
    with np.errstate(invalid="ignore"):
        if day == 1:
            rate = g("hrrr_pk1")
            low = rate < 12.7
        else:
            rate = np.fmax(g("r_aifs_pk6") * g("ffg6"), g("r_ag_pk6") * g("ffg6"))
            low = rate < 25.4
        pac = (group_of(grid.LAT2D, grid.LON2D) == "WEST") & (grid.LON2D < -117)
        ex = (elig & (tau is not None)) & (np.nan_to_num(sev) >= (tau if tau is not None else 9)) & (pa >= 0.40)
        m = (pa >= 0.15) & np.isfinite(cape) & (cape < 50) & np.isfinite(rate) & low & ~pac & ~ex
        if miss is not None:
            miss.append(int(((pa >= 0.15) & grid.land_mask() & ~pac & ~ex & ~(np.isfinite(cape) & np.isfinite(rate))).sum()))
    if keep is not None:
        keep.append(m)
    if ceiling is not None:
        out = np.where(m, np.minimum(pa, ceiling), pa).astype(np.float32)
        return out, f"G-conv D2b: {int(m.sum())} low-instability cells limited to Slight ({int((m & (pa > ceiling)).sum())} lowered to {ceiling:.2f})"
    out = np.where(m, 0.14, pa).astype(np.float32)
    return out, f"G-conv: {int(m.sum())} cells capped to 0.14"


D45 = C.MODELS / "d45_fixes.json"


def doctrine45(init, day, pa, e2=False, keep=None):
    """Section 44 G (adopted 2026-10-16): Days 4-5 cells >= 15% -> 0.14 where GEFS extended day-max CAPE < 50 J/kg and
    max(AIGEFS, GEFS member-mean peak 6-h) < 1.0 in; WEST west of 117W exempt. Missing inputs -> unchanged.
    e2: the base is the section 66 E2 grid -> W uses the maps refitted on E2 (w_maps_e2).
    keep: optional list; the probability the cap acts on (after W) is appended (interactive map, 2026-10-30)."""
    if not D45.exists() or not json.loads(D45.read_text()).get("live"):
        return pa, "off"
    from scripts.build_d45_inputs import OUT as D45_DIR, one as build45
    from scripts.fit_v12r import group_of
    ii = int(f"{init:%Y%m%d}")
    p = D45_DIR / f"{ii}.npz"
    if not p.exists():
        build45(ii, v14_dir=C.PROCESSED / "v14_live")
    if not p.exists():
        return pa, "no Day 4-5 inputs"
    z = np.load(p)
    cfg = json.loads(D45.read_text())
    cape = z[f"{day}_cape_max"].astype(float)
    rate = np.fmax(z[f"{day}_ag_peak6"].astype(float), z[f"{day}_gf_peak6"].astype(float))
    grp = group_of(grid.LAT2D, grid.LON2D)
    pac = (grp == "WEST") & (grid.LON2D < -117)
    info = []
    if "W" in cfg["candidate"].split("+") and (init + dt.timedelta(days=day - 1)).month in cfg["cool_months"]:
        from scripts.lowrate_cal import apply_map  # W: WEST Oct-May, >= 5%, CAPE < 500, lower only (section 44)
        a, b = cfg["w_maps_e2" if e2 else "w_maps"][str(day)]
        with np.errstate(invalid="ignore"):
            mw = (grp == "WEST") & (pa >= 0.05) & np.isfinite(cape) & (cape < 500)
        pa = np.where(mw, apply_map(pa, a, b, True), pa).astype(np.float32)
        info.append(f"W: {int(mw.sum())} cells mapped")
    if keep is not None:
        keep.append(pa)
    with np.errstate(invalid="ignore"):
        m = (pa >= 0.15) & np.isfinite(cape) & (cape < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
    if cfg.get("rel_exempt"):  # section 118 R75: no cap where AIGEFS mean 24-h QPF >= r x the 2-yr daily Stage IV (q2)
        try:
            from ero import stack
            from scripts import hfa
            am = stack.ai_fields(init, day).get("aigefs_mean")
            if am is not None:
                ex = np.nan_to_num(np.clip(am * 25.4 / hfa.q2_grid(), 0, 5), nan=0.0) >= float(cfg["rel_exempt"])
                info.append(f"G exemption (118): {int((m & ex).sum())} cells")
                m &= ~ex
            else:
                info.append("G exemption (118): AIGEFS missing")
        except Exception as e:
            info.append(f"G exemption (118) failed ({str(e)[:80]})")
    info.append(f"G: {int(m.sum())} cells capped to 0.14")
    if keep is not None:
        keep.append(m)
    return np.where(m, 0.14, pa).astype(np.float32), "Days 4-5 " + "; ".join(info)


def run(init, out, v12_dir=None, base="v12", v20_dir=None):
    out = Path(out)
    cfg = json.loads(CONFIG.read_text())
    mpath = C.MODELS / cfg["model"]
    m = json.loads(mpath.read_text())
    v12_dir = Path(v12_dir or out)
    v20_dir = Path(v20_dir or out)
    sfx = {"v12": "", "v20": "20", "v20d": "20d", "v20ec": "20ec", "v20ens": "20ens", "v20cpc": "20cpc", "v20cpc1": "20cpc1",
           "v20s112w25": "20s112w25", "v20s112w50": "20s112w50"}[base]
    blabel = {"v12": "v1.2", "v20": "v2.0 (Days 4-5: v1.2)", "v20d": "v2.0 + dryness shadow (Days 4-5: v1.2)",
              "v20ec": "v2.0 + ECMWF HRES MUCAPE shadow (Days 4-5: v1.2)", "v20ens": "v2.0 + ECMWF ENS MUCAPE shadow (Days 4-5: v1.2)",
              "v20cpc": "v2.0 HFA + urban + CPC S2E shadow (Days 4-5: as live)", "v20cpc1": "v2.0 HFA + urban + CPC S1E shadow (Days 4-5: as live)",
              "v20s112w25": "section 113 shadow: .25 P(impact) + .75 P(impact or FFG exceedance), no low-rate maps (Days 4-5: as live)",
              "v20s112w50": "section 113 shadow: .50 P(impact) + .50 P(impact or FFG exceedance), no low-rate maps (Days 4-5: as live)"}[base]
    v20b = base.startswith("v20")
    L = grid.land_mask()
    meta = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "init": f"{init:%Y-%m-%d %HZ}",
            "model": cfg["model"], "model_sha256": hashlib.sha256(mpath.read_bytes()).hexdigest(),
            "high_days": cfg["high_days"], "days": {}, "input_warnings": []}
    warn = meta["input_warnings"]  # read by live_archive.finalize for the live base (run health, 2026-11-09)
    for day in (1, 2, 3, 4, 5):
        pv = v20_dir / f"day{day}_{base}.npz" if v20b and day <= 3 else v12_dir / f"day{day}_v12.npz"
        e2 = False
        e2_on = D45.exists() and json.loads(D45.read_text()).get("e2", {}).get("live")  # section 66 E2 (2026-10-30)
        if v20b and day >= 4 and e2_on and (v12_dir / f"day{day}_v12e.npz").exists():
            pv, e2 = v12_dir / f"day{day}_v12e.npz", True
        if not pv.exists():
            meta["days"][str(day)] = "no v1.2 grid"
            continue
        with np.load(pv) as zv:
            pa = zv["prob"]
            stk = str(zv["stack"]) if "stack" in zv.files else None
        lr_info = None
        if v20b and day <= 3:
            from scripts import hfa
            seas = hfa.seasonal((init + dt.timedelta(days=day - 1)).date())
            mp = C.MODELS / seas["lowrate"] if seas is not None and stk == seas["stack"] else None
            if mp is None and stk == hfa.MODEL_U.name and (C.MODELS / "V20_STACK").read_text().strip() == hfa.MODEL_RQ.name:
                mp = hfa.MAPS_U  # section 117 fallback day (relative-QPF columns failed): the HFA + urban maps
            if base in ("v20cpc", "v20cpc1"):  # section 97 shadow: the maps refit on that stack's out-of-fold v2.0
                from scripts import cpc97
                mp = cpc97.MAPS["S2E" if base == "v20cpc" else "S1E"]
            if base.startswith("v20s112"):  # section 113: the maps are excluded from the shadow products
                lr_info = "maps excluded (section 113)"
            else:
                pa, lr_info = lowrate(init, day, pa, mp)
                if mp is not None:
                    lr_info = f"{lr_info} [maps {mp.name}]"
        sev = np.full((grid.NY, grid.NX), np.nan, np.float32)
        tau = None
        if str(day) in m["days"]:
            X, iy, ix = design(init, day, m["cols"])
            fmiss = float(X[:, len(NAMES)].mean())  # the "inputs missing" flag column built in design()
            if fmiss > 0.5:
                warn.append(f"Day {day}: Model B severity inputs missing on {fmiss:.0%} of land cells")
            s, tau = severity(m, day, X)
            sev[:] = 0
            sev[iy, ix] = s
        elig = day in cfg["high_days"] and str(day) in m["days"]
        dg_info = None
        keep = []
        if v20b and day <= 3:
            nmiss = []
            pa, dg_info = doctrine(init, day, pa, sev, tau, elig, keep, nmiss)
            if dg_info.startswith("no "):
                warn.append(f"Day {day}: low-CAPE rule not applied ({dg_info})")
            elif nmiss and nmiss[0]:
                warn.append(f"Day {day}: low-CAPE rule could not be judged on {nmiss[0]} cells >= 15% (CAPE or rate missing)")
        elif v20b and day >= 4:
            pa, dg_info = doctrine45(init, day, pa, e2, keep)
        precap = (keep[0] if keep else pa).astype(np.float32)  # what the model said before the low-CAPE rule (map layer)
        capped = keep[1].astype(bool) if len(keep) > 1 else (pa != precap) & (precap >= 0.15)  # cells the rule governs
        prob, cat, high, n_gated, n_up = gate(pa, sev, tau, elig)
        n_small = int(((prob >= 0.05) & L).sum())
        prob = small_rule(prob)  # VALIDATION.md section 33b (adopted 2026-10-13)
        n_small -= int(((prob >= 0.05) & L).sum())
        cat = np.where(cat == 4, 4, np.searchsorted(THR, prob, side="right")).astype(np.int8)
        np.savez_compressed(out / f"day{day}_modelb{sfx}.npz", prob=prob, severity=sev, cat=cat, base=pv.name,
                            tau=np.float32(tau if tau is not None else np.nan), precap=precap, capped=capped)
        v = init + dt.timedelta(days=day - 1)
        when = f"12Z {v:%a %b %d} - 12Z {v + dt.timedelta(days=1):%a %b %d}"
        plot.ero_map(prob, f"{ {'20d': 'First guess + dryness (shadow)', '20ec': 'First guess + ECMWF HRES CAPE (shadow)', '20ens': 'First guess + ECMWF ENS CAPE (shadow)', '20cpc': 'First guess + CPC soil moisture S2E (shadow)', '20cpc1': 'First guess + CPC soil moisture S1E (shadow)'}.get(sfx, 'First guess' if sfx else 'Old first guess (v1.2 base)')} Day {day}: {pv.stem.split('_')[1]} + Model B HIGH gate  {when}",
                     out / f"day{day}_modelb{sfx}.png")
        if str(day) in m["days"] and not sfx:  # same severity for both bases; drawn once
            sev_map(sev, tau if elig else None, f"Model B severity Day {day}  {when}", out / f"day{day}_modelb_sev.png")
        meta["days"][str(day)] = {"tau": tau, "high_eligible": elig,
                                  "max_severity": None if np.isnan(sev).all() else round(float(np.nanmax(sev[L])), 3),
                                  "cells_sev_ge_tau": int((L & (np.nan_to_num(sev) >= (tau if tau is not None and elig else 9))).sum()),
                                  "base_high_cells": int((L & (pa >= 0.70)).sum()), "modelb_high_cells": int(high.sum()),
                                  "gated_down": n_gated, "upgraded": n_up, "small_areas_removed_cells": n_small,
                                  "lowrate_map": lr_info, "doctrine_gate": dg_info}
    meta["base"] = blabel
    (out / f"meta_modelb{sfx}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"Model B ({blabel}) written to " + str(out) + ": " + "; ".join(
        f"day{k} sev max {v['max_severity'] if v['max_severity'] is not None else '-'} HIGH {v['modelb_high_cells']} (base 70%+: {v["base_high_cells"]})"
        for k, v in meta["days"].items() if isinstance(v, dict)))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--v12", type=Path, default=None)
    ap.add_argument("--v20", type=Path, default=None)
    ap.add_argument("--base", choices=["v12", "v20", "v20d", "v20ec", "v20ens"], default="v12")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(dt.datetime.combine(a.init, dt.time(0)), a.out, a.v12, a.base, a.v20)
