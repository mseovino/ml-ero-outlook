"""Section 67: ingredient-based exemption from the low-CAPE caps (rules: VALIDATION.md section 67).
Days 1-3: current = deployed chain (as section 58/60); candidates exempt capped cells by GEFS ingredients from G-conv.
Days 4-5: current = deployed E2 chain (section 66); candidates exempt the same way from G.
    V2A_TAG=2run python -m scripts.cap67   -> output/cap67.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "cap67.txt"
ING = C.PROCESSED / "ingr67"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def cond(name, ivt, ups, q24):
    with np.errstate(invalid="ignore"):
        if name == "I":
            return ivt >= 250
        if name == "IQ":
            return (ivt >= 250) & (q24 >= 12.7)
        return ((ivt >= 250) | (ups >= 200)) & (q24 >= 12.7)


CANDS = ("I", "IQ", "IUQ")
_ING = {}


def ing_rows(init, day, iy, ix):
    out = np.full((3, len(init)), np.nan)
    df = pd.DataFrame({"init": init, "day": day})
    for (i, d), idx in df.groupby(["init", "day"]).indices.items():
        i = int(i)
        if i not in _ING:
            p = ING / f"{i}.npz"
            _ING[i] = dict(np.load(p)) if p.exists() else None
        z = _ING[i]
        if z is None or f"{int(d)}_ivt_max" not in z:
            continue
        for j, n in enumerate(("ivt_max", "upslope_mflux_max", "qpf_mean24")):
            out[j, idx] = z[f"{int(d)}_{n}"][iy[idx], ix[idx]]
    return out


def long_history():
    """Descriptive (hypothesis source period): R-G analogue as section 64 but CONUS-wide where the caps apply."""
    import pyarrow.dataset as ds
    from sklearn.linear_model import LogisticRegression
    from scripts.fit_v12r import group_of
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    cols = ["init", "valid", "day", "iy", "ix", "cape_max", "qpf_mean6max", "ivt_max", "upslope_mflux_max", "qpf_mean24"]
    for rng_, oof, src, days in (("Days 1-3", "oof.parquet", "dataset.parquet", None), ("Days 4-5", "oof45_s64.parquet", "dataset_d15m.parquet", [4, 5])):
        o = pd.read_parquet(C.PROCESSED / oof, columns=["init", "day", "iy", "ix", "prob"])
        flt = (ds.field("init") >= 20210901) & (ds.field("init") <= 20250630)
        if days:
            flt = flt & ds.field("day").isin(days)
        d = ds.dataset(C.PROCESSED / src).to_table(columns=cols, filter=flt).to_pandas()
        d = d.merge(o, on=["init", "day", "iy", "ix"], how="inner")
        lon = grid.LONS[d.ix.values]
        reg = group_of(grid.LATS[d.iy.values], lon)
        with np.errstate(invalid="ignore"):
            rg = (d.prob >= 0.15) & (d.cape_max < 50) & (d.qpf_mean6max < 25.4) & ~((reg == "WEST") & (lon < -117))
        r = d[rg.to_numpy()].reset_index(drop=True)
        y = np.full(len(r), np.nan)
        for v, idx in r.groupby("valid").indices.items():
            if int(v) in F:
                y[idx] = F[int(v)][r.iy.values[idx], r.ix.values[idx]]
        r["ffw"] = y
        r = r[np.isfinite(r.ffw)].reset_index(drop=True)
        vd = pd.to_datetime(r.valid.astype(str))
        season = np.where(vd.dt.month >= 10, vd.dt.year, vd.dt.year - 1)
        x = np.log(np.clip(r.prob.to_numpy(), 1e-4, 1 - 1e-4) / (1 - np.clip(r.prob.to_numpy(), 1e-4, 1 - 1e-4)))[:, None]
        q = np.zeros(len(r))
        for s in np.unique(season):
            tr, te = season != s, season == s
            q[te] = LogisticRegression(C=1e4).fit(x[tr], r.ffw.values[tr].astype(int)).predict_proba(x[te])[:, 1]
        cool = np.isin(vd.dt.month.to_numpy(), COOL)
        regr = group_of(grid.LATS[r.iy.values], grid.LONS[r.ix.values])
        log(f"long history {rng_} capped-regime cells (2021-09 .. 2025-06, FFW): {len(r):,}, FFW rate {r.ffw.mean():.4f}")
        for k in CANDS:
            ex = cond(k, r.ivt_max.to_numpy(), r.upslope_mflux_max.to_numpy(), r.qpf_mean24.to_numpy())
            parts = []
            for nm, m in (("all", np.ones(len(r), bool)), ("cool", cool), ("WEST cool", cool & (regr == "WEST"))):
                a, b = m & ex, m & ~ex
                parts.append(f"{nm}: exempt n={a.sum()} hits {int(r.ffw[a].sum())} O/E {r.ffw[a].sum() / max(q[a].sum(), 1e-9):.2f} | capped O/E {r.ffw[b].sum() / max(q[b].sum(), 1e-9):.2f}")
            log(f"   {k}: " + "; ".join(parts))


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import COOL as COOL45, frame45, gap45, west_summer_pod45
    from scripts.doctrine_gate import gates, west_summer_pod
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import deployed
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 67: ingredient-based exemption from the low-CAPE caps (VALIDATION.md section 67).")
    long_history()
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    month = (df.valid // 100 % 100).to_numpy()
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    # ---------------- Days 1-3
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    conv, _, _ = gates(fr, pre[fr.k.values], sev)
    cur = pre.copy(); cur[fr.k.values[conv]] = 0.14
    ref = np.load(C.PROCESSED / "early_detect_preds_s60_current.npz")["p_v20"]
    both = np.isfinite(cur) & np.isfinite(ref)
    log(f"reproduction Days 1-3 (current vs section 60 current): max |diff| {np.max(np.abs(cur[both] - ref[both])):.2e}")
    ivt, ups, q24 = ing_rows(fr.init.values, fr.day.values, fr.iy.values, fr.ix.values)
    log(f"ingredients finite on {np.isfinite(ivt[conv]).mean():.1%} of G-conv rows ({int(conv.sum())})")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    cands13, nex13 = {}, {}
    frm = fr.month.to_numpy()
    for k in CANDS:
        ex = conv & cond(k, ivt, ups, q24)
        a = pre.copy(); a[fr.k.values[conv & ~ex]] = 0.14
        cands13[k], nex13[k] = a, int(ex.sum())
        slg = (cur[fr.k.values] >= 0.15)
        log(f"Days 1-3 {k}: exempted {int(ex.sum())} of {int(conv.sum())} capped rows (" + ", ".join(
            f"{r} {int((ex & (fr.region == r).to_numpy()).sum())}" for r in REGS) + f"; cool {int((ex & np.isin(frm, COOL)).sum())}); "
            f"impact hit exempted {lab[ex].mean() if ex.any() else np.nan:.3f} vs still capped {lab[conv & ~ex].mean() if (conv & ~ex).any() else np.nan:.3f} "
            f"vs ordinary SLGT+ {lab[slg & ~conv].mean():.3f}; v2w {yw[fr.k.values][ex].mean() if ex.any() else np.nan:.3f} / "
            f"{yw[fr.k.values][conv & ~ex].mean():.3f} / {yw[fr.k.values][slg & ~conv].mean():.3f}")
    m3 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    sc13 = {}
    for tn, y in (("impact", imp), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, y, df, m3)
        for k, a in cands13.items():
            T1 = fit_v20.cat_table(a, y, df, m3)
            sc13[(tn, k)] = (bss(T0), bss(T1), p_worse(T1, T0))
            log(f"Days 1-3 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {sc13[(tn, k)][2]:.0%})")
    ok67 = {k: True for k in cands13}
    for nm, mm in (("cool", m3 & np.isin(month, COOL)), ("WEST cool", m3 & np.isin(month, COOL) & (grp == "WEST")),
                   ("warm", m3 & ~np.isin(month, COOL))):
        T0 = fit_v20.cat_table(cur, imp, df, mm)
        row = []
        for k, a in cands13.items():
            T1 = fit_v20.cat_table(a, imp, df, mm)
            pw = p_worse(T1, T0)
            row.append(f"{k} {bss(T1):.4f} ({pw:.0%})")
            if nm != "warm" and bss(T1) < bss(T0) - 0.001 and pw >= 0.8:
                ok67[k] = False
        log(f"Days 1-3 impact {nm}: current {bss(T0):.4f} -> " + ", ".join(row))
    paths = {"current": C.PROCESSED / "early_detect_preds_s67_current.npz"}
    np.savez_compressed(paths["current"], **{**z, "p_v20": cur})
    for k, a in cands13.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s67_{k}.npz"
        np.savez_compressed(paths[k], **{**z, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")
    pod = lambda k: sum(res[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(res[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    log("Days 1-3 (v2w): weighted CSI " + ", ".join(f"{k} {res[k][0]:.4f}" for k in res) + "; 40% POD " + ", ".join(f"{k} {pod(k):.3f}" for k in res))
    wsp = {k: west_summer_pod(a, z, U) for k, a in {"current": cur, **cands13}.items()}
    log("WEST Jun-Sep 15% POD Days 1-3: " + ", ".join(f"{k} {p:.3f} (n={n})" for k, (p, n) in wsp.items()))
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    Ub = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs = []
    for v, g0 in res["current"][2].items():
        if v not in Ub:
            continue
        pp = ndi.gaussian_filter(np.where(Lm, Ub[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        for foot in systems_for(v, pp, {1: ({"FG-v20": g0},) if g0 is not None else None}, W):
            rr = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(pp[foot].max())))
            for k in res:
                g = res[k][2].get(v)
                if g is not None:
                    rr[k] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(rr)
    sy = pd.DataFrame(recs).dropna()
    ok4 = {k: True for k in cands13}
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in res}
        for k in cands13:
            if pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                ok4[k] = False
        log(f"   Day 1 systems {reg:7s} n={len(q):3d}: peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in res))
    pass13 = {}
    for k in cands13:
        s = sc13[("impact", k)]
        r = [not (s[1] < s[0] - 0.001 and s[2] >= 0.8), res[k][0] >= 0.98 * res["current"][0], pod(k) >= 0.99 * pod("current"),
             ok4[k], wsp[k][0] >= 0.95 * wsp["current"][0], ok67[k]]
        pass13[k] = all(r)
        log(f"Days 1-3 {k}: (1) {r[0]} (2) {r[1]} (3) {r[2]} (4) {r[3]} (5) {r[4]} (6)+(7) {r[5]} -> {'PASS' if all(r) else 'FAIL'}")
    # ---------------- Days 4-5 (deployed E2 chain)
    yo = z["label"].astype(float)
    Aon, _, _ = addon_matrix(df)
    XE = np.hstack([Xc, Aon, eps_rows(df, True)])
    fit_v20.fit = lr_fit(1.0)
    e2 = np.full(len(df), np.nan)
    for day in (4, 5):
        fit_v12.rng = np.random.default_rng(0)
        pp, _, _, _ = fit_v20.preds(XE, yo, df, day, False)
        e2[(df.day == day).to_numpy()] = pp[(df.day == day).to_numpy()]
    z45 = {k: z0[k] for k in z0.files}
    f45 = frame45(z45)
    f45["label"] = yw[f45.k.values]
    k45 = f45.k.values
    base = z45["p_v12"].astype(float).copy()
    p = np.where(np.isfinite(e2[k45]), e2[k45], f45.p_v12.to_numpy(float))
    Wq = p.copy()
    mo = (f45.valid // 100).to_numpy()
    for day in (4, 5):
        dm = (f45.day == day).to_numpy() & (f45.region == "WEST").to_numpy() & f45.month.isin(COOL45).to_numpy() & (p >= 0.05) & (f45.cape_max.to_numpy() < 500)
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a_, b_ = fit_map(p[tr], f45.label.values[tr], f45.valid.values[tr])
            Wq[te] = apply_map(p[te], a_, b_, True)
    rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
    pac = (f45.region == "WEST").to_numpy() & (grid.LON2D[f45.iy, f45.ix] < -117)
    with np.errstate(invalid="ignore"):
        g45 = (Wq >= 0.15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
    cur45 = base.copy(); q = Wq.copy(); q[g45] = 0.14; cur45[k45] = q
    ref = np.load(C.PROCESSED / "early_detect_preds_s66_E2.npz")["p_v12"]
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base)
    log(f"reproduction Days 4-5 (current E2 chain vs section 66 E2): max |diff| {np.nanmax(np.abs(cur45[m45] - ref[m45])):.2e}")
    ivt5, ups5, q245 = ing_rows(f45.init.values, f45.day.values, f45.iy.values, f45.ix.values)
    log(f"ingredients finite on {np.isfinite(ivt5[g45]).mean():.1%} of Days 4-5 G rows ({int(g45.sum())})")
    fimp = np.load(C.PROCESSED / "ffw_truth.npz"); Fd = dict(zip(fimp["dates"].tolist(), fimp["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp45 = np.zeros(len(base))
    for v, idx in f45.groupby("valid").indices.items():
        if v in Fd:
            imp45[k45[idx]] = Fd[v][f45.iy.values[idx], f45.ix.values[idx]] | (R[v][f45.iy.values[idx], f45.ix.values[idx]] if v in R else False)
    cands45, nex45 = {}, {}
    for k in CANDS:
        ex = g45 & cond(k, ivt5, ups5, q245)
        q = Wq.copy(); q[g45 & ~ex] = 0.14
        a = base.copy(); a[k45] = q
        cands45[k], nex45[k] = a, int(ex.sum())
        log(f"Days 4-5 {k}: exempted {int(ex.sum())} of {int(g45.sum())} capped rows (" + ", ".join(
            f"{r} {int((ex & (f45.region == r).to_numpy()).sum())}" for r in REGS) + f"); impact hit exempted "
            f"{imp45[k45][ex].mean() if ex.any() else np.nan:.3f} vs still capped {imp45[k45][g45 & ~ex].mean() if (g45 & ~ex).any() else np.nan:.3f} "
            f"vs ordinary SLGT+ {imp45[k45][(Wq >= 0.15) & ~g45].mean():.3f}")
    rb = {}
    for tn, y in (("impact", imp45), ("v2w", yw), ("official", yo)):
        T0 = fit_v20.cat_table(cur45, y, df, m45)
        for k, a in cands45.items():
            T1 = fit_v20.cat_table(a, y, df, m45)
            rb[(tn, k)] = (bss(T0), bss(T1), p_worse(T1, T0))
            log(f"Days 4-5 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {rb[(tn, k)][2]:.0%})")
    g67 = {k: True for k in cands45}
    for nm, mm in (("cool", m45 & np.isin(month, COOL)), ("warm", m45 & ~np.isin(month, COOL)),
                   ("held-back Jul-Oct 2026", m45 & (df.init >= fit_v12.HOLD_START).to_numpy()),
                   ("WEST cool (reported)", m45 & np.isin(month, COOL) & (grp == "WEST"))):
        T0 = fit_v20.cat_table(cur45, imp45, df, mm)
        row = []
        for k, a in cands45.items():
            T1 = fit_v20.cat_table(a, imp45, df, mm)
            pw = p_worse(T1, T0)
            row.append(f"{k} {bss(T1):.4f} ({pw:.0%})")
            if not nm.startswith("WEST") and bss(T1) < bss(T0) - 0.001 and pw >= 0.8:
                g67[k] = False
        log(f"Days 4-5 impact {nm}: current {bss(T0):.4f} -> " + ", ".join(row))
    gaps = {k: gap45(a, z45, W, cell_cwa, tree, ids)[0] for k, a in {"current": cur45, **cands45}.items()}
    log("Days 4-5 office gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    paths = {"current": C.PROCESSED / "early_detect_preds_s67d45_current.npz"}
    np.savez_compressed(paths["current"], **{**z45, "p_v12": cur45})
    for k, a in cands45.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s67d45_{k}.npz"
        np.savez_compressed(paths[k], **{**z45, "p_v12": a})
    res45 = builds(list(paths.items()), "ufvs_v2w_masked")

    def wcsi45(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (4, 5):
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod15 = lambda st: sum(st[("FG", 0.15, d)][0] for d in (4, 5)) / max(sum(st[("FG", 0.15, d)][1] for d in (4, 5)), 1)
    for k in res45:
        log(f"Days 4-5 (v2w): weighted CSI {k} {wcsi45(res45[k][1]):.4f}; 15% POD {pod15(res45[k][1]):.3f}")
    wsp45 = {k: west_summer_pod45(a, z45, U) for k, a in {"current": cur45, **cands45}.items()}
    pass45 = {}
    for k in cands45:
        prim = rb[("impact", k)][1] >= rb[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res45[k][1]) >= 0.97 * pod15(res45["current"][1])
        g2 = wcsi45(res45[k][1]) >= 0.97 * wcsi45(res45["current"][1]) and rb[("official", k)][1] >= rb[("official", k)][0] - 0.005
        g3 = not (rb[("impact", k)][1] < rb[("impact", k)][0] - 0.001 and rb[("impact", k)][2] >= 0.8)
        g5 = wsp45[k][0] >= 0.95 * wsp45["current"][0]
        pass45[k] = prim and g1 and g2 and g3 and g5 and g67[k]
        log(f"Days 4-5 {k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G5 {g5}; G6+G7 {g67[k]} -> {'PASS' if pass45[k] else 'FAIL'}")
    for rng_, ps, score, nex in (("Days 1-3", pass13, {k: sc13[("impact", k)][1] for k in pass13}, nex13),
                                 ("Days 4-5", pass45, {k: rb[("impact", k)][1] for k in pass45}, nex45)):
        passing = [k for k in ps if ps[k]]
        if passing:
            best = max(passing, key=lambda k: score[k])
            near = [k for k in passing if score[best] - score[k] < 0.0005]
            best = min(near, key=lambda k: nex[k])
            log(f"VERDICT {rng_}: {best} passes (section 67) - double checks next, then the user's OK")
        else:
            log(f"VERDICT {rng_}: no candidate passes; nothing changes (section 67)")
    # ---------------- replays (outside the sample): 2026-10-28 Day 5 and 2026-10-29 Day 4, Southwest box
    import json
    from scripts import live_v12
    from scripts.build_d45_inputs import OUT as D45_DIR
    cfg = json.loads((C.MODELS / "d45_fixes.json").read_text())
    L = grid.land_mask()
    sw = (grid.LAT2D > 31) & (grid.LAT2D < 38.5) & (grid.LON2D > -115) & (grid.LON2D < -106) & L
    G2 = group_of(grid.LAT2D, grid.LON2D)
    pacg = (G2 == "WEST") & (grid.LON2D < -117)
    for ii, day in ((20261028, 5), (20261029, 4)):
        out = Path(os.environ.get("TEMP", "/tmp")) / f"cap67_{ii}"
        out.mkdir(parents=True, exist_ok=True)
        if not (out / f"day{day}_v12e.npz").exists():
            live_v12.run(dt.datetime(ii // 10000, ii // 100 % 100, ii % 100), out)
        pa = np.load(out / f"day{day}_v12e.npz")["prob"].astype(float)
        d45 = np.load(D45_DIR / f"{ii}.npz")
        cape = d45[f"{day}_cape_max"].astype(float)
        rate = np.fmax(d45[f"{day}_ag_peak6"].astype(float), d45[f"{day}_gf_peak6"].astype(float))
        a, b = cfg["w_maps_e2"][str(day)]
        with np.errstate(invalid="ignore"):
            mw = (G2 == "WEST") & (pa >= 0.05) & np.isfinite(cape) & (cape < 500)
            pw_ = np.where(mw, apply_map(pa, a, b, True), pa)
            g = (pw_ >= 0.15) & np.isfinite(cape) & (cape < 50) & np.isfinite(rate) & (rate < 1.0) & ~pacg
        zi = np.load(ING / f"{ii}.npz")
        iv, up, qq = (zi[f"{day}_{n}"] for n in ("ivt_max", "upslope_mflux_max", "qpf_mean24"))
        msg = (f"replay {ii} Day {day} SW box: E2 raw max {pa[sw].max():.2f}, after W {pw_[sw].max():.2f}, capped cells {int((g & sw).sum())} "
               f"(IVT max {iv[sw & g].max() if (sw & g).any() else np.nan:.0f}, 24-h QPF max {qq[sw & g].max() if (sw & g).any() else np.nan:.1f} mm); ")
        for k in ("current",) + CANDS:
            ex = np.zeros_like(g) if k == "current" else (g & cond(k, iv, up, qq))
            fin = small_rule(np.where(g & ~ex, 0.14, pw_).astype(np.float32))
            msg += f"{k}: max {fin[sw].max():.2f}, SLGT+ {int((fin[sw] >= 0.15).sum())}; "
        log(msg)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
