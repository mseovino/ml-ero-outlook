"""Section 69: scale, not flatten - a regime map in place of the flat 0.14 cap (rules: VALIDATION.md section 69).
Days 1-3: current = deployed chain; candidates map the G-conv cells with a leave-one-month-out Platt map per day.
Days 4-5: current = deployed E2 chain (section 66); candidates map the G cells the same way.
    V2A_TAG=2run python -m scripts.cap69   -> output/cap69.txt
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

REPORT = C.OUTPUT / "cap69.txt"
ING = C.PROCESSED / "ingr67"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


CANDS = ("S-v2w", "S-imp")


def regime_map(p, y, valid, day, mask):
    """Leave-one-month-out shrunk Platt map per lead day on the masked (regime) rows, lower only. Returns (mapped
    values for all rows - unchanged outside the mask, {day: full-sample (a, b)})."""
    from scripts.lowrate_cal import apply_map, fit_map
    out = p.copy()
    mo = valid // 100
    full = {}
    for d in np.unique(day[mask]):
        idx = np.where(mask & (day == d))[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a_, b_ = fit_map(p[tr], y[tr], valid[tr])
            out[te] = apply_map(p[te], a_, b_, True)
        full[int(d)] = fit_map(p[idx], y[idx], valid[idx])
    return out, full


def long_history():
    """Descriptive: within the capped regime (2021-09 .. 2025-06, GEFS-only OOF, FFW), how well the model probability
    ranks the flooding cells (AUC) - what a flat cap discards."""
    import pyarrow.dataset as ds
    from sklearn.metrics import roc_auc_score
    from scripts.fit_v12r import group_of
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    cols = ["init", "valid", "day", "iy", "ix", "cape_max", "qpf_mean6max"]
    for rng_, oof, src, days in (("Days 1-3", "oof.parquet", "dataset.parquet", None), ("Days 4-5", "oof45_s64.parquet", "dataset_d15m.parquet", [4, 5])):
        o = pd.read_parquet(C.PROCESSED / oof, columns=["init", "day", "iy", "ix", "prob"])
        flt = (ds.field("init") >= 20210901) & (ds.field("init") <= 20250630)
        if days:
            flt = flt & ds.field("day").isin(days)
        d = ds.dataset(C.PROCESSED / src).to_table(columns=cols, filter=flt).to_pandas().merge(o, on=["init", "day", "iy", "ix"], how="inner")
        lon = grid.LONS[d.ix.values]
        reg = group_of(grid.LATS[d.iy.values], lon)
        with np.errstate(invalid="ignore"):
            rg = (d.prob >= 0.15) & (d.cape_max < 50) & (d.qpf_mean6max < 25.4) & ~((reg == "WEST") & (lon < -117))
        r = d[rg.to_numpy()].reset_index(drop=True)
        y = np.full(len(r), np.nan)
        for v, idx in r.groupby("valid").indices.items():
            if int(v) in F:
                y[idx] = F[int(v)][r.iy.values[idx], r.ix.values[idx]]
        ok = np.isfinite(y)
        regr = group_of(grid.LATS[r.iy.values], grid.LONS[r.ix.values])
        cool = np.isin((r.valid.values // 100) % 100, COOL)
        parts = []
        for nm, m in (("all", ok), ("cool", ok & cool), ("WEST cool", ok & cool & (regr == "WEST"))):
            if y[m].sum() >= 5 and (y[m] == 0).sum() >= 5:
                parts.append(f"{nm} n={int(m.sum())} hits {int(y[m].sum())} AUC {roc_auc_score(y[m], r.prob.values[m]):.2f}")
        log(f"long history {rng_} capped regime: within-regime AUC of the model probability for FFW: " + "; ".join(parts))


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
    log("Section 69: scale, not flatten - regime map in place of the flat 0.14 cap (VALIDATION.md section 69).")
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
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    cands13, nex13, maps13 = {}, {}, {}
    pk = pre[fr.k.values]
    from sklearn.metrics import roc_auc_score
    log(f"Days 1-3 regime (G-conv) rows {int(conv.sum())}: within-regime AUC of the model probability for impact "
        f"{roc_auc_score(lab[conv], pk[conv]):.2f}, for v2w {roc_auc_score(yw[fr.k.values][conv], pk[conv]):.2f}")
    for k, yy in (("S-v2w", yw[fr.k.values].astype(float)), ("S-imp", lab.astype(float))):
        mapped, maps13[k] = regime_map(pk, yy, fr.valid.values, fr.day.values, conv)
        a = pre.copy(); a[fr.k.values[conv]] = mapped[conv]
        cands13[k], nex13[k] = a, int(conv.sum())
        log(f"Days 1-3 {k}: full-sample maps (a, b) " + ", ".join(f"Day {d}: ({ab[0]:.3f}, {ab[1]:.3f})" for d, ab in maps13[k].items()))
        for lo, hi in ((0, 0.05), (0.05, 0.15), (0.15, 0.40), (0.40, 1.01)):
            m = conv & (mapped >= lo) & (mapped < hi)
            log(f"   regime rows mapped to [{lo:.2f},{hi:.2f}): {int(m.sum())}, impact hit {lab[m].mean() if m.any() else np.nan:.3f}, "
                f"v2w {yw[fr.k.values][m].mean() if m.any() else np.nan:.3f} (current: all at 0.14, impact {lab[conv].mean():.3f})")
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
    paths = {"current": C.PROCESSED / "early_detect_preds_s69_current.npz"}
    np.savez_compressed(paths["current"], **{**z, "p_v20": cur})
    for k, a in cands13.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s69_{k}.npz"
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
    fimp = np.load(C.PROCESSED / "ffw_truth.npz"); Fd = dict(zip(fimp["dates"].tolist(), fimp["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp45 = np.zeros(len(base))
    for v, idx in f45.groupby("valid").indices.items():
        if v in Fd:
            imp45[k45[idx]] = Fd[v][f45.iy.values[idx], f45.ix.values[idx]] | (R[v][f45.iy.values[idx], f45.ix.values[idx]] if v in R else False)
    cands45, nex45, maps45 = {}, {}, {}
    i45 = imp45[k45]
    log(f"Days 4-5 regime (G) rows {int(g45.sum())}: within-regime AUC of the model probability for impact "
        f"{roc_auc_score(i45[g45], Wq[g45]):.2f}, for v2w {roc_auc_score(f45.label.values[g45], Wq[g45]):.2f}")
    for k, yy in (("S-v2w", f45.label.values.astype(float)), ("S-imp", i45.astype(float))):
        mapped, maps45[k] = regime_map(Wq, yy, f45.valid.values, f45.day.values, g45)
        q = Wq.copy(); q[g45] = mapped[g45]
        a = base.copy(); a[k45] = q
        cands45[k], nex45[k] = a, int(g45.sum())
        log(f"Days 4-5 {k}: full-sample maps (a, b) " + ", ".join(f"Day {d}: ({ab[0]:.3f}, {ab[1]:.3f})" for d, ab in maps45[k].items()))
        for lo, hi in ((0, 0.05), (0.05, 0.15), (0.15, 0.40), (0.40, 1.01)):
            m = g45 & (mapped >= lo) & (mapped < hi)
            log(f"   regime rows mapped to [{lo:.2f},{hi:.2f}): {int(m.sum())}, impact hit {i45[m].mean() if m.any() else np.nan:.3f} "
                f"(current: all at 0.14, impact {i45[g45].mean():.3f})")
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
    paths = {"current": C.PROCESSED / "early_detect_preds_s69d45_current.npz"}
    np.savez_compressed(paths["current"], **{**z45, "p_v12": cur45})
    for k, a in cands45.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s69d45_{k}.npz"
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
            if "S-v2w" in passing and score[best] - score["S-v2w"] < 0.0005:
                best = "S-v2w"
            log(f"VERDICT {rng_}: {best} passes (section 69) - double checks next, then the user's OK")
        else:
            log(f"VERDICT {rng_}: no candidate passes; nothing changes (section 69)")
    # ---------------- replays (outside the sample) with full-sample maps
    import json
    from scripts import live_modelb, live_v12
    from scripts.build_d45_inputs import OUT as D45_DIR
    cfg = json.loads((C.MODELS / "d45_fixes.json").read_text())
    L = grid.land_mask()
    G2 = group_of(grid.LAT2D, grid.LON2D)
    pacg = (G2 == "WEST") & (grid.LON2D < -117)
    boxes = {"Arizona": (grid.LAT2D > 31) & (grid.LAT2D < 37) & (grid.LON2D > -115) & (grid.LON2D < -109) & L,
             "New Mexico": (grid.LAT2D > 31) & (grid.LAT2D < 37) & (grid.LON2D >= -109) & (grid.LON2D < -103) & L,
             "SW": (grid.LAT2D > 31) & (grid.LAT2D < 38.5) & (grid.LON2D > -115) & (grid.LON2D < -106) & L}
    # 2026-10-30 Day 3 (valid 11/01): the live Days 1-3 chain on the laptop's side-by-side inputs
    init = dt.datetime(2026, 10, 30)
    live = C.OUTPUT / "live" / "20261030"
    pa = np.load(live / "day3_v20.npz")["prob"].astype(float)
    pm, _ = live_modelb.lowrate(init, 3, pa)
    mb = np.load(live / "day3_modelb20.npz")
    sev, tau = mb["severity"], float(mb["tau"])
    capped, _ = live_modelb.doctrine(init, 3, pm, sev, None if np.isnan(tau) else tau, True)
    gm = (capped != pm) & L
    fin_cur = small_rule(capped.astype(np.float32))
    log(f"replay 2026-10-30 Day 3 (valid 11/01): rebuilt first guess vs archived max |diff| {np.abs(fin_cur - mb['prob']).max():.3f}; capped cells {int(gm.sum())}")
    for k in ("current",) + CANDS:
        if k == "current":
            fin = fin_cur
        else:
            a_, b_ = maps13[k][3]
            fin = small_rule(np.where(gm, apply_map(pm, a_, b_, True), capped).astype(np.float32))
        log(f"   {k}: " + "; ".join(f"{bn} max {fin[bm].max():.2f}, >=15% {int((fin[bm] >= .15).sum())}, >=40% {int((fin[bm] >= .40).sum())}"
                                    for bn, bm in boxes.items() if bn != "SW"))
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
        msg = f"replay {ii} Day {day} SW box: E2 raw max {pa[boxes['SW']].max():.2f}, after W {pw_[boxes['SW']].max():.2f}, capped cells {int((g & boxes['SW']).sum())}; "
        for k in ("current",) + CANDS:
            if k == "current":
                q = np.where(g, 0.14, pw_)
            else:
                a_, b_ = maps45[k][day]
                q = np.where(g, apply_map(pw_, a_, b_, True), pw_)
            fin = small_rule(q.astype(np.float32))
            msg += f"{k}: max {fin[boxes['SW']].max():.2f}, >=15% {int((fin[boxes['SW']] >= 0.15).sum())}; "
        log(msg)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
