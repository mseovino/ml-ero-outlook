"""Section 58: moisture-anomaly exemption from the doctrine gates (G-AR). Rules: VALIDATION.md section 58.
Days 1-3: current = deployed chain (HFA + urban out-of-sample, R-east + 36c maps, G-conv); candidates X2 / X15 exempt
cells with GEFS PW anomaly >= 2.0 / 1.5 from G-conv. Rules as section 42 (1)-(5).
Days 4-5: current = deployed W+G on v1.2; candidates exempt the same cells from G. Rules as section 44 (standing standard).
    V2A_TAG=2run python -m scripts.gar58   -> output/gar58.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "gar58.txt"
ANOM = C.PROCESSED / "pw_anom58.npz"
CLIM = C.MODELS / "pwat_clim_2024cal.npz"
CANDS = {"X2": 2.0, "X15": 1.5}


def _pw_one(init_i):
    """GEFS ensemble-mean PW (mm) per lead day 1-5 (day window mean), NaN where the hours are missing."""
    from ero import gefs
    init = dt.datetime(init_i // 10000, init_i // 100 % 100, init_i % 100)
    out = np.full((5, grid.NY, grid.NX), np.nan, np.float32)
    try:
        c = gefs.load_cycle(init, ext=True)
    except Exception:
        return init_i, out
    fh = list(c["fhrs"])
    for d in range(1, 6):
        win = C.day_fhrs(d)
        if set(win) <= set(fh):
            out[d - 1] = c["mean_pwat"][[fh.index(f) for f in win]].mean(0)
    return init_i, out


def pw_anomaly(inits):
    """{init: (5, NY, NX) standardized anomaly vs the valid month}; cached in data/processed/pw_anom58.npz."""
    have = {}
    if ANOM.exists():
        z = np.load(ANOM)
        have = {int(i): a for i, a in zip(z["inits"], z["anom"])}
    todo = [i for i in inits if i not in have]
    if todo:
        cl = np.load(CLIM)
        with ProcessPoolExecutor(6) as ex:
            for i, pw in ex.map(_pw_one, todo, chunksize=4):
                a = np.full_like(pw, np.nan)
                for d in range(5):
                    v = dt.date(i // 10000, i // 100 % 100, i % 100) + dt.timedelta(days=d)
                    a[d] = (pw[d] - cl["mean"][v.month - 1]) / np.maximum(cl["std"][v.month - 1], 1e-3)
                have[i] = a
        keys = sorted(have)
        np.savez_compressed(ANOM, inits=np.array(keys), anom=np.stack([have[k] for k in keys]))
    return have


def row_anom(A, init, day, iy, ix):
    out = np.full(len(init), np.nan)
    df = pd.DataFrame({"init": init, "day": day})
    for (i, d), idx in df.groupby(["init", "day"]).indices.items():
        if int(i) in A:
            out[idx] = A[int(i)][int(d) - 1][iy[idx], ix[idx]]
    return out


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import frame45, gap45, west_summer_pod45, COOL as COOL45
    from scripts.doctrine_gate import gates, west_summer_pod
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import deployed
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 58: moisture-anomaly exemption from the doctrine gates (VALIDATION.md section 58)."]
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    A = pw_anomaly(sorted(int(i) for i in np.unique(z["init"])))
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    # ---------------- Days 1-3
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)  # maps, before G-conv (as live)
    b = pre[fr.k.values]
    conv, _, _ = gates(fr, b, sev)
    an = row_anom(A, fr.init.values, fr.day.values, fr.iy.values, fr.ix.values)
    cl = np.load(CLIM)  # consistency: our day-window PW (back from the anomaly) vs the ingredient pwat_mean
    mon = fr.month.to_numpy() - 1
    pwc = an * cl["std"][mon, fr.iy.values, fr.ix.values] + cl["mean"][mon, fr.iy.values, fr.ix.values]
    ok = np.isfinite(pwc) & np.isfinite(fr.pwat_mean.to_numpy(float))
    lines.append(f"PW consistency Days 1-3 (ours vs ingredient pwat_mean): max |diff| {np.max(np.abs(pwc[ok] - fr.pwat_mean.to_numpy(float)[ok])):.3f} mm on {ok.sum():,} rows")
    cur = pre.copy(); cur[fr.k.values[conv]] = 0.14
    cands13 = {}
    for k, t in CANDS.items():
        ex = conv & (an >= t)
        a = pre.copy(); a[fr.k.values[conv & ~ex]] = 0.14
        cands13[k] = a
        lab_imp = impact_labels(fr)[0]
        lines.append(f"Days 1-3 {k}: G-conv rows {int(conv.sum())}, exempted {int(ex.sum())} (" + ", ".join(
            f"{r} {int((ex & (fr.region == r).to_numpy()).sum())}" for r in ("NE", "SE", "MDWST", "PLAINS", "WEST")) +
            f"); exempted impact rate {lab_imp[ex].mean() if ex.any() else float('nan'):.3f} vs still capped "
            f"{lab_imp[conv & ~ex].mean() if (conv & ~ex).any() else float('nan'):.3f}")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    m3 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    ok1 = {}
    for tn, y in (("impact", imp), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, y, df, m3)
        for k, a in cands13.items():
            T1 = fit_v20.cat_table(a, y, df, m3)
            pw = p_worse(T1, T0)
            lines.append(f"Days 1-3 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
            if tn == "impact":
                ok1[k] = (not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8), bss(T1))
    paths = {"current": C.PROCESSED / "early_detect_preds_s58_current.npz"}
    np.savez_compressed(paths["current"], **{**z, "p_v20": cur})
    for k, a in cands13.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s58_{k}.npz"
        np.savez_compressed(paths[k], **{**z, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")
    pod = lambda k: sum(res[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(res[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    lines.append("Days 1-3 (v2w): weighted CSI " + ", ".join(f"{k} {res[k][0]:.4f}" for k in res) + "; 40% POD " + ", ".join(f"{k} {pod(k):.3f}" for k in res))
    wsp = {k: west_summer_pod(a, z, U) for k, a in {"current": cur, **cands13}.items()}
    lines.append("WEST Jun-Sep 15% POD Days 1-3: " + ", ".join(f"{k} {p:.3f} (n={n})" for k, (p, n) in wsp.items()))
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    Ub = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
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
        lines.append(f"   Day 1 systems {reg:7s} n={len(q):3d}: peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in res))
    pass13 = {}
    for k in cands13:
        r = [ok1[k][0], res[k][0] >= 0.98 * res["current"][0], pod(k) >= 0.99 * pod("current"), ok4[k], wsp[k][0] >= 0.95 * wsp["current"][0]]
        pass13[k] = all(r)
        lines.append(f"Days 1-3 {k}: (1) {r[0]} (2) {r[1]} (3) {r[2]} (4) {r[3]} (5) {r[4]} -> {'PASS' if all(r) else 'FAIL'}")
    # ---------------- Days 4-5
    z45 = {k: z0[k] for k in z0.files}
    y45, U45 = truth_labels("ufvs_v2w_masked", z45)
    f45 = frame45(z45)
    f45["label"] = y45[f45.k.values]
    base = z45["p_v12"].astype(float).copy()
    p = f45.p_v12.to_numpy(float)
    W_ = p.copy()  # deployed W: LOMO maps, WEST Oct-May, >= 5%, CAPE < 500
    for day in (4, 5):
        dm = (f45.day == day).to_numpy() & (f45.region == "WEST").to_numpy() & f45.month.isin(COOL45).to_numpy() & (p >= 0.05) & (f45.cape_max.to_numpy() < 500)
        mo = (f45.valid // 100).to_numpy()
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a_, b_ = fit_map(p[tr], f45.label.values[tr], f45.valid.values[tr])
            W_[te] = apply_map(p[te], a_, b_, True)
    rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
    pac = (f45.region == "WEST").to_numpy() & (grid.LON2D[f45.iy, f45.ix] < -117)
    with np.errstate(invalid="ignore"):
        g45 = (W_ >= 0.15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
    an45 = row_anom(A, f45.init.values, f45.day.values, f45.iy.values, f45.ix.values)
    cur45 = base.copy(); q = W_.copy(); q[g45] = 0.14; cur45[f45.k.values] = q
    fimp = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(fimp["dates"].tolist(), fimp["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp45 = np.zeros(len(base))
    for v, idx in f45.groupby("valid").indices.items():
        if v in F:
            imp45[f45.k.values[idx]] = F[v][f45.iy.values[idx], f45.ix.values[idx]] | (R[v][f45.iy.values[idx], f45.ix.values[idx]] if v in R else False)
    cands45 = {}
    for k, t in CANDS.items():
        ex = g45 & (an45 >= t)
        q = W_.copy(); q[g45 & ~ex] = 0.14
        a = base.copy(); a[f45.k.values] = q
        cands45[k] = a
        lines.append(f"Days 4-5 {k}: G rows {int(g45.sum())}, exempted {int(ex.sum())}; exempted impact rate "
                     f"{imp45[f45.k.values][ex].mean() if ex.any() else float('nan'):.3f} vs still capped "
                     f"{imp45[f45.k.values][g45 & ~ex].mean() if (g45 & ~ex).any() else float('nan'):.3f}")
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base)
    rb = {}
    for tn, y in (("impact", imp45), ("v2w", y45), ("official", z45["label"].astype(float))):
        T0 = fit_v20.cat_table(cur45, y, df, m45)
        for k, a in cands45.items():
            T1 = fit_v20.cat_table(a, y, df, m45)
            pw = p_worse(T1, T0)
            rb[(tn, k)] = (bss(T0), bss(T1), pw)
            lines.append(f"Days 4-5 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gaps = {k: gap45(a, z45, W, cell_cwa, tree, ids)[0] for k, a in {"current": cur45, **cands45}.items()}
    lines.append("Days 4-5 office gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    paths = {"current": C.PROCESSED / "early_detect_preds_s58d45_current.npz"}
    np.savez_compressed(paths["current"], **{**z45, "p_v12": cur45})
    for k, a in cands45.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s58d45_{k}.npz"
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
        lines.append(f"Days 4-5 (v2w): weighted CSI {k} {wcsi45(res45[k][1]):.4f}; 15% POD {pod15(res45[k][1]):.3f}")
    wsp45 = {k: west_summer_pod45(a, z45, U45) for k, a in {"current": cur45, **cands45}.items()}
    pass45 = {}
    for k in cands45:
        prim = rb[("impact", k)][1] >= rb[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res45[k][1]) >= 0.97 * pod15(res45["current"][1])
        g2 = wcsi45(res45[k][1]) >= 0.97 * wcsi45(res45["current"][1]) and rb[("official", k)][1] >= rb[("official", k)][0] - 0.005
        g3 = not (rb[("impact", k)][1] < rb[("impact", k)][0] - 0.001 and rb[("impact", k)][2] >= 0.8)
        g5 = wsp45[k][0] >= 0.95 * wsp45["current"][0]
        pass45[k] = prim and g1 and g2 and g3 and g5
        lines.append(f"Days 4-5 {k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G5 {g5} -> {'PASS' if pass45[k] else 'FAIL'}")
    for rng_, ps, score in (("Days 1-3", pass13, {k: ok1[k][1] for k in pass13}), ("Days 4-5", pass45, {k: rb[("impact", k)][1] for k in pass45})):
        passing = [k for k in ps if ps[k]]
        if passing:
            best = max(passing, key=lambda k: score[k])
            if "X2" in passing and score[best] - score["X2"] < 0.0005:
                best = "X2"
            lines.append(f"VERDICT {rng_}: {best} passes (section 58) - deployment needs the user's OK")
        else:
            lines.append(f"VERDICT {rng_}: not adopted; nothing changes (section 58)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
