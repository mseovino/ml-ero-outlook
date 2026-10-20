"""Section 48 / 48b: ECMWF instability alongside GEFS (rules: VALIDATION.md section 48, written before any data).

Inputs: data/processed/ec_cape (IFS HRES, scripts/ecmwf_cape.py) and ec_ens_cape (IFS ENS, scripts/ecmwf_ens_cape.py),
both from the previous 12Z run. Days 1-3 candidates on the deployed first guess (v2.0 + R-east + 36c + G-conv):
G-ec / G-ens (gates and map regimes use max(GEFS CAPE, ECMWF CAPE)), F-ec / F-ens (v2.0 refit with ECMWF inputs),
and the combinations. Days 4-5: G-ec / G-ens on the deployed W+G. Missing ECMWF values -> GEFS only.
    V2A_TAG=2run python -m scripts.ec_instability   -> output/ec_instability.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "ec_instability.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
SRC = {"ec": ("ec_cape", ["ec_cape_max"]), "ens": ("ec_ens_cape", ["ens_mean", "ens_p1000"])}


def ec_columns(df, src):
    """{key: values for df rows} and {key + '_n': 3x3-cell neighbourhood max} from the per-init ECMWF files."""
    folder, keys = SRC[src]
    out = {k: np.full(len(df), np.nan, np.float32) for k in keys}
    out.update({k + "_n": np.full(len(df), np.nan, np.float32) for k in keys})
    for init, idx in df.groupby("init").indices.items():
        p = C.PROCESSED / folder / f"{init}.npz"
        if not p.exists():
            continue
        f = np.load(p)
        for day, j in df.iloc[idx].groupby("day").indices.items():
            rows = idx[j]
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            for k in keys:
                g = f[f"{int(day)}_{k}"]
                out[k][rows] = g[iy, ix]
                out[k + "_n"][rows] = ndi.maximum_filter(np.nan_to_num(g, nan=-1.0), size=3)[iy, ix]
    for k in keys:
        out[k + "_n"][out[k + "_n"] < 0] = np.nan
    return out


def deployed(fr, base_full, yw):
    """habit_layer.deployed_base with an explicit full-length v2.0 base (R-east LOMO + 36c West Oct-May LOMO)."""
    from scripts.lowrate_cal import CANDS, apply_map, corrected, fit_map, regime
    base = corrected(fr, len(base_full), base=base_full, cands={"R-east": CANDS["R-east"]})["R-east"]
    q = fr.copy()
    q["label"] = yw[q.k.values]
    for day in (1, 2, 3):
        d = q[(q.day == day) & (q.p_v20 >= 0.05) & (q.region == "WEST") & q.month.isin(COOL)]
        d = d[regime(day, d).to_numpy()]
        mo = (d.valid // 100).to_numpy()
        for mm in np.unique(mo):
            tr, te = mo != mm, mo == mm
            a, b = fit_map(d.p_v20.values[tr], d.label.values[tr], d.valid.values[tr])
            base[d.k.values[te]] = apply_map(d.p_v20.values[te], a, b, True)
    return base


def with_gconv(fr, base, sev):
    from scripts.doctrine_gate import gates
    conv, _, _ = gates(fr, base[fr.k.values], sev)
    out = base.copy()
    out[fr.k.values[conv]] = 0.14
    return out, int(conv.sum())


def main():
    from scripts import fit_v12, fit_v20
    from scripts.doctrine_gate import west_summer_pod
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 48 / 48b: ECMWF instability alongside GEFS (VALIDATION.md section 48)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    ec = {s: ec_columns(fr, s) for s in SRC}
    lines.append("coverage of frame rows: HRES " + f"{np.isfinite(ec['ec']['ec_cape_max']).mean():.3f}, ENS {np.isfinite(ec['ens']['ens_mean']).mean():.3f}")
    gefs = fr.cape_max.to_numpy(float)
    for s, k in (("ec", "ec_cape_max"), ("ens", "ens_mean")):
        e = ec[s][k]
        m = np.isfinite(e) & np.isfinite(gefs)
        lines.append(f"  {k}: median {np.nanmedian(e):.0f} J/kg vs GEFS {np.nanmedian(gefs[m]):.0f}; share of rows where ECMWF >= 2x GEFS "
                     f"{np.mean(e[m] >= 2 * np.maximum(gefs[m], 1)):.2f}")
    # ---------------- Days 1-3 ----------------
    cur0 = deployed(fr, z["p_v20"].astype(float), yw)
    cur, ng = with_gconv(fr, cur0, sev)
    cands = {}

    def gate_variant(src, key):
        f2 = fr.copy()
        e = ec[src][key]
        f2["cape_max"] = np.where(np.isfinite(e), np.fmax(gefs, e), gefs)
        b0 = deployed(f2, z["p_v20"].astype(float), yw)
        return f2, b0

    for nm, src, key in (("G-ec", "ec", "ec_cape_max"), ("G-ens", "ens", "ens_mean")):
        f2, b0 = gate_variant(src, key)
        cands[nm], n2 = with_gconv(f2, b0, sev)
        lines.append(f"{nm}: G-conv gated rows {ng} -> {n2}; rows whose map value changed {int((np.abs(b0 - cur0) > 1e-9).sum())}")
    # v2.0 refit (exactly as early_detect phase A) with added inputs
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)  # official labels, as the live v2.0 (df.label follows ERO_TRUTH = v2w here)
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    full = ec_columns(df[["init", "day", "iy", "ix"]].assign(init=df.init.values), "ec")
    fullE = ec_columns(df[["init", "day", "iy", "ix"]].assign(init=df.init.values), "ens")
    gf = np.full(len(df), np.nan); gf[fr.k.values] = gefs
    lg = lambda v: np.log1p(np.nan_to_num(np.where(np.isfinite(v), v, gf), nan=0.0).clip(0) / 1000.0)
    extra = {"F-ec": np.column_stack([lg(full["ec_cape_max"]), lg(full["ec_cape_max_n"])]),
             "F-ens": np.column_stack([lg(fullE["ens_mean"]), np.nan_to_num(fullE["ens_p1000"], nan=0.0)])}
    fit_v20.fit = lr_fit(1.0)

    def v20(X):
        out = np.full(len(df), np.nan)
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            p, *_ = fit_v20.preds(X, y, df, day, True)
            m = (df.day == day).to_numpy()
            out[m] = p[m]
        return out
    rep = v20(X20)
    lines.append(f"reproduction check (v2.0 refit vs cached, Days 1-3): max |diff| {np.nanmax(np.abs(rep - z['p_v20'])):.2e}")
    for nm, Xe in extra.items():
        pn = v20(np.hstack([X20, Xe]))
        base_full = z["p_v20"].astype(float).copy()
        m = np.isfinite(pn) & (z["day"] <= 3)
        base_full[m] = pn[m]
        f3 = fr.copy(); f3["p_v20"] = base_full[fr.k.values]
        cands[nm], _ = with_gconv(f3, deployed(f3, base_full, yw), sev)
        g = nm.replace("F", "G")
        f2, _ = gate_variant(*(("ec", "ec_cape_max") if nm == "F-ec" else ("ens", "ens_mean")))
        f4 = f2.copy(); f4["p_v20"] = base_full[fr.k.values]
        cands[f"{g}+{nm}"], _ = with_gconv(f4, deployed(f4, base_full, yw), sev)
        lines.append(f"{nm}: refit done; Days 1-3 cells >= 40% current {int((cur[fr.k.values] >= .4).sum())} -> {int((cands[nm][fr.k.values] >= .4).sum())}")
    # scoring Days 1-3 (standing standard; office gap as primary (b))
    lab, _, _ = impact_labels(fr)
    m3 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    imp_all = np.zeros(len(df)); imp_all[fr.k.values] = lab
    prim, g2b, g3 = {}, {}, {}
    T0s = {}
    for tn, yy in (("impact", imp_all), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, yy, df, m3); T0s[tn] = T0
        for k, arr in cands.items():
            T1 = fit_v20.cat_table(arr, yy, df, m3)
            pw = p_worse(T1, T0)
            lines.append(f"fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
            if tn == "impact":
                prim[k] = bss(T1) > bss(T0)
                g3[k] = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
            if tn == "official":
                g2b[k] = bss(T1) >= bss(T0) - 0.005
    wcm = np.zeros(len(df), bool); wcm[fr.k.values[(fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy()]] = True
    swm = np.zeros(len(df), bool); swm[fr.k.values[(fr.region == "WEST").to_numpy() & fr.month.isin([6, 7, 8, 9]).to_numpy()]] = True
    for nm_, mm in (("WEST Oct-May", wcm), ("WEST Jun-Sep", swm)):
        lines.append(f"diagnostic impact fair BSS {nm_}: current {bss(fit_v20.cat_table(cur, imp_all, df, m3 & mm)):.4f}; " +
                     ", ".join(f"{k} {bss(fit_v20.cat_table(a, imp_all, df, m3 & mm)):.4f}" for k, a in cands.items()))
    from scripts.d45_fixes import gap45
    from shapely import STRtree, points
    from scripts.office_scale import cwas
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    z13 = {k: (np.where(z["day"] <= 3, z["day"] + 3, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}  # gap45 scores day >= 4
    gap = {k: gap45(a, z13, {(v, d + 3): c for (v, d), c in W.items() if d <= 3}, cell_cwa, tree, ids)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("office-scale gap Days 1-3: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = {"current": C.PROCESSED / "early_detect_preds_s48_current.npz"}
    np.savez_compressed(paths["current"], **{**{q: z[q] for q in z.files}, "p_v20": cur})
    for k, arr in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s48_{k.replace('+', 'p').replace('-', '_')}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": arr})
    res = builds(list(paths.items()), "ufvs_v2w_masked")
    pod = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(R[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    hits23 = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (2, 3))
    lines.append("v2w: weighted CSI " + ", ".join(f"{k} {res[k][0]:.4f}" for k in res) + "; 40% POD " +
                 ", ".join(f"{k} {pod(res, k):.3f}" for k in res) + "; Day 2-3 40% hits " + ", ".join(f"{k} {hits23(res, k)}" for k in res))
    wsp = {k: west_summer_pod(a, z, U) for k, a in {"current": cur, **cands}.items()}
    lines.append("WEST Jun-Sep 15%-level event POD Days 1-3 (v2w): " + ", ".join(f"{k} {p:.3f}" for k, (p, n) in wsp.items()))
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz"); Ub = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    Lm = grid.land_mask(); norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA); GRP = group_of(grid.LAT2D, grid.LON2D)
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
    g4 = {k: True for k in cands}
    for rg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in res}
        for k in cands:
            if pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                g4[k] = False
        lines.append(f"   {rg:7s} n={len(q):3d}: Day-1 peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in res))
    verdict = {}
    for k in cands:
        pr_ = prim[k] or gap[k] < gap["current"]
        g1 = pod(res, k) >= 0.97 * pod(res, "current") and hits23(res, k) >= 0.95 * hits23(res, "current")
        g2 = res[k][0] >= 0.97 * res["current"][0] and g2b[k]
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = pr_ and g1 and g2 and g3[k] and g4[k] and g5
        lines.append(f"{k}: primary {pr_} (impact {prim[k]}, office gap {gap[k] < gap['current']}); G1 {g1}; G2 {g2}; G3 {g3[k]}; G4 {g4[k]}; G5 {g5} -> "
                     f"{'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    order = {"G-ec": 0, "G-ens": 1, "F-ec": 2, "F-ens": 3, "G-ec+F-ec": 4, "G-ens+F-ens": 5}
    if passing:
        Ti = {k: bss(fit_v20.cat_table(cands[k], imp_all, df, m3)) for k in passing}
        top = max(Ti.values())
        best = min([k for k in passing if top - Ti[k] < 0.0005], key=lambda k: order[k])
        lines.append(f"\nVERDICT Days 1-3: candidate {best} passes (section 48); live change only with the user's OK")
    else:
        lines.append("\nVERDICT Days 1-3: not adopted; nothing changes (section 48)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    days45(lines, z, yw, U)


def days45(lines, z, yw, U):
    """Days 4-5: deployed W+G (section 44) vs W+G with the gates' CAPE = max(GEFS, ECMWF); section 44 rule set."""
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import COOL as C45, frame45, gap45, west_summer_pod45
    from scripts.early_detect import LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from shapely import STRtree, points
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    p = fr.p_v12.to_numpy(float)
    lon = grid.LON2D[fr.iy, fr.ix]
    base = z["p_v12"].astype(float).copy()
    gefs = fr.cape_max.to_numpy(float)

    def wg(cape):
        W_ = p.copy()
        mo = (fr.valid // 100).to_numpy()
        for day in (4, 5):
            dm = (fr.day == day).to_numpy() & (fr.region == "WEST").to_numpy() & fr.month.isin(C45).to_numpy() & (p >= 0.05) & (cape < 500)
            idx = np.where(dm)[0]
            for mm in np.unique(mo[idx]):
                tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
                a, b = fit_map(p[tr], fr.label.values[tr], fr.valid.values[tr])
                W_[te] = apply_map(p[te], a, b, True)
        rate = np.fmax(fr.ag_peak6.to_numpy(float), fr.gf_peak6.to_numpy(float))
        pac = (fr.region == "WEST").to_numpy() & (lon < -117)
        with np.errstate(invalid="ignore"):
            m = (W_ >= 0.15) & (cape < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
        W_[m] = 0.14
        out = base.copy(); out[fr.k.values] = W_
        return out
    cur = wg(gefs)
    cands = {}
    for nm, src, key in (("G-ec", "ec", "ec_cape_max"), ("G-ens", "ens", "ens_mean")):
        e = ec_columns(fr, src)[key]
        cands[nm] = wg(np.where(np.isfinite(e), np.fmax(gefs, e), gefs))
        lines.append(f"Days 4-5 {nm}: rows changed {int((np.abs(cands[nm] - cur) > 1e-9).sum())}")
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    r = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(r["dates"].tolist(), r["obs"].astype(bool)))
    imp = np.zeros(len(base))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[fr.k.values[idx]] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    df, _ = fit_v12.load("v10")
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base)
    rb = {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, yy, df, m45)
        for k, a in cands.items():
            T1 = fit_v20.cat_table(a, yy, df, m45)
            rb[(tn, k)] = (bss(T0), bss(T1), p_worse(T1, T0))
            lines.append(f"Days 4-5 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {rb[(tn, k)][2]:.0%})")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz"); Wd = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gaps = {k: gap45(a, z, Wd, cell_cwa, tree, ids)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("Days 4-5 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    paths = {"current": C.PROCESSED / "early_detect_preds_s48_45_current.npz"}
    np.savez_compressed(paths["current"], **{**{q: z[q] for q in z.files}, "p_v12": cur})
    for k, a in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s48_45_{k.replace('-', '_')}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v12": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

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
    wsp = {k: west_summer_pod45(a, z, U) for k, a in {"current": cur, **cands}.items()}
    lines.append("Days 4-5 (v2w): weighted CSI " + ", ".join(f"{k} {wcsi45(res[k][1]):.4f}" for k in res) + "; 15% POD " +
                 ", ".join(f"{k} {pod15(res[k][1]):.3f}" for k in res) + "; WEST Jun-Sep POD " + ", ".join(f"{k} {wsp[k][0]:.3f}" for k in wsp))
    verdict = {}
    for k in cands:
        prim = rb[("impact", k)][1] >= rb[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res[k][1]) >= 0.97 * pod15(res["current"][1])
        g2 = wcsi45(res[k][1]) >= 0.97 * wcsi45(res["current"][1]) and rb[("official", k)][1] >= rb[("official", k)][0] - 0.005
        g3 = not (rb[("impact", k)][1] < rb[("impact", k)][0] - 0.001 and rb[("impact", k)][2] >= 0.8)
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = prim and g1 and g2 and g3 and g5
        lines.append(f"Days 4-5 {k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G5 {g5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if passing:
        top = max(rb[("impact", k)][1] for k in passing)
        best = min([k for k in passing if top - rb[("impact", k)][1] < 0.0005], key=lambda k: {"G-ec": 0, "G-ens": 1}[k])
        lines.append(f"\nVERDICT Days 4-5: candidate {best} passes (section 48); live change only with the user's OK")
    else:
        lines.append("\nVERDICT Days 4-5: not adopted; nothing changes (section 48)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-12:]), flush=True)


if __name__ == "__main__":
    main()
