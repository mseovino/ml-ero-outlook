"""Section 64 follow-up: W-X2 = the cool-season West maps (Days 1-3 36c, Days 4-5 W) not applied where the GEFS PW
anomaly >= 2 sd; everything else as deployed. Tested on the 16-month set by the standing rules (VALIDATION.md section
64): Days 1-3 section 56 (1)-(7); Days 4-5 section 44 standard (as section 58).

    python -m scripts.wx64 13     -> output/wx64_d13.txt
    python -m scripts.wx64 45     -> output/wx64_d45.txt
"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

T = 2.0


def deployed_x2(fr, base_full, yw, pwa):
    """ec_instability.deployed with the 36c West Oct-May map skipped on rows with PW anomaly >= T."""
    from scripts.ec_instability import COOL
    from scripts.lowrate_cal import CANDS, apply_map, corrected, fit_map, regime
    base = corrected(fr, len(base_full), base=base_full, cands={"R-east": CANDS["R-east"]})["R-east"]
    q = fr.copy()
    q["label"] = yw[q.k.values]
    q["pwa"] = pwa
    for day in (1, 2, 3):
        d = q[(q.day == day) & (q.p_v20 >= 0.05) & (q.region == "WEST") & q.month.isin(COOL)]
        d = d[regime(day, d).to_numpy()]
        mo = (d.valid // 100).to_numpy()
        for mm in np.unique(mo):
            tr, te = mo != mm, mo == mm
            a, b = fit_map(d.p_v20.values[tr], d.label.values[tr], d.valid.values[tr])
            keep = te & ~(d.pwa.to_numpy() >= T)
            base[d.k.values[keep]] = apply_map(d.p_v20.values[keep], a, b, True)
    return base


def days13(lines):
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.ec_instability import COOL, deployed, with_gconv
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.gar58 import pw_anomaly, row_anom
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log = lambda s: (lines.append(s), print(s, flush=True))
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    A = pw_anomaly(sorted(int(i) for i in np.unique(z["init"])))
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    base_full = z["p_v20"].astype(float)
    cur = with_gconv(fr, deployed(fr, base_full, yw), sev)[0]
    ref = np.load(C.PROCESSED / "early_detect_preds_s60_current.npz")["p_v20"]
    both = np.isfinite(cur) & np.isfinite(ref)
    worst = float(np.max(np.abs(cur[both] - ref[both])))
    log(f"reproduction Days 1-3 (current chain vs section 60 current): max |diff| {worst:.2e}")
    pwa = row_anom(A, fr.init.values, fr.day.values, fr.iy.values, fr.ix.values)
    cand = with_gconv(fr, deployed_x2(fr, base_full, yw, pwa), sev)[0]
    kk = fr.k.values
    ch = np.isfinite(cur[kk]) & (np.abs(cand[kk] - cur[kk]) > 1e-9)
    log(f"W-X2 Days 1-3: rows changed {int(ch.sum())} on {fr.valid[ch].nunique()} valid days (" + ", ".join(
        f"Day {d} {int((ch & (fr.day == d).to_numpy()).sum())}" for d in (1, 2, 3)) + f"); SLGT+ cell-days "
        f"{int((cand[kk] >= 0.15).sum())} vs {int((cur[kk] >= 0.15).sum())}")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[kk] = lab
    for lo, hi_ in ((0.05, 0.15), (0.15, 1.01)):
        m = ch & (cand[kk] >= lo) & (cand[kk] < hi_)
        log(f"   changed rows now in [{lo:.2f},{hi_:.2f}): {int(m.sum())}, impact hit {lab[m].mean() if m.any() else np.nan:.3f}, "
            f"v2w hit {yw[kk][m].mean() if m.any() else np.nan:.3f}, mean current {cur[kk][m].mean() if m.any() else np.nan:.3f} -> "
            f"W-X2 {cand[kk][m].mean() if m.any() else np.nan:.3f}")
    d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    cand = np.where(d13, cand, cur)
    prim, pooled = [], None
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", z["label"].astype(float))):
        for d in (1, 2, 3, "pooled"):
            mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
            T0, T1 = fit_v20.cat_table(cur, yy, df, mm), fit_v20.cat_table(cand, yy, df, mm)
            log(f"fair BSS {tn:8s} Day {d}: current {bss(T0):.4f} -> W-X2 {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
            if tn == "impact":
                if d == "pooled":
                    pooled = (bss(T1), p_worse(T1, T0))
                else:
                    prim.append(bss(T1) > bss(T0))
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    cool_ok = True
    log("region x season impact fair BSS:")
    for g in sorted(set(grp[d13])):
        for sn, sm in (("warm", warm), ("cool", ~warm)):
            mm = d13 & (grp == g) & sm
            if imp[mm].sum() < 50:
                continue
            T0, T1 = fit_v20.cat_table(cur, imp, df, mm), fit_v20.cat_table(cand, imp, df, mm)
            pw = p_worse(T1, T0)
            if sn == "cool" and g in ("WEST", "PLAINS") and pw >= 0.5:
                cool_ok = False
            log(f"  {g:8s} {sn}: current {bss(T0):+.4f} -> W-X2 {bss(T1):+.4f} (P(worse) {pw:.0%})")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    z1 = {k: (np.where(z["day"] == 1, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}
    gap = {k: gap45(a, z1, {(v, 4): c for (v, d), c in W.items() if d == 1}, cell_cwa, tree, ids)[0]
           for k, a in (("current", cur), ("W-X2", cand))}
    log("Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = {k: C.PROCESSED / f"early_detect_preds_s64_{k}.npz" for k in ("current", "W-X2")}
    for k, a in (("current", cur), ("W-X2", cand)):
        np.savez_compressed(paths[k], **{**z, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

    def wcsi(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (1, 2, 3):
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod40 = lambda st: sum(st.get(("FG", 0.40, d), [0, 0])[0] for d in (1, 2, 3)) / max(sum(st.get(("FG", 0.40, d), [0, 0])[1] for d in (1, 2, 3)), 1)
    ev = {k: (wcsi(res[k][1]), pod40(res[k][1])) for k in res}
    log("weighted event CSI / 40% POD (v2w, Days 1-3): " + ", ".join(f"{k} {a:.4f} / {b:.3f}" for k, (a, b) in ev.items()))
    wsp = {k: west_summer_pod(a, z, U)[0] for k, a in (("current", cur), ("W-X2", cand))}
    log("WEST Jun-Sep 15% event POD: " + ", ".join(f"{k} {v:.3f}" for k, v in wsp.items()))
    v2w_ok = bss(fit_v20.cat_table(cand, yw, df, d13)) >= bss(fit_v20.cat_table(cur, yw, df, d13))
    r = [all(prim) and pooled[1] < 0.20, ev["W-X2"][0] >= ev["current"][0], ev["W-X2"][1] >= 0.97 * ev["current"][1],
         gap["W-X2"] <= gap["current"] + 0.02, wsp["W-X2"] >= 0.95 * wsp["current"], cool_ok, v2w_ok]
    ok = all(r) and worst < 1e-6
    log("W-X2 Days 1-3: " + "; ".join(f"({i + 1}) {v}" for i, v in enumerate(r)) + f" -> {'PASS' if ok else 'FAIL'}")
    # WEST cool season detail (descriptive)
    wc = d13 & (grp == "WEST") & ~warm
    for k, a in (("current", cur), ("W-X2", cand)):
        m = wc & (a >= 0.15)
        log(f"WEST Oct-May SLGT+ {k}: {int(m.sum())} cell-days, impact hit {imp[m].mean():.3f}, v2w hit {yw[m].mean():.3f}")
    return ok


def days45(lines):
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import COOL as COOL45, frame45, gap45, west_summer_pod45
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.gar58 import pw_anomaly, row_anom
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log = lambda s: (lines.append(s), print(s, flush=True))
    z0 = np.load(CACHE)
    z45 = {k: z0[k] for k in z0.files}
    df, _ = fit_v12.load("v10")
    A = pw_anomaly(sorted(int(i) for i in np.unique(z45["init"])))
    y45, U45 = truth_labels("ufvs_v2w_masked", z45)
    f45 = frame45(z45)
    f45["label"] = y45[f45.k.values]
    base = z45["p_v12"].astype(float).copy()
    p = f45.p_v12.to_numpy(float)
    an45 = row_anom(A, f45.init.values, f45.day.values, f45.iy.values, f45.ix.values)
    W0, W1 = p.copy(), p.copy()
    for day in (4, 5):
        dm = (f45.day == day).to_numpy() & (f45.region == "WEST").to_numpy() & f45.month.isin(COOL45).to_numpy() & (p >= 0.05) & (f45.cape_max.to_numpy() < 500)
        mo = (f45.valid // 100).to_numpy()
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a_, b_ = fit_map(p[tr], f45.label.values[tr], f45.valid.values[tr])
            W0[te] = apply_map(p[te], a_, b_, True)
            te1 = te[~(an45[te] >= T)]
            W1[te1] = apply_map(p[te1], a_, b_, True)
    rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
    pac = (f45.region == "WEST").to_numpy() & (grid.LON2D[f45.iy, f45.ix] < -117)
    out = {}
    for k, Wk in (("current", W0), ("W-X2", W1)):
        with np.errstate(invalid="ignore"):
            g = (Wk >= 0.15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
        q = Wk.copy(); q[g] = 0.14
        a = base.copy(); a[f45.k.values] = q
        out[k] = a
    ref = np.load(C.PROCESSED / "early_detect_preds_s58d45_current.npz")["p_v12"]
    both = np.isfinite(out["current"]) & np.isfinite(ref)
    worst = float(np.max(np.abs(out["current"][both] - ref[both])))
    log(f"reproduction Days 4-5 (current W+G vs section 58 current): max |diff| {worst:.2e}")
    kk = f45.k.values
    ch = np.abs(out["W-X2"][kk] - out["current"][kk]) > 1e-9
    log(f"W-X2 Days 4-5: rows changed {int(ch.sum())} on {f45.valid[ch].nunique()} valid days; SLGT+ cell-days "
        f"{int((out['W-X2'][kk] >= 0.15).sum())} vs {int((out['current'][kk] >= 0.15).sum())}")
    fimp = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(fimp["dates"].tolist(), fimp["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp45 = np.zeros(len(base))
    for v, idx in f45.groupby("valid").indices.items():
        if v in F:
            imp45[kk[idx]] = F[v][f45.iy.values[idx], f45.ix.values[idx]] | (R[v][f45.iy.values[idx], f45.ix.values[idx]] if v in R else False)
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base)
    rb = {}
    for tn, y in (("impact", imp45), ("v2w", y45), ("official", z45["label"].astype(float))):
        T0, T1 = fit_v20.cat_table(out["current"], y, df, m45), fit_v20.cat_table(out["W-X2"], y, df, m45)
        rb[tn] = (bss(T0), bss(T1), p_worse(T1, T0))
        log(f"Days 4-5 fair BSS {tn:8s}: current {bss(T0):.4f} -> W-X2 {bss(T1):.4f} (P(worse) {rb[tn][2]:.0%})")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gaps = {k: gap45(a, z45, W, cell_cwa, tree, ids)[0] for k, a in out.items()}
    log("Days 4-5 office gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    paths = {k: C.PROCESSED / f"early_detect_preds_s64d45_{k}.npz" for k in out}
    for k, a in out.items():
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
    wsp45 = {k: west_summer_pod45(a, z45, U45) for k, a in out.items()}
    k = "W-X2"
    prim = rb["impact"][1] >= rb["impact"][0] or gaps[k] < gaps["current"]
    g1 = pod15(res45[k][1]) >= 0.97 * pod15(res45["current"][1])
    g2 = wcsi45(res45[k][1]) >= 0.97 * wcsi45(res45["current"][1]) and rb["official"][1] >= rb["official"][0] - 0.005
    g3 = not (rb["impact"][1] < rb["impact"][0] - 0.001 and rb["impact"][2] >= 0.8)
    g5 = wsp45[k][0] >= 0.95 * wsp45["current"][0]
    ok = prim and g1 and g2 and g3 and g5 and worst < 1e-6
    log(f"W-X2 Days 4-5: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G5 {g5} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "13"
    lines = [f"Section 64 follow-up W-X2 (VALIDATION.md section 64), Days {'1-3' if which == '13' else '4-5'}."]
    ok = (days13 if which == "13" else days45)(lines)
    lines.append(f"VERDICT W-X2 Days {'1-3' if which == '13' else '4-5'}: {'PASS - deployment needs the user OK' if ok else 'no pass; nothing changes'}")
    (C.OUTPUT / f"wx64_d{which}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[-1])


if __name__ == "__main__":
    main()
