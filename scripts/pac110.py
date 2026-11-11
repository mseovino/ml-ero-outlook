"""VALIDATION.md section 110: doctrine D2b ceiling extended to Pacific low-CAPE cells (Days 1-3), DOCTRINE acceptance.
    V2A_TAG=2run python -m scripts.pac110   -> output/pac110.txt   (offline; writes early_detect_preds_s110_*.npz)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "pac110.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
CANDS = ("P1", "P2")
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def pac_masks(fr, pre, sev):
    from scripts.doctrine_gate import HIGH_TAU
    day = fr.day.to_numpy()
    cape = fr.cape_max.to_numpy(float)
    ffg6 = fr.ffg6.to_numpy(float)
    ra, rg = fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float)
    pk1 = fr.hrrr_pk1.to_numpy(float)
    lon = grid.LON2D[fr.iy, fr.ix]
    pac = (fr.region.to_numpy() == "WEST") & (lon < -117)
    exempt = np.zeros(len(fr), bool)
    for d, t in HIGH_TAU.items():
        exempt |= (day == d) & (sev >= t) & (pre >= 0.40)
    with np.errstate(invalid="ignore"):
        pk6 = np.fmax(ra * ffg6, rg * ffg6)
        r = np.fmax(ra, rg)
        rate_low = np.where(day == 1, pk1 < 12.7, pk6 < 25.4)
        rate_known = np.where(day == 1, np.isfinite(pk1), np.isfinite(pk6))
        base = (day <= 3) & pac & (pre >= 0.15) & np.isfinite(cape) & (cape < 50) & ~exempt
        p1 = base & rate_known & rate_low
        p2 = base & np.isfinite(r) & (r < 0.5)
    return {"P1": p1, "P2": p2}, pac


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.cap71 import fa_rows, ni
    from scripts.doctrine_gate import gates, west_summer_pod
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import deployed
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.s106_rescore import oos_cat
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 110: D2b ceiling extended to Pacific low-CAPE cells (VALIDATION.md section 110).")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    month = (df.valid // 100 % 100).to_numpy()
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    conv, _, _ = gates(fr, pre[fr.k.values], sev)
    pk = pre[fr.k.values]
    cur = pre.copy()
    cur[fr.k.values[conv]] = np.minimum(pk, 0.39)[conv]
    ref = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"]
    both = np.isfinite(cur) & np.isfinite(ref)
    dmax = float(np.max(np.abs(cur[both] - ref[both])))
    same_nan = bool((np.isfinite(cur) == np.isfinite(ref)).all())
    log(f"reproduction (current vs section 71 D2b = live): max |diff| {dmax:.2e}, same finite rows {same_nan} -> "
        f"{'OK' if dmax < 1e-6 and same_nan else 'FAILED'}")
    if not (dmax < 1e-6 and same_nan):
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    masks, pac = pac_masks(fr, pk, sev)
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    yo = z["label"].astype(float)
    fa13 = fa_rows(fr.valid.values, fr.iy.values, fr.ix.values)
    impfa = imp.copy(); impfa[fr.k.values] = np.maximum(imp[fr.k.values], fa13)
    wc = np.full(len(fr), -1)
    for (v, d), g in fr.groupby(["valid", "day"]).indices.items():
        c = W.get((int(v), int(d)))
        if c is not None:
            wc[g] = c[fr.iy.values[g], fr.ix.values[g]]
    cands = {}
    frm = fr.month.to_numpy()
    for k in CANDS:
        m = masks[k]
        a = cur.copy()
        a[fr.k.values[m]] = np.minimum(pk, 0.39)[m]
        cands[k] = a
        ch = m & (pk > 0.39)
        w = wc[ch]
        w = w[w >= 0]
        mix = np.bincount(np.clip(w, 0, 3), minlength=4) / max(len(w), 1)
        log(f"{k}: rows in the rule {int(m.sum())}, lowered (pre-rule > 39%) {int(ch.sum())} on {fr.valid[ch].nunique()} valid days "
            f"({int((ch & np.isin(frm, COOL)).sum())} cool season); pre-rule mean {pk[ch].mean():.3f}; verified official "
            f"{yo[fr.k.values[ch]].mean():.3f} v2w {yw[fr.k.values[ch]].mean():.3f} impact {lab[ch].mean():.3f} impact+FA.W "
            f"{np.maximum(lab, fa13)[ch].mean():.3f}; WPC none {mix[0]:.0%} MRGL {mix[1]:.0%} SLGT {mix[2]:.0%} MDT+ {mix[3]:.0%}")
        by = pd.Series(fr.valid[ch].to_numpy() // 100).value_counts().sort_index()
        log("   lowered rows by month: " + ", ".join(f"{i}: {n}" for i, n in by.items()))
    m3 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    pacr = np.zeros(len(df), bool)
    pacr[fr.k.values] = pac
    mon_key = df.valid.to_numpy() // 100
    for tn, y in (("impact", imp), ("impact+FA.W", impfa), ("v2w", yw), ("official", yo)):
        T0 = fit_v20.cat_table(cur, y, df, m3)
        ec = (df.clim.to_numpy(float) - y) ** 2
        P0 = 1 - ((cur - y)[m3] ** 2).sum() / ec[m3].sum()
        X0 = 1 - ((oos_cat(cur, y, mon_key, m3) - y)[m3] ** 2).sum() / ec[m3].sum()
        for k, a in cands.items():
            T1 = fit_v20.cat_table(a, y, df, m3)
            P1_ = 1 - ((a - y)[m3] ** 2).sum() / ec[m3].sum()
            X1 = 1 - ((oos_cat(a, y, mon_key, m3) - y)[m3] ** 2).sum() / ec[m3].sum()
            log(f"Days 1-3 {tn:11s}: fair BSS {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%}); "
                f"plain BSS {P0:.4f} -> {P1_:.4f}; out-of-sample cat BSS {X0:.4f} -> {X1:.4f}")
    ok_m = {k: True for k in cands}
    for nm, mm, mg in (("all", m3, 0.001), ("cool", m3 & np.isin(month, COOL), 0.002),
                       ("WEST cool", m3 & np.isin(month, COOL) & (grp == "WEST"), 0.002),
                       ("Pacific cool (reported)", m3 & np.isin(month, COOL) & pacr, 0.002),
                       ("warm (reported)", m3 & ~np.isin(month, COOL), 0.002)):
        T0 = fit_v20.cat_table(cur, imp, df, mm)
        for k, a in cands.items():
            T1 = fit_v20.cat_table(a, imp, df, mm)
            d0, q05, q50, q95, pm_, nd, nb = ni(T1, T0, mg, seed=110)
            if "reported" not in nm and pm_ >= 0.8:
                ok_m[k] = False
            log(f"Days 1-3 impact {nm:24s} {k}: {bss(T0):.4f} -> {bss(T1):.4f}; delta {d0:+.4f} (5/50/95% {q05:+.4f} / "
                f"{q50:+.4f} / {q95:+.4f}); P(delta < -{mg}) {pm_:.0%}; {nd} days, {nb} blocks")
    paths = {"current": C.PROCESSED / "early_detect_preds_s110_current.npz"}
    np.savez_compressed(paths["current"], **{**z, "p_v20": cur})
    for k, a in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s110_{k}.npz"
        np.savez_compressed(paths[k], **{**z, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

    def pod(k):
        return sum(res[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(res[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    log("Days 1-3 (v2w): weighted CSI " + ", ".join(f"{k} {res[k][0]:.4f}" for k in res) + "; 40% POD " +
        ", ".join(f"{k} {pod(k):.3f}" for k in res))
    wsp = {k: west_summer_pod(a, z, U) for k, a in {"current": cur, **cands}.items()}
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
    ok4 = {k: True for k in cands}
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in res}
        for k in cands:
            if pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                ok4[k] = False
        log(f"   Day 1 systems {reg:7s} n={len(q):3d}: peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in res))
    verdict = {}
    for k in cands:
        g2, g3 = res[k][0] >= 0.98 * res["current"][0], pod(k) >= 0.99 * pod("current")
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        if ok_m[k] and g2 and g3 and ok4[k] and g5:
            verdict[k] = "PASS (all) -> recommend adoption"
        elif ok_m[k] and ok4[k] and g5:
            verdict[k] = "impact-acceptable with a measured coverage cost ((2) / (3) fail) -> forecaster decides"
        else:
            verdict[k] = "not adopted"
        log(f"{k}: impact margins {ok_m[k]}; (2) CSI {g2}; (3) 40% POD {g3}; (4) systems {ok4[k]}; (5) WEST summer POD {g5} -> {verdict[k]}")
    T0 = fit_v20.cat_table(cur, imp, df, m3)
    dl = {k: bss(fit_v20.cat_table(a, imp, df, m3)) - bss(T0) for k, a in cands.items()}
    ok = [k for k in cands if not verdict[k].startswith("not")]
    if ok:
        best = max(ok, key=lambda k: dl[k])
        if "P1" in ok and dl[best] - dl["P1"] <= 0.0005:
            best = "P1"
        log(f"SELECTION: {best} (pooled impact fair BSS delta " + ", ".join(f"{k} {dl[k]:+.4f}" for k in cands) + f"): {verdict[best]}")
    else:
        log("SELECTION: none; nothing changes")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
