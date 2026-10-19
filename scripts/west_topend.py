"""Section 47: West cool-season top end on impacts (rules: VALIDATION.md section 47, written before building).

Scope: WEST, valid Oct-May, Days 1-3, low-rate regime (scripts.lowrate_cal.regime). Current = deployed first guess
(v2.0 + R-east + 36c + section 42 G-conv). Candidates: A (>= 0.40 -> 0.39 unless Model B severity >= the day's HIGH
bar), A-strict (no exemption), B (two-sided logistic remap on the impact truth, LOMO by month).
Standing-standard primary (a) + guards G1-G5, plus G6 (atmospheric-river days keep MDT+ coverage of impacts) and G7
(impact truth without burn-scar-only FFW cells).
    V2A_TAG=2run python -m scripts.west_topend   -> output/west_topend.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "west_topend.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
HIGH_TAU = {1: 0.4050632911392405, 3: 0.13307984790874525}


def labels_from(path, key, fr):
    z = np.load(path)
    D = dict(zip(z["dates"].tolist(), z[key].astype(bool)))
    out = np.zeros(len(fr), bool)
    for v, idx in fr.groupby("valid").indices.items():
        if v in D:
            out[idx] = D[v][fr.iy.values[idx], fr.ix.values[idx]]
    return out


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20
    from scripts.doctrine_gate import gates, west_summer_pod
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.habit_layer import deployed_base
    from scripts.impact_gate import impact_labels
    from scripts.lowrate_cal import apply_map, fit_map, regime
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 47: West cool-season top end on impacts (VALIDATION.md section 47)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    base0 = deployed_base(fr, z, yw)
    sev = z["sev"][fr.k.values]
    conv, _, _ = gates(fr, base0[fr.k.values], sev)
    cur = base0.copy(); cur[fr.k.values[conv]] = 0.14  # deployed: + section 42 G-conv
    b = cur[fr.k.values]
    day = fr.day.to_numpy()
    reg = np.zeros(len(fr), bool)
    for d in (1, 2, 3):
        m = day == d
        reg[m] = regime(d, fr[m]).to_numpy()
    scope = (fr.region.to_numpy() == "WEST") & fr.month.isin(COOL).to_numpy() & (day <= 3) & reg
    lab, ffw, rep = impact_labels(fr)
    nb_ffw = labels_from(C.PROCESSED / "ffw_truth_noburn.npz", "obs", fr)
    burn_only = labels_from(C.PROCESSED / "ffw_truth_noburn.npz", "burn_only", fr)
    lab_nb = nb_ffw | rep
    wc = (fr.region.to_numpy() == "WEST") & fr.month.isin(COOL).to_numpy() & (day <= 3)
    lines.append(f"Step C: WEST Oct-May Days 1-3 impact cell-rows {int(lab[wc].sum())}; burn-scar-only FFW share "
                 f"{(burn_only & ~rep & ~nb_ffw)[wc].sum() / max(lab[wc].sum(), 1):.1%}; among current >= 40% scope rows: impact "
                 f"{lab[scope & (b >= 0.40)].mean():.3f}, without burn-only {lab_nb[scope & (b >= 0.40)].mean():.3f} "
                 f"(n {int((scope & (b >= 0.40)).sum())})")
    # candidates
    cands = {}
    exempt = np.zeros(len(fr), bool)
    for d, t in HIGH_TAU.items():
        exempt |= (day == d) & (sev >= t)
    for nm, ex in (("A", exempt), ("A-strict", np.zeros(len(fr), bool))):
        m = scope & (b >= 0.40) & ~ex
        a = cur.copy(); a[fr.k.values[m]] = 0.39
        cands[nm] = a
        lines.append(f"{nm}: rows changed {int(m.sum())}; their impact rate {lab[m].mean():.3f}, without burn-only {lab_nb[m].mean():.3f}, "
                     f"v2w {yw[fr.k.values][m].mean():.3f}")
    a = cur.copy()
    mon = (fr.valid // 100).to_numpy()
    nB = 0
    for d in (1, 2, 3):
        s = scope & (day == d) & (b >= 0.05)
        for mm in np.unique(mon[s]):
            tr, te = s & (mon != mm), s & (mon == mm)
            if tr.sum() < 50 or not te.any():
                continue
            aa, bb = fit_map(b[tr], lab[tr].astype(float), fr.valid.values[tr])
            a[fr.k.values[te]] = apply_map(b[te], aa, bb, False)
            nB += int(te.sum())
    cands["B"] = a
    chB = scope & (b >= 0.05)
    lines.append(f"B: rows remapped {nB}; >= 40% rows current {int((b[chB] >= 0.40).sum())} -> {int((a[fr.k.values[chB]] >= 0.40).sum())}")
    # fair BSS on three truths + impact without burn-only
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    m3 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    full = lambda x: (lambda o: (o.__setitem__(fr.k.values, x), o)[1])(np.zeros(len(df)))
    imp_all, imp_nb = full(lab.astype(float)), full(lab_nb.astype(float))
    wmask = np.zeros(len(df), bool); wmask[fr.k.values[wc]] = True
    prim, g2b, g3, g7 = {}, {}, {}, {}
    for tn, y in (("impact", imp_all), ("impact-noburn", imp_nb), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, y, df, m3)
        for k, arr in cands.items():
            T1 = fit_v20.cat_table(arr, y, df, m3)
            pw = p_worse(T1, T0)
            lines.append(f"fair BSS {tn:13s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
            if tn == "impact":
                prim[k] = bss(T1) > bss(T0)
                g3[k] = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
            if tn == "impact-noburn":
                g7[k] = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
            if tn == "official":
                g2b[k] = bss(T1) >= bss(T0) - 0.005
    T0 = fit_v20.cat_table(cur, imp_all, df, m3 & wmask)
    lines.append("diagnostic WEST Oct-May impact fair BSS: current " + f"{bss(T0):.4f}; " +
                 ", ".join(f"{k} {bss(fit_v20.cat_table(arr, imp_all, df, m3 & wmask)):.4f}" for k, arr in cands.items()))
    # event scoring (HIGH gate + small-area rule inside builds)
    paths = {"current": C.PROCESSED / "early_detect_preds_s47_current.npz"}
    np.savez_compressed(paths["current"], **{**{q: z[q] for q in z.files}, "p_v20": cur})
    for k, arr in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s47_{k.replace('-', '_')}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": arr})
    res = builds(list(paths.items()), "ufvs_v2w_masked")
    pod = lambda R, k, ds=(1, 2, 3): sum(R[k][1][("FG", 0.40, d)][0] for d in ds) / max(sum(R[k][1][("FG", 0.40, d)][1] for d in ds), 1)
    hits23 = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (2, 3))
    lines.append("v2w: weighted CSI " + ", ".join(f"{k} {res[k][0]:.4f}" for k in res) + "; 40% POD " +
                 ", ".join(f"{k} {pod(res, k):.3f}" for k in res) + "; Day 2-3 40% hits " + ", ".join(f"{k} {hits23(res, k)}" for k in res))
    wsp = {k: west_summer_pod(arr, z, U) for k, arr in {"current": cur, **cands}.items()}
    lines.append("WEST Jun-Sep 15%-level event POD Days 1-3 (v2w): " + ", ".join(f"{k} {p:.3f} (n={n})" for k, (p, n) in wsp.items()))
    # G4 systems, G6 atmospheric rivers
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
    g4 = {k: True for k in cands}
    for rg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in res}
        for k in cands:
            if pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                g4[k] = False
        lines.append(f"   {rg:7s} n={len(q):3d}: Day-1 peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in res))
    fz = np.load(C.PROCESSED / "ffw_truth.npz"); FF = dict(zip(fz["dates"].tolist(), fz["obs"].astype(bool)))
    rz = np.load(C.PROCESSED / "ufvs_reports.npz"); RR = dict(zip(rz["dates"].tolist(), rz["obs"].astype(bool)))
    west = (GRP == "WEST") & Lm
    days = [v for v in res["current"][2] if (v // 100) % 100 in COOL and v in FF and v in RR]
    cnt = {v: int(((FF[v] | RR[v]) & west).sum()) for v in days}
    thr = np.percentile([c for c in cnt.values() if c > 0], 90) if any(cnt.values()) else np.inf
    ar = [v for v, c in cnt.items() if c >= thr and c > 0]
    cov = {}
    for k in res:
        hit = tot = 0
        for v in ar:
            g = res[k][2].get(v)
            if g is None:
                continue
            imp = (FF[v] | RR[v]) & west
            hit += int((imp & (g >= 0.40)).sum()); tot += int(imp.sum())
        cov[k] = hit / max(tot, 1)
    lines.append(f"G6 atmospheric-river days (WEST Oct-May, top decile of impact cells, >= {thr:.0f} cells): {len(ar)} days "
                 f"{sorted(ar)}; impact cells inside Day-1 MDT+: " + ", ".join(f"{k} {cov[k]:.2f}" for k in res))
    verdict = {}
    for k in cands:
        g1 = pod(res, k) >= 0.97 * pod(res, "current") and hits23(res, k) >= 0.95 * hits23(res, "current")
        g2 = res[k][0] >= 0.97 * res["current"][0] and g2b[k]
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        g6 = cov[k] >= 0.90 * cov["current"]
        verdict[k] = prim[k] and g1 and g2 and g3[k] and g4[k] and g5 and g6 and g7[k]
        lines.append(f"{k}: primary {prim[k]}; G1 {g1}; G2 {g2}; G3 {g3[k]}; G4 {g4[k]}; G5 {g5}; G6 {g6}; G7 {g7[k]} -> "
                     f"{'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if passing:
        Ti = {k: bss(fit_v20.cat_table(cands[k], imp_all, df, m3)) for k in passing}
        best = max(passing, key=lambda k: Ti[k])
        order = {"A": 0, "A-strict": 1, "B": 2}
        best = min([k for k in passing if Ti[best] - Ti[k] < 0.0005], key=lambda k: order[k])
        lines.append(f"\nVERDICT: candidate {best} passes (section 47); live change only with the user's OK")
    else:
        lines.append("\nVERDICT: not adopted; nothing changes (section 47)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
