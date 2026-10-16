"""Section 45: Days 4-5 base with AI/GEFS rate inputs (rules: VALIDATION.md section 45 + the standing standard).

Reproduction check (v1.2 refit == cached v1.2, Days 4-5), then V14 (logistic) and V14L (LightGBM) on v1.2 design +
add-on A + v1.4 rate inputs; each gets the deployed Day 4-5 fixes (W map refitted LOMO on its predictions, G gate)
and is compared with the deployed Days 4-5 (v1.2 + W + G).
    V2A_TAG=2run python -m scripts.d45_base   -> output/d45_base.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "d45_base.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def wg(fr, p):
    """Deployed Day 4-5 fixes on frame rows: W (LOMO maps on these predictions, v2w labels, lower only) then G."""
    from scripts.lowrate_cal import apply_map, fit_map
    q = p.copy()
    mo = (fr.valid // 100).to_numpy()
    for day in (4, 5):
        dm = (fr.day == day).to_numpy() & (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & (p >= 0.05) & (fr.cape_max.to_numpy() < 500)
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a, b = fit_map(p[tr], fr.label.values[tr], fr.valid.values[tr])
            q[te] = apply_map(p[te], a, b, True)
    rate = np.fmax(fr.ag_peak6.to_numpy(float), fr.gf_peak6.to_numpy(float))
    pac = (fr.region == "WEST").to_numpy() & (grid.LON2D[fr.iy, fr.ix] < -117)
    with np.errstate(invalid="ignore"):
        m = (q >= 0.15) & (fr.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
    q[m] = 0.14
    return q


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import frame45, gap45, west_summer_pod45
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v14 import v14_matrix
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lgb_fit, lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 45: Days 4-5 base with AI/GEFS rate inputs (VALIDATION.md section 45)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    X14 = np.hstack([X12, v14_matrix(df)])

    def refit(X, f):
        fit_v20.fit = f
        p = np.full(len(df), np.nan)
        for day in (4, 5):
            fit_v12.rng = np.random.default_rng(0)
            pp, _, _, _ = fit_v20.preds(X, yo, df, day, False)
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        return p
    m45 = (df.day >= 4).to_numpy() & np.isfinite(z["p_v12"])
    rep = refit(X12, lr_fit(1.0))
    diff = float(np.nanmax(np.abs(rep[m45] - z["p_v12"][m45])))
    lines.append(f"reproduction check (v1.2 refit vs cached, Days 4-5): max |diff| {diff:.2e}")
    print(lines[-1], flush=True)
    if not diff < 1e-6:
        lines.append("\nVERDICT: stopped — the v1.2 refit does not reproduce the cached Days 4-5 (section 45)")
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return
    raw = {"V14": refit(X14, lr_fit(1.0))}
    print("V14 done", flush=True)
    raw["V14L"] = refit(X14, lgb_fit)
    print("V14L done", flush=True)
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    base = z["p_v12"].astype(float)
    cur = base.copy(); cur[fr.k.values] = wg(fr, fr.p_v12.to_numpy(float))
    arrays = {"current": cur}
    for k, r in raw.items():
        a = base.copy()
        a[fr.k.values] = wg(fr, np.where(np.isfinite(r[fr.k.values]), r[fr.k.values], fr.p_v12.to_numpy(float)))
        arrays[k] = a
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    rr = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr["dates"].tolist(), rr["obs"].astype(bool)))
    imp = np.zeros(len(yo))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[fr.k.values[idx]] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    sc = {}
    for tn, y in (("impact", imp), ("v2w", yw), ("official", yo)):
        T0 = fit_v20.cat_table(cur, y, df, m45)
        for k in raw:
            T1 = fit_v20.cat_table(arrays[k], y, df, m45)
            pw = p_worse(T1, T0)
            sc[(tn, k)] = (bss(T0), bss(T1), pw)
            lines.append(f"fair BSS Days 4-5 {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    Wd = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gaps = {}
    for k, a in arrays.items():
        gaps[k], rate, cnt = gap45(a, z, Wd, cell_cwa, tree, ids)
        lines.append(f"office-scale Days 4-5 {k:8s}: gap {gaps[k]:.3f}; our CWA LSR rate MRGL/SLGT/MDT " +
                     " / ".join(f"{rate[('ours', c)]:.0%} (n={cnt[('ours', c)][0]})" for c in (1, 2, 3)) +
                     "; WPC " + " / ".join(f"{rate[('wpc', c)]:.0%}" for c in (1, 2, 3)))
    paths = {}
    for k, a in arrays.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s45_{k}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v12": a})
    res = builds([(k, pth) for k, pth in paths.items()], "ufvs_v2w_masked")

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
    for k in res:
        lines.append(f"Days 4-5 (v2w): {k:8s} weighted CSI {wcsi45(res[k][1]):.4f}; 15% POD {pod15(res[k][1]):.3f}")
    wsp = {k: west_summer_pod45(a, z, U) for k, a in arrays.items()}
    lines.append("WEST Jun-Sep 15% event POD Days 4-5: " + ", ".join(f"{k} {p_:.3f} (n={n})" for k, (p_, n) in wsp.items()))
    verdict = {}
    for k in raw:
        prim = sc[("impact", k)][1] >= sc[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res[k][1]) >= 0.97 * pod15(res["current"][1])
        g2 = wcsi45(res[k][1]) >= 0.97 * wcsi45(res["current"][1]) and sc[("official", k)][1] >= sc[("official", k)][0] - 0.005
        g3 = not (sc[("impact", k)][1] < sc[("impact", k)][0] - 0.001 and sc[("impact", k)][2] >= 0.8)
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = prim and g1 and g2 and g3 and g5
        lines.append(f"{k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G4 n/a; G5 {g5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in raw if verdict[k]]
    if passing:
        best = max(passing, key=lambda k: sc[("impact", k)][1])
        if len(passing) == 2 and abs(sc[("impact", "V14")][1] - sc[("impact", "V14L")][1]) < 0.0005:
            best = "V14"
        lines.append(f"\nVERDICT: adopt {best} as the Days 4-5 base (section 45)")
    else:
        lines.append("\nVERDICT: not adopted; nothing changes (section 45)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
