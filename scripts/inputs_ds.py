"""Section 40: dryness (D) and snow-fraction (S) inputs for v2.0 (rules: VALIDATION.md section 40).

Stage 1: v2.0 stack refits on truth v2w (LOMO, same folds/seeds) — base (no extras), +D, +S, +D+S — fair BSS on v2w.
Stage 2 (best passing candidate): first guess = candidate + R-east + 36c West map (refitted LOMO on its predictions,
v2w labels) + HIGH gate + small-area rule, vs the deployed first guess (live v2.0 + the same maps). Interpretation
noted before results: "deployed" = built from the cached official-truth v2.0, as live; the refit-base comparison
(isolating the inputs) is reported alongside.
    python -m scripts.inputs_ds   -> output/inputs_ds.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "inputs_ds.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def extra(df):
    """[d30, d60, d_missing] and [snow_frac, snow_missing] per row."""
    D = np.zeros((len(df), 3), np.float32)
    S = np.zeros((len(df), 2), np.float32)
    for init, idx in df.groupby("init").indices.items():
        iy, ix = df.iy.values[idx], df.ix.values[idx]
        pd_ = C.PROCESSED / "dryness" / f"{init}.npz"
        if pd_.exists():
            z = np.load(pd_)
            D[idx] = np.column_stack([z["d30"][iy, ix], z["d60"][iy, ix], z["d_missing"][iy, ix]])
        else:
            D[idx, 2] = 1
        ps = C.PROCESSED / "snowfrac" / f"{init}.npz"
        z = np.load(ps) if ps.exists() else None
        for day, j in df.iloc[idx].groupby("day").indices.items():
            rows = idx[j]
            k = f"{int(day)}_snow_frac"
            if z is not None and k in z.files:
                v = z[k][df.iy.values[rows], df.ix.values[rows]]
                S[rows] = np.column_stack([np.nan_to_num(v), ~np.isfinite(v)])
            else:
                S[rows, 1] = 1
    return D, S


def with_maps(fr, base, yw):
    """base + R-east (LOMO, refitted on base) + 36c West Oct-May map (LOMO, v2w labels)."""
    from scripts.lowrate_cal import CANDS, apply_map, corrected, fit_map, regime
    q = fr.copy()
    q["p_v20"] = base[q.k.values]
    out = corrected(q, len(base), base=base, cands={"R-east": CANDS["R-east"]})["R-east"]
    q["label"] = yw[q.k.values]
    for day in (1, 2, 3):
        d = q[(q.day == day) & (q.p_v20 >= 0.05) & (q.region == "WEST") & q.month.isin(COOL)]
        d = d[regime(day, d).to_numpy()]
        mo = (d.valid // 100).to_numpy()
        for mm in np.unique(mo):
            tr, te = mo != mm, mo == mm
            a, b = fit_map(d.p_v20.values[tr], d.label.values[tr], d.valid.values[tr])
            out[d.k.values[te]] = apply_map(d.p_v20.values[te], a, b, True)
    return out


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.habit_layer import deployed_base
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 40: dryness (D) and snow-fraction (S) inputs (VALIDATION.md section 40)."]
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all() and (df.ix.values == z["ix"]).all()
    y = df.label.to_numpy().astype(float)
    yo = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    D, S = extra(df)
    lines.append(f"rows {len(df)}; dryness missing {D[:, 2].mean():.1%}, snow missing {S[:, 1].mean():.1%}; "
                 f"d60 p10/50/90 {np.percentile(D[D[:, 2] == 0, 1], [10, 50, 90]).round(2)}")
    fit_v20.fit = lr_fit(1.0)
    designs = {"base": X20, "+D": np.hstack([X20, D]), "+S": np.hstack([X20, S]), "+D+S": np.hstack([X20, D, S])}
    P = {}
    for nm, X in designs.items():
        p = np.full(len(df), np.nan)
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            pp, _, _, _ = fit_v20.preds(X, y, df, day, True)
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        P[nm] = p
        print(f"{nm} done", flush=True)
    m3 = (df.day <= 3).to_numpy() & np.isfinite(P["base"])
    T0 = fit_v20.cat_table(P["base"], y, df, m3)
    lines.append(f"\nStage 1 (fair BSS Days 1-3 on v2w, LOMO all months): base {bss(T0):.4f} | by day " +
                 ", ".join(f"D{d} {bss(T0.xs(d, level='day')):.4f}" for d in (1, 2, 3)))
    stage1 = {}
    for nm in ("+D", "+S", "+D+S"):
        T = fit_v20.cat_table(P[nm], y, df, m3)
        pw = p_worse(T, T0)
        stage1[nm] = (bss(T), pw)
        lines.append(f"   {nm:5s}: {bss(T):.4f} ({bss(T) - bss(T0):+.4f}, P(worse) {pw:.0%}) | " +
                     ", ".join(f"D{d} {bss(T.xs(d, level='day')):.4f}" for d in (1, 2, 3)))
    # target regimes (reported)
    grp = group_of(grid.LAT2D, grid.LON2D)[df.iy, df.ix]
    mon = (df.valid // 100 % 100).to_numpy()
    tg = {"NE/SE/MDWST Oct-May, base >= 10%": np.isin(grp, ["NE", "SE", "MDWST"]) & np.isin(mon, COOL),
          "WEST Oct-May, base >= 10%": (grp == "WEST") & np.isin(mon, COOL)}
    for k, msk in tg.items():
        m = m3 & msk & (P["base"] >= 0.10)
        lines.append(f"   {k}: n {m.sum()}, obs {y[m].mean():.3f}; mean fc " + ", ".join(f"{nm} {P[nm][m].mean():.3f}" for nm in P))
    ok = [nm for nm, (b, pw) in stage1.items() if b >= bss(T0) and pw < 0.5]
    if not ok:
        lines.append("\nVERDICT: no candidate passes stage 1; nothing changes (section 40)")
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return
    best = max(ok, key=lambda nm: stage1[nm][0])
    tied = [nm for nm in ok if stage1[best][0] - stage1[nm][0] < 0.0005]
    best = min(tied, key=lambda nm: nm.count("+"))
    lines.append(f"Stage 1 passes: {ok}; to stage 2: {best}")
    # stage 2
    fr = frame()
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    cur = deployed_base(fr, z, yw)
    cand = with_maps(fr, np.where(np.isfinite(P[best]), P[best], z["p_v20"]), yw)
    refb = with_maps(fr, np.where(np.isfinite(P["base"]), P["base"], z["p_v20"]), yw)
    arrays = {"current": cur, "candidate": cand, "refit-base": refb}
    for nm, lab in (("v2w", y), ("official", yo)):
        Tc = fit_v20.cat_table(cur, lab, df, m3)
        for k in ("candidate", "refit-base"):
            T = fit_v20.cat_table(arrays[k], lab, df, m3)
            lines.append(f"stage 2 fair BSS on {nm}: current {bss(Tc):.4f} -> {k} {bss(T):.4f} (P(worse) {p_worse(T, Tc):.0%})")
            if nm == "v2w" and k == "candidate":
                ok3 = not (bss(T) < bss(Tc) - 0.001 and p_worse(T, Tc) >= 0.8)
    paths = {}
    for k, arr in arrays.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s40_{k}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": arr})
    jobs = [(k, paths[k]) for k in arrays]
    res = builds(jobs, "ufvs_v2w_masked")
    res_off = builds(jobs, "ufvs_v2_masked")
    pod = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(R[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    for tn, R in (("v2w", res), ("official", res_off)):
        lines.append(f"{tn:8s}: weighted CSI " + ", ".join(f"{k} {R[k][0]:.4f}" for k in R) + "; 40% POD " +
                     ", ".join(f"{k} {pod(R, k):.3f}" for k in R))
    # impact view (FFW or reports), cell level
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    r = np.load(C.PROCESSED / "ufvs_reports.npz")
    Rp = dict(zip(r["dates"].tolist(), r["obs"].astype(bool)))
    imp = np.zeros(len(df), float)
    for v, idx in df.groupby("valid").indices.items():
        if v in F:
            imp[idx] = F[v][df.iy.values[idx], df.ix.values[idx]] | (Rp[v][df.iy.values[idx], df.ix.values[idx]] if v in Rp else False)
    Ti = fit_v20.cat_table(cur, imp, df, m3)
    lines.append("impact truth (FFW or reports) fair BSS: current " + f"{bss(Ti):.4f}; " +
                 ", ".join(f"{k} {bss(fit_v20.cat_table(arrays[k], imp, df, m3)):.4f}" for k in ("candidate", "refit-base")))
    # systems (rule 4) on v2w
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs = []
    for v, g0 in res["current"][2].items():
        if v not in U:
            continue
        pp = ndi.gaussian_filter(np.where(Lm, U[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        fc = {1: ({"FG-v20": g0},) if g0 is not None else None}
        for foot in systems_for(v, pp, fc, W):
            rr = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(pp[foot].max())))
            for k in res:
                g = res[k][2].get(v)
                if g is not None:
                    rr[k] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(rr)
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"Systems (Day 1, {len(sy)}, v2w): overshoot / peak right: " +
                 ", ".join(f"{k} {np.mean(sy[k] > sy.obs):.1%} / {np.mean(sy[k] == sy.obs):.1%}" for k in res))
    ok4 = True
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        a, b = np.mean(q["current"] == q.obs), np.mean(q["candidate"] == q.obs)
        if a - b > max(0.05, 2 / len(q)):
            ok4 = False
        lines.append(f"   {reg:7s} n={len(q):3d}: peak right current {a:.0%} -> candidate {b:.0%}")
    r1 = res["candidate"][0] >= res["current"][0]
    r2 = pod(res, "candidate") >= 0.98 * pod(res, "current")
    v = r1 and r2 and ok3 and ok4
    lines.append(f"{best}: (1) CSI {r1}; (2) 40% POD {r2}; (3) fair BSS {ok3}; (4) peak-right {ok4} -> {'PASS' if v else 'FAIL'}")
    lines.append(f"\nVERDICT: {'adopt v2.0' + best + ' in the first guess' if v else 'not adopted; nothing changes'} (section 40)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
