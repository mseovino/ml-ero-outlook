"""Section 40b: dryness on the live (official-label) v2.0 stack (rules: VALIDATION.md section 40b).

Reproduction check first (refit without dryness == cached live v2.0), then the +D refit; first guess = candidate +
deployed maps (R-east on official labels, 36c West map on v2w) + HIGH gate + small-area rule vs the deployed first guess.
    V2A_TAG=2run python -m scripts.inputs_d_official   -> output/inputs_d_official.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "inputs_d_official.txt"


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.habit_layer import deployed_base
    from scripts.impact_gate import impact_labels
    from scripts.inputs_ds import extra, with_maps
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 40b: dryness on the official-label v2.0 stack (VALIDATION.md section 40b)."]
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    yo = z["label"].astype(float)  # official masked UFVS, as the live v2.0 was fitted
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    D, _ = extra(df)
    fit_v20.fit = lr_fit(1.0)

    def refit(X):
        p = np.full(len(df), np.nan)
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            pp, _, _, _ = fit_v20.preds(X, yo, df, day, True)
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        return p
    pb = refit(X20)
    m3 = (df.day <= 3).to_numpy() & np.isfinite(z["p_v20"])
    diff = float(np.nanmax(np.abs(pb[m3] - z["p_v20"][m3])))
    lines.append(f"reproduction check: refit without dryness vs cached live v2.0, max |diff| {diff:.2e}")
    print(lines[-1], flush=True)
    if not diff < 1e-6:
        lines.append("\nVERDICT: stopped — the base refit does not reproduce the cached v2.0 (section 40b)")
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return
    pd_ = refit(np.hstack([X20, D]))
    print("+D refit done", flush=True)
    fr = frame()
    cur = deployed_base(fr, z, yw)
    cand = with_maps(fr, np.where(np.isfinite(pd_), pd_, z["p_v20"]), yw)
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    for tn, y in (("v2w", yw), ("official", yo), ("impact", imp)):
        T0, T1 = fit_v20.cat_table(cur, y, df, m3), fit_v20.cat_table(cand, y, df, m3)
        pw = p_worse(T1, T0)
        lines.append(f"fair BSS {tn:8s}: current {bss(T0):.4f} -> +D {bss(T1):.4f} (P(worse) {pw:.0%})")
        if tn == "v2w":
            ok3 = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
    paths = {"current": C.PROCESSED / "early_detect_preds_s40b_current.npz", "+D": C.PROCESSED / "early_detect_preds_s40b_D.npz"}
    for k, arr in (("current", cur), ("+D", cand)):
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": arr})
    jobs = [(k, p) for k, p in paths.items()]
    res = builds(jobs, "ufvs_v2w_masked")
    res_off = builds(jobs, "ufvs_v2_masked")
    pod = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(R[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    for tn, R in (("v2w", res), ("official", res_off)):
        lines.append(f"{tn:8s}: weighted CSI current {R['current'][0]:.4f} -> +D {R['+D'][0]:.4f}; 40% POD {pod(R, 'current'):.3f} -> {pod(R, '+D'):.3f}")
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
        ppf = ndi.gaussian_filter(np.where(Lm, Ub[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        fc = {1: ({"FG-v20": g0},) if g0 is not None else None}
        for foot in systems_for(v, ppf, fc, W):
            rr = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(ppf[foot].max())))
            for k in res:
                g = res[k][2].get(v)
                if g is not None:
                    rr[k] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(rr)
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"Systems (Day 1, {len(sy)}, v2w): overshoot {np.mean(sy['current'] > sy.obs):.1%} -> {np.mean(sy['+D'] > sy.obs):.1%}; "
                 f"peak right {np.mean(sy['current'] == sy.obs):.1%} -> {np.mean(sy['+D'] == sy.obs):.1%}")
    ok4 = True
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        a, bb = np.mean(q["current"] == q.obs), np.mean(q["+D"] == q.obs)
        if a - bb > max(0.05, 2 / len(q)):
            ok4 = False
        lines.append(f"   {reg:7s} n={len(q):3d}: peak right {a:.0%} -> {bb:.0%}")
    r1 = res["+D"][0] >= res["current"][0]
    r2 = pod(res, "+D") >= 0.98 * pod(res, "current")
    ok = r1 and r2 and ok3 and ok4
    lines.append(f"(1) CSI {r1}; (2) 40% POD {r2}; (3) fair BSS {ok3}; (4) peak-right {ok4} -> {'PASS' if ok else 'FAIL'}")
    lines.append(f"\nVERDICT: {'PASS -> shadow in the viewer, first guess after >= 21 live days not worse on the two-truth scorecard' if ok else 'not adopted; nothing changes'} (section 40b)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
