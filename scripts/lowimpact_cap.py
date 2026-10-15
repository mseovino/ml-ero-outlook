"""Section 41: low-impact marginal cap (rules: VALIDATION.md section 41).

First-guess cells >= 15% (Days 1-3) in the low-rate regime with a low impact-layer value are set to 0.14. Base = the
deployed first guess (out of sample); if section 40 adopted a candidate, its stage-2 first-guess base instead.
    V2A_TAG=2run python -m scripts.lowimpact_cap   -> output/lowimpact_cap.txt, models/lowimpact_cap.json (tau)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
import json

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "lowimpact_cap.txt"
MODEL = C.MODELS / "lowimpact_cap.json"
HIGH_TAU = {1: 0.4050632911392405, 3: 0.13307984790874525}
FIT_END = 20260630
CAP, IMPACT_MAX = 0.14, 0.05


def regime41(day, g):
    """Section 35 regime; Days 2-3 fall back to the AIFS ratio alone when AIGEFS is missing."""
    if int(day) == 1:
        return (g["p_hrrr"] < 0.10) & (g["r_hrrr_pk1"] < 0.5) & (g["r_hrrr_pk3"] < 0.35)
    ra, rg = np.asarray(g["r_aifs_pk6"], float), np.asarray(g["r_ag_pk6"], float)
    ok_r = np.where(np.isfinite(rg), (ra < 0.5) & (rg < 0.5), ra < 0.5)
    return ok_r & (np.asarray(g["cape_max"], float) < 500)


def impact_oof(fr, base):
    """Culture-neutral impact layer, leave one month out, on cells with base >= 15% (as scripts/impact_layer.fit)."""
    from sklearn.linear_model import LogisticRegression
    from scripts.impact_gate import GROUPS, design, impact_labels
    lab, _, _ = impact_labels(fr)
    month = (fr.valid // 100).to_numpy()
    ng = len(GROUPS)
    oof = np.full(len(fr), np.nan)
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (base >= 0.15)
        X = design(day, fr, base, fr.region.values)
        for mo in np.unique(month[dm]):
            tr, te = dm & (month != mo), dm & (month == mo)
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], lab[tr])
            Xb = X[te].copy()
            Xb[:, -ng:] = X[tr][:, -ng:].mean(0)
            oof[te] = lr.predict_proba(Xb)[:, 1]
    return oof, lab


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.habit_layer import deployed_base
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 41: low-impact marginal cap (VALIDATION.md section 41)."]
    z = np.load(CACHE)
    yw_all, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    s40 = (C.OUTPUT / "inputs_ds.txt")
    if s40.exists() and "VERDICT: adopt" in s40.read_text(encoding="utf-8"):
        base_full = np.load(C.PROCESSED / "early_detect_preds_s40_candidate.npz")["p_v20"]
        lines.append("base: section-40 adopted candidate (with R-east + 36c maps)")
    else:
        base_full = deployed_base(fr, z, yw_all)
        lines.append("base: deployed first guess (v2.0 + R-east + 36c)")
    b = base_full[fr.k.values]
    imp, lab = impact_oof(fr, b)
    print("impact OOF done", flush=True)
    reg = np.zeros(len(fr), bool)
    for day in (1, 2, 3):
        m = (fr.day == day).to_numpy()
        reg[m] = np.asarray(regime41(day, fr[m]))
    sev = z["sev"][fr.k.values]
    exempt = np.zeros(len(fr), bool)
    for day, t in HIGH_TAU.items():
        exempt |= (fr.day == day).to_numpy() & (sev >= t) & (b >= 0.40)
    fit_m = (fr.init <= FIT_END).to_numpy()
    tau = {}
    for day in (1, 2, 3):
        elig = (fr.day == day).to_numpy() & (b >= 0.15) & reg & ~exempt & np.isfinite(imp)
        best = 0.0
        for t in np.round(np.arange(0.01, 0.51, 0.01), 2):
            cap = fit_m & elig & (imp < t)
            if cap.sum() and lab[cap].mean() < IMPACT_MAX:
                best = float(t)
        tau[day] = best
        c = fit_m & elig & (imp < best)
        lines.append(f"Day {day}: tau {best:.2f}; fit-period regime cells >= 15% {int((fit_m & elig).sum())}, capped {int(c.sum())} "
                     f"(impact rate {lab[c].mean() if c.any() else float('nan'):.3f}, v2w coverage {yw_all[fr.k.values][c].mean() if c.any() else float('nan'):.3f})")
    capm = np.zeros(len(fr), bool)
    for day in (1, 2, 3):
        capm |= (fr.day == day).to_numpy() & (b >= 0.15) & reg & ~exempt & np.isfinite(imp) & (imp < tau[day])
    cand = base_full.copy()
    cand[fr.k.values[capm]] = CAP
    n_before = int(((b >= 0.15) & reg).sum())
    n_after = int(((cand[fr.k.values] >= 0.15) & reg).sum())
    r1 = n_after <= 0.70 * n_before
    lines.append(f"(1) regime cells >= 15% Days 1-3: {n_before} -> {n_after} ({n_after / max(n_before, 1) - 1:+.0%}) {r1}")
    for per, pm in (("all", np.ones(len(fr), bool)), ("held-back", ~fit_m)):
        c = capm & pm
        lines.append(f"   capped cells ({per}): {int(c.sum())}; impact rate {lab[c].mean() if c.any() else float('nan'):.3f}; "
                     f"v2w {yw_all[fr.k.values][c].mean() if c.any() else float('nan'):.3f}; official {z['label'][fr.k.values][c].mean() if c.any() else float('nan'):.3f}")
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    m3 = (df.day <= 3).to_numpy() & np.isfinite(base_full)
    imp_all = np.zeros(len(df))
    imp_all[fr.k.values] = lab
    for nm, y in (("impact", imp_all), ("v2w", yw_all), ("official", z["label"].astype(float))):
        for per, pm in (("all", m3), ("held-back", m3 & (df.init >= 20260701).to_numpy())):
            T0, T1 = fit_v20.cat_table(base_full, y, df, pm), fit_v20.cat_table(cand, y, df, pm)
            pw = p_worse(T1, T0)
            lines.append(f"fair BSS {nm:8s} {per:9s}: current {bss(T0):.4f} -> capped {bss(T1):.4f} (P(worse) {pw:.0%})")
            if nm == "impact" and per == "all":
                r2 = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
    paths = {"current": C.PROCESSED / "early_detect_preds_s41_current.npz", "capped": C.PROCESSED / "early_detect_preds_s41_capped.npz"}
    np.savez_compressed(paths["current"], **{**{k: z[k] for k in z.files}, "p_v20": base_full})
    np.savez_compressed(paths["capped"], **{**{k: z[k] for k in z.files}, "p_v20": cand})
    jobs = [(k, p) for k, p in paths.items()]
    res = builds(jobs, "ufvs_v2w_masked")
    res_off = builds(jobs, "ufvs_v2_masked")
    pod = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(R[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    for tn, R in (("v2w", res), ("official", res_off)):
        lines.append(f"{tn:8s}: weighted CSI current {R['current'][0]:.4f} -> capped {R['capped'][0]:.4f}; 40% POD {pod(R, 'current'):.3f} -> {pod(R, 'capped'):.3f}")
    r3 = res["capped"][0] >= 0.98 * res["current"][0] and pod(res, "capped") >= 0.99 * pod(res, "current")
    # systems on v2w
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
    lines.append(f"Systems (Day 1, {len(sy)}, v2w): overshoot current {np.mean(sy['current'] > sy.obs):.1%} -> capped "
                 f"{np.mean(sy['capped'] > sy.obs):.1%}; peak right {np.mean(sy['current'] == sy.obs):.1%} -> {np.mean(sy['capped'] == sy.obs):.1%}")
    r4 = True
    for rg, q in sy[sy.obs >= 2].groupby("region"):
        a, bb = np.mean(q["current"] == q.obs), np.mean(q["capped"] == q.obs)
        if a - bb > max(0.05, 2 / len(q)):
            r4 = False
        lines.append(f"   {rg:7s} n={len(q):3d}: peak right {a:.0%} -> {bb:.0%}")
    ok = r1 and r2 and r3 and r4
    lines.append(f"(1) {r1}; (2) impact fair BSS not worse {r2}; (3) CSI/POD {r3}; (4) peak-right {r4} -> {'PASS' if ok else 'FAIL'}")
    lines.append(f"\nVERDICT: {'adopt the low-impact marginal cap' if ok else 'not adopted; nothing changes'} (section 41)")
    MODEL.write_text(json.dumps({"tau": {str(k): v for k, v in tau.items()}, "cap": CAP, "impact_max": IMPACT_MAX,
                                 "adopted": ok, "live": False}, indent=1))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
