"""Section 36c: cool-season West low-rate map (v2w labels, lower only) on top of the deployed R-east. Rules: section 36c.

Current = deployed R-east (out of sample, LOMO). Candidate = current + WEST Oct-May map, LOMO over Oct-May months.
Scored on v2w (rules) and on official masked UFVS (reported). Only the parent sets ERO_TRUTH (workers inherit the
value current when each pool starts; the section-36 bug was the module forcing it in every worker).
    V2A_TAG=2run python -m scripts.truth_v2w_cool   -> output/truth_v2w_cool.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import json

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "truth_v2w_cool.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def truth_labels(name, z):
    u = np.load(C.PROCESSED / f"{name}.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    y = np.zeros(len(z["valid"]))
    for v in np.unique(z["valid"]):
        idx = np.where(z["valid"] == v)[0]
        y[idx] = U[int(v)][z["iy"][idx], z["ix"][idx]]
    return y, U


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.lowrate_cal import CANDS, corrected
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 36c: cool-season West low-rate map on truth v2w (VALIDATION.md section 36c)."]
    z = np.load(CACHE)
    yw, Uw = truth_labels("ufvs_v2w_masked", z)
    yo, Uo = truth_labels("ufvs_v2_masked", z)
    assert np.array_equal(yo, z["label"].astype(float))
    base = z["p_v20"].astype(float)
    from scripts.lowrate_cal import apply_map, fit_map, regime
    fr = frame()
    cur = corrected(fr, len(base), base=base, cands={"R-east": CANDS["R-east"]})["R-east"]
    cand = cur.copy()
    fr["label"] = yw[fr.k.values]
    for day in (1, 2, 3):
        d = fr[(fr.day == day) & (fr.p_v20 >= 0.05) & (fr.region == "WEST") & fr.month.isin(COOL)]
        d = d[regime(day, d).to_numpy()]
        mo = (d.valid // 100).to_numpy()
        for mm in np.unique(mo):
            tr, te = mo != mm, mo == mm
            a, b = fit_map(d.p_v20.values[tr], d.label.values[tr], d.valid.values[tr])
            cand[d.k.values[te]] = apply_map(d.p_v20.values[te], a, b, True)
        a, b = fit_map(d.p_v20.values, d.label.values, d.valid.values)
        lines.append(f"Day {day} WEST Oct-May regime: cells {len(d)}, days {d.valid.nunique()}, obs v2w {d.label.mean():.3f}, "
                     f"v2.0 {d.p_v20.mean():.3f}, corrected (LOMO) {cand[d.k.values].mean():.3f}; full-data map {a:+.2f},{b:.2f}")
    P = {"current": cur, "cand": cand}
    df, _ = fit_v12.load("v10")  # clim/day/valid columns for the categorical table (labels unused)
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    grp = group_of(grid.LAT2D, grid.LON2D)[df.iy, df.ix]
    wc1 = (grp == "WEST") & np.isin((df.valid // 100 % 100).to_numpy(), COOL) & (df.day == 1).to_numpy()
    ok1 = {}
    for nm, lab in (("v2w", yw), ("official", yo)):
        m = (df.day <= 3).to_numpy() & np.isfinite(base)
        T0 = fit_v20.cat_table(cur, lab, df, m)
        lines.append(f"West Oct-May Day 1 on {nm}: obs {lab[wc1].mean():.4f}; " +
                     ", ".join(f"{k} {v[wc1].mean():.4f}" for k, v in P.items()))
        for k in ("cand",):
            T1 = fit_v20.cat_table(P[k], lab, df, m)
            pw = p_worse(T1, T0)
            lines.append(f"fair BSS Days 1-3 on {nm}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} ({bss(T1) - bss(T0):+.4f}, P(worse) {pw:.0%})")
            if nm == "v2w":
                ok1[k] = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
    paths = {}
    for k, v in P.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s36c_{k[0]}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": v})
    jobs = [(k, paths[k]) for k in P]
    res = builds(jobs, "ufvs_v2w_masked")
    res_off = builds(jobs, "ufvs_v2_masked")
    for nm, R in (("v2w", res), ("official", res_off)):
        lines.append(f"weighted event CSI Days 1-3 on {nm}: " + ", ".join(f"{k} {R[k][0]:.4f}" for k in R) +
                     "; Day-1 40%/70% hits " + ", ".join(f"{k} {R[k][1][('FG', 0.40, 1)][0]}/{R[k][1][('FG', 0.70, 1)][0]}" for k in R))
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs, fa, gap = [], {k: 0 for k in P}, []
    for v, g0 in res["current"][2].items():
        if v not in Uw:
            continue
        obs = Uw[v] & Lm
        pp = ndi.gaussian_filter(np.where(Lm, Uw[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        near40 = grid.points_within(grid.LAT2D[obs], grid.LON2D[obs], km=40.0) & Lm if obs.any() else np.zeros_like(Lm)
        fg = {k: res[k][2].get(v) for k in P}
        fg = {k: (small_rule(g) if g is not None else None) for k, g in fg.items()}
        for k in P:
            if fg[k] is not None and (v // 100) % 100 in COOL:
                fa[k] += int(((fg[k] >= 0.25) & (GRP == "WEST") & ~near40).sum())
        w1 = W.get((v, 1))
        if w1 is not None:
            for k in P:
                if fg[k] is not None:
                    mm = (fg[k] >= 0.25) & (w1 == 0) & Lm
                    for reg in np.unique(GRP[mm]):
                        r_ = mm & (GRP == reg)
                        gap.append(dict(cand=k, region=reg, cells=int(r_.sum()), ver=int((r_ & near40).sum())))
        fc = {1: ({"FG-v20": g0},) if g0 is not None else None}
        for foot in systems_for(v, pp, fc, W):
            r = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(pp[foot].max())))
            for k in P:
                if fg[k] is not None:
                    r[k] = cat_of(float(fg[k][foot].max()))
            recs.append(r)
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"\nSystems (Day 1, {len(sy)}, v2w): overshoot all / WEST / NE / SE; peak right")
    for k in P:
        ov = lambda q: np.mean(q[k] > q.obs)
        lines.append(f"   {k:13s}: {ov(sy):.1%} / {ov(sy[sy.region == 'WEST']):.1%} / {ov(sy[sy.region == 'NE']):.1%} / "
                     f"{ov(sy[sy.region == 'SE']):.1%}; peak right {np.mean(sy[k] == sy.obs):.1%}")
    ok3 = {"cand": True}
    lines.append("Peak right on systems observed SLGT+ by region (" + " / ".join(P) + "):")
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in P}
        for k in ok3:
            if reg == "WEST" and pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                ok3[k] = False
        lines.append(f"   {reg:7s} n={len(q):3d}: " + " / ".join(f"{pr[k]:.0%}" for k in P))
    lines.append("West Oct-May Day-1 first guess >= 25% not verifying within 40 km (cells): " + ", ".join(f"{k} {fa[k]}" for k in P))
    gd = pd.DataFrame(gap)
    if len(gd):
        t = gd.groupby(["region", "cand"])[["cells", "ver"]].sum()
        lines.append("Philosophy gap (Day 1 first guess >= 25% where WPC 08Z had no risk area; cells (verified within 40 km, v2w)):")
        for reg in sorted(gd.region.unique()):
            lines.append(f"   {reg:7s}: " + ", ".join(f"{k} {int(t.loc[(reg, k), 'cells'])} ({t.loc[(reg, k), 'ver'] / max(t.loc[(reg, k), 'cells'], 1):.0%})"
                                                 for k in P if (reg, k) in t.index))
    verdict = {}
    for k in ok3:
        ok2 = res[k][0] >= res["current"][0]
        ok4 = fa[k] < fa["current"]
        verdict[k] = ok1[k] and ok2 and ok3[k] and ok4
        lines.append(f"{k}: (1) fair BSS {ok1[k]}; (2) weighted CSI {res['current'][0]:.4f} -> {res[k][0]:.4f} {ok2}; "
                     f"(3) West peak-right {ok3[k]}; (4) West cool FA {ok4} -> {'PASS' if verdict[k] else 'FAIL'}")
    lines.append("\nVERDICT: " + ("adopt the cool-season West map (section 36c)" if verdict["cand"]
                                   else "not adopted; live first guess unchanged (section 36c)"))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
