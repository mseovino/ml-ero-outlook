"""Section 42: doctrine prerequisite gate (rules: VALIDATION.md section 42; thresholds from WPC training material).

G-conv: cell >= 15% (Days 1-3) -> 0.14 if GEFS day-max CAPE < 50 J/kg AND rates below the doctrine (Day 1 HRRR peak
1-h < 12.7 mm; Days 2-3 max(AIFS, AIGEFS peak 6-h) < 25.4 mm); exempt: WEST west of 117W, Model B HIGH candidates.
G-moist: GEFS day-mean PWAT < 12.7 mm -> capped at 0.049; 12.7-19.05 mm -> capped at 0.14 (HIGH candidates exempt).
Missing inputs -> no gating. Base = the deployed first guess (out of sample).
    V2A_TAG=2run python -m scripts.doctrine_gate   -> output/doctrine_gate.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "doctrine_gate.txt"
HIGH_TAU = {1: 0.4050632911392405, 3: 0.13307984790874525}


def gates(fr, b, sev):
    """(conv mask, moist_none mask, moist_mrgl mask) over frame rows."""
    day = fr.day.to_numpy()
    cape = fr.cape_max.to_numpy(float)
    pk1 = fr.hrrr_pk1.to_numpy(float)
    ffg6 = fr.ffg6.to_numpy(float)
    ai = fr.r_aifs_pk6.to_numpy(float) * ffg6
    ag = fr.r_ag_pk6.to_numpy(float) * ffg6
    with np.errstate(invalid="ignore"):
        pk6 = np.fmax(ai, ag)  # NaN only if both missing
        rate_low = np.where(day == 1, pk1 < 12.7, pk6 < 25.4)
        rate_known = np.where(day == 1, np.isfinite(pk1), np.isfinite(pk6))
        lon = grid.LON2D[fr.iy, fr.ix]
        pac = (fr.region.to_numpy() == "WEST") & (lon < -117)
        exempt = np.zeros(len(fr), bool)
        for d, t in HIGH_TAU.items():
            exempt |= (day == d) & (sev >= t) & (b >= 0.40)
        conv = (day <= 3) & (b >= 0.15) & np.isfinite(cape) & (cape < 50) & rate_known & rate_low & ~pac & ~exempt
        pw = fr.pwat_mean.to_numpy(float)
        none = (day <= 3) & np.isfinite(pw) & (pw < 12.7) & (b >= 0.05) & ~exempt
        mrgl = (day <= 3) & np.isfinite(pw) & (pw >= 12.7) & (pw < 19.05) & (b >= 0.15) & ~exempt
    return conv, none, mrgl


def west_summer_pod(arr, z, U):
    """15%-level event POD, Days 1-3, events whose cells are mostly WEST, valid Jun-Sep (pp from truth v2w)."""
    from scipy import ndimage as ndi
    from scripts.early_detect import components, near
    from scripts.fit_v12r import group_of
    from scripts.report_data import PP_SIGMA
    L = grid.land_mask()
    norm = ndi.gaussian_filter(L.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    hits = n = 0
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix")})
    pp_cache = {}
    pos = np.flatnonzero((df.day <= 3).to_numpy())  # .indices are positions in the filtered frame
    for (v, d), j in df.iloc[pos].groupby(["valid", "day"]).indices.items():
        idx = pos[j]
        if (int(v) // 100) % 100 not in (6, 7, 8, 9) or int(v) not in U:
            continue
        if v not in pp_cache:
            pp = ndi.gaussian_filter(np.where(L, U[int(v)].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
            pp_cache[v] = [e for e in components(pp >= 0.15) if (GRP[e] == "WEST").mean() > 0.5]
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[df.iy.values[idx], df.ix.values[idx]] = np.nan_to_num(arr[idx])
        fm = g >= 0.15
        for e in pp_cache[v]:
            n += 1
            hits += bool((fm & near(e)).any())
    return hits / max(n, 1), n


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.habit_layer import deployed_base
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 42: doctrine prerequisite gate (VALIDATION.md section 42)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    base = deployed_base(fr, z, yw)
    b = base[fr.k.values]
    sev = z["sev"][fr.k.values]
    conv, none, mrgl = gates(fr, b, sev)
    cands = {}
    a = base.copy(); a[fr.k.values[conv]] = 0.14
    cands["G-conv"] = a
    a2 = a.copy()
    a2[fr.k.values[mrgl]] = np.minimum(a2[fr.k.values[mrgl]], 0.14)
    a2[fr.k.values[none]] = np.minimum(a2[fr.k.values[none]], 0.049)
    cands["G-conv+G-moist"] = a2
    mon = fr.month.to_numpy()
    for nm, m in (("G-conv", conv), ("G-moist no-area", none), ("G-moist MRGL cap", mrgl)):
        lines.append(f"{nm}: rows {int(m.sum())} ({m.sum() / max(((b >= 0.15) & (fr.day <= 3).to_numpy()).sum(), 1):.1%} of >= 15% rows); by region " +
                     ", ".join(f"{r} {int((m & (fr.region == r).to_numpy()).sum())}" for r in ("NE", "SE", "MDWST", "PLAINS", "WEST")) +
                     f"; East Dec-Apr {int((m & np.isin(fr.region.to_numpy(), ['NE', 'SE', 'MDWST']) & np.isin(mon, [12, 1, 2, 3, 4])).sum())}")
    lab, _, _ = impact_labels(fr)
    for nm, m in (("G-conv", conv), ("G-moist", none | mrgl)):
        if m.any():
            lines.append(f"   gated rows {nm}: impact rate {lab[m].mean():.3f}, v2w coverage {yw[fr.k.values][m].mean():.3f}, official {z['label'][fr.k.values][m].mean():.3f}")
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    m3 = (df.day <= 3).to_numpy() & np.isfinite(base)
    imp_all = np.zeros(len(df)); imp_all[fr.k.values] = lab
    ok1 = {}
    for tn, y in (("impact", imp_all), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(base, y, df, m3)
        for k, arr in cands.items():
            T1 = fit_v20.cat_table(arr, y, df, m3)
            pw = p_worse(T1, T0)
            lines.append(f"fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
            if tn == "impact":
                ok1[k] = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
    paths = {"current": C.PROCESSED / "early_detect_preds_s42_current.npz"}
    np.savez_compressed(paths["current"], **{**{q: z[q] for q in z.files}, "p_v20": base})
    for k, arr in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s42_{k.replace('+', 'p')}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": arr})
    jobs = [(k, p) for k, p in paths.items()]
    res = builds(jobs, "ufvs_v2w_masked")
    res_off = builds(jobs, "ufvs_v2_masked")
    pod = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(R[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    for tn, R in (("v2w", res), ("official", res_off)):
        lines.append(f"{tn:8s}: weighted CSI " + ", ".join(f"{k} {R[k][0]:.4f}" for k in R) + "; 40% POD " + ", ".join(f"{k} {pod(R, k):.3f}" for k in R))
    wsp = {k: west_summer_pod(arr, z, U) for k, arr in {"current": base, **cands}.items()}
    lines.append("WEST Jun-Sep 15%-level event POD Days 1-3 (v2w): " + ", ".join(f"{k} {p:.3f} (n={n})" for k, (p, n) in wsp.items()))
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
    ok4 = {k: True for k in cands}
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in res}
        for k in cands:
            if pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                ok4[k] = False
        lines.append(f"   {reg:7s} n={len(q):3d}: peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in res))
    verdict = {}
    for k in cands:
        r2 = res[k][0] >= 0.98 * res["current"][0]
        r3 = pod(res, k) >= 0.99 * pod(res, "current")
        r5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = ok1[k] and r2 and r3 and ok4[k] and r5
        lines.append(f"{k}: (1) impact fair BSS {ok1[k]}; (2) CSI {r2}; (3) 40% POD {r3}; (4) peak-right {ok4[k]}; (5) West summer POD {r5} -> "
                     f"{'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if passing:
        Ti = {k: bss(fit_v20.cat_table(cands[k], imp_all, df, m3)) for k in passing}
        best = max(passing, key=lambda k: Ti[k])
        if len(passing) == 2 and abs(Ti["G-conv"] - Ti["G-conv+G-moist"]) < 0.0005:
            best = "G-conv"
        lines.append(f"\nVERDICT: adopt {best} (section 42)")
    else:
        lines.append("\nVERDICT: not adopted; nothing changes (section 42)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
