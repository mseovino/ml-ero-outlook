"""Section 99c (post-hoc, VALIDATION.md section 99): T2 = lower-only Platt map for a flagged region's Oct-May cells
(forecast >= .05), leave-one-month-out on the coverage labels, after deployed() and before D2b; one candidate per region
flagged by 99a (data/processed/s99_flagged.npy) plus T2-all when >= 2. Rules (1)-(5), (6'), (7). Generated from s98e.
    V2A_TAG=2run python -m scripts.s99e   -> output/s99e.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid, stack

REPORT = C.OUTPUT / "s99e.txt"


def d2b(fr, base_full, sev):
    """Live D2b: doctrine_gate conv cells limited to Slight (min(p, .39)), section 71 / 89."""
    from scripts.doctrine_gate import gates
    k = fr.k.values
    conv, _, _ = gates(fr, base_full[k], sev)
    out = base_full.copy()
    out[k[conv]] = np.minimum(base_full[k[conv]], 0.39)
    return out


def cpc_columns(df):
    """Section 94 columns per row: c_pct (percentile / 100, init - 2 day value), its 3x3-cell mean, c_missing."""
    from scipy import ndimage as ndi_
    from scripts.cpc_soil import Pct
    P = Pct()
    n = len(df)
    c = np.full(n, np.nan, np.float32); c3 = np.full(n, np.nan, np.float32)
    inits = df.init.to_numpy()
    for s_ in np.unique(inits):
        g = P.grid(int(s_))
        if g is None:
            continue
        g = g / 100.0
        fin = np.isfinite(g)
        num = ndi_.uniform_filter(np.where(fin, g, 0.0), size=3)
        den = ndi_.uniform_filter(fin.astype(float), size=3)
        g3 = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        j = np.flatnonzero(inits == s_)
        c[j] = g[df.iy.values[j], df.ix.values[j]]
        c3[j] = g3[df.iy.values[j], df.ix.values[j]]
    miss = ~np.isfinite(c)
    c = np.where(miss, 0.5, c).astype(np.float32)
    c3 = np.where(np.isfinite(c3), c3, c).astype(np.float32)
    return c[:, None], c3[:, None], miss.astype(np.float32)[:, None]


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 99c: T2 cool-season regional maps against the deployed HFA + U2 with D2b (VALIDATION.md section 99)."]
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = d2b(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)
    df, _ = fit_v12.load("v10")
    y = z["label"].astype(float)
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.fit_v12r import group_of as _g
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    flagged = [str(x) for x in np.load(C.PROCESSED / "s99_flagged.npy")]
    assert flagged, "99a flagged nothing: 99c does not run"
    G = _g(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    coolm = np.isin((df.valid // 100 % 100).to_numpy(), (10, 11, 12, 1, 2, 3, 4, 5))
    mon = (df.valid // 100).to_numpy()
    sets = {f"T2-{g}": [g] for g in flagged}
    if len(flagged) >= 2:
        sets["T2-all"] = flagged
    T = {}
    for nm, gs in sets.items():
        t = pre.copy()
        n = 0
        for d in (1, 2, 3):
            for g in gs:
                m = np.isin(G, [g]) & coolm & (df.day == d).to_numpy() & np.isfinite(pre) & (pre >= 0.05)
                for mm in np.unique(mon[m]):
                    tr, te = m & (mon != mm), m & (mon == mm)
                    a_, b_ = fit_map(pre[tr], yw[tr], df.valid.values[tr])
                    t[te] = apply_map(pre[te], a_, b_, True)
                    n += int(te.sum())
        lines.append(f"{nm} ({gs}): rows mapped {n:,}; mean change on mapped rows {np.nanmean((t - pre)[np.isin(G, gs) & coolm & (pre >= .05)]):+.4f}")
        T[nm] = t
    worst = 0.0
    chain = {nm: d2b(fr, t, sev) for nm, t in T.items()}
    specs = {nm: None for nm in T}
    d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    cands = {k: np.where(d13, chain[k], cur) for k in specs}
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    prim, pooled = {}, {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        for d in (1, 2, 3, "pooled"):
            mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
            T0 = fit_v20.cat_table(cur, yy, df, mm)
            row = [f"current {bss(T0):.4f}"]
            for k, a in cands.items():
                T1 = fit_v20.cat_table(a, yy, df, mm)
                row.append(f"{k} {bss(T1):.4f} ({p_worse(T1, T0):.0%})")
                if tn == "impact":
                    if d == "pooled":
                        pooled[k] = (bss(T1), p_worse(T1, T0))
                    else:
                        prim.setdefault(k, []).append(bss(T1) > bss(T0))
            lines.append(f"fair BSS {tn:8s} Day {d}: " + ", ".join(row))
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    cool_ok = {k: True for k in cands}
    lines.append("region x season impact fair BSS (current -> candidates, P(worse)):")
    for g in sorted(set(grp[d13])):
        for sn, sm in (("warm", warm), ("cool", ~warm)):
            mm = d13 & (grp == g) & sm
            if imp[mm].sum() < 50:
                continue
            T0 = fit_v20.cat_table(cur, imp, df, mm)
            row = []
            for k, a in cands.items():
                T1 = fit_v20.cat_table(a, imp, df, mm)
                pw = p_worse(T1, T0)
                row.append(f"{k} {bss(T1):+.4f} ({pw:.0%})")
                if sn == "cool" and g in ("WEST", "PLAINS"):
                    from scripts.s97 import boot_delta
                    pm = float(np.mean(boot_delta(T1, T0) < -0.002))
                    row[-1] += f" [P(delta < -.002) {pm:.0%}]"
                    if pm >= 0.80:  # rule (6')
                        cool_ok[k] = False
            lines.append(f"  {g:8s} {sn}: current {bss(T0):+.4f} | " + ", ".join(row))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    z1 = {k: (np.where(z["day"] == 1, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}
    gap = {k: gap45(a, z1, {(v, 4): c for (v, d), c in W.items() if d == 1}, cell_cwa, tree, ids)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = {}
    for k, a in {"current": cur, **cands}.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s99e_{k}.npz"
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

    def pod40(st):
        return sum(st.get(("FG", 0.40, d), [0, 0])[0] for d in (1, 2, 3)) / max(sum(st.get(("FG", 0.40, d), [0, 0])[1] for d in (1, 2, 3)), 1)
    ev = {k: (wcsi(res[k][1]), pod40(res[k][1])) for k in res}
    lines.append("weighted event CSI / 40% POD (v2w, Days 1-3): " + ", ".join(f"{k} {a:.4f} / {b:.3f}" for k, (a, b) in ev.items()))
    wsp = {k: west_summer_pod(a, z, U)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("WEST Jun-Sep 15% event POD: " + ", ".join(f"{k} {v:.3f}" for k, v in wsp.items()))
    v2w_ok = {k: bss(fit_v20.cat_table(a, yw, df, d13)) >= bss(fit_v20.cat_table(cur, yw, df, d13)) for k, a in cands.items()}
    verdict = {}
    for k in cands:
        r = [all(prim[k]) and pooled[k][1] < 0.20, ev[k][0] >= ev["current"][0], ev[k][1] >= 0.97 * ev["current"][1],
             gap[k] <= gap["current"] + 0.02, wsp[k] >= 0.95 * wsp["current"], cool_ok[k], v2w_ok[k]]
        verdict[k] = all(r)
        lines.append(f"{k}: " + "; ".join(f"({i + 1}) {v}" for i, v in enumerate(r)) + f" -> {'PASS' if verdict[k] else 'FAIL'}")
    for yn, ym in (("2025", (df.valid < 20260101).to_numpy()), ("2026", (df.valid >= 20260101).to_numpy())):
        mm = d13 & ym
        T0 = fit_v20.cat_table(cur, imp, df, mm)
        lines.append(f"impact fair BSS {yn}: current {bss(T0):.4f}, " + ", ".join(
            f"{k} {bss(fit_v20.cat_table(a, imp, df, mm)):.4f} ({p_worse(fit_v20.cat_table(a, imp, df, mm), T0):.0%})" for k, a in cands.items()))
    passing = [k for k in cands if verdict[k]]
    if worst > 1e-6:
        lines.append("VERDICT: void - the reproduction check failed")
    elif passing:
        best = max(passing, key=lambda k: pooled[k][0])
        cur_imp = bss(fit_v20.cat_table(cur, imp, df, d13))
        if pooled[best][0] - cur_imp < 0.0005:
            lines.append(f"VERDICT: {best} passes but is within 0.0005 of the incumbent ({pooled[best][0]:.4f} vs {cur_imp:.4f}): incumbent stays (section 99c)")
        else:
            lines.append(f"VERDICT: {best} passes (section 99c); double checks next, then the user's OK")
    else:
        lines.append("VERDICT: no candidate passes; incumbent stays (section 99c)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
