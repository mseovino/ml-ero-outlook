"""Section 59: urban 56b - U2L (land-normalized urban fraction), U3 (threshold interactions u x max(r - 0.5, 0)), U3x (U3
without the main urban terms) against the deployed HFA + U2 first guess. Rules: VALIDATION.md section 59 (= section 56
rules (1)-(7) against the incumbent; within 0.0005 the incumbent stays). Generated from scripts/urban56.py.
    V2A_TAG=2run python -m scripts.urban59   -> output/urban59.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid, stack

REPORT = C.OUTPUT / "urban59.txt"
LANDF = C.PROCESSED / "us_land_frac.npz"


def us_land_frac():
    """Fraction of each 0.5-degree box that is US land: Natural Earth 50 m land AND inside a CONUS NWS CWA (drops ocean,
    Mexico and Canada), on the same 0.025-degree subgrid as scripts/urban_grid."""
    if LANDF.exists():
        return np.load(LANDF)["f"]
    import cartopy.io.shapereader as shpreader
    from shapely import contains_xy
    from shapely.ops import unary_union
    from scripts.office_scale import cwas
    land = unary_union(list(shpreader.Reader(shpreader.natural_earth("50m", "physical", "land")).geometries()))
    us = unary_union([g for _, g in cwas()]).intersection(land)
    off = np.arange(-0.2375, 0.2376, 0.025)
    oy, ox = np.meshgrid(off, off, indexing="ij")
    L = grid.land_mask()
    f = np.zeros(L.shape, np.float32)
    for j in range(grid.NY):
        for i in range(grid.NX):
            if L[j, i]:
                f[j, i] = contains_xy(us, grid.LON2D[j, i] + ox.ravel(), grid.LAT2D[j, i] + oy.ravel()).mean()
    np.savez_compressed(LANDF, f=f)
    return f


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
    lines = ["Section 59: urban 56b against the deployed HFA + U2 (VALIDATION.md section 59)."]
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = with_gconv(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)[0]
    df, Xc = fit_v12.load("v10")
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    base = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    from scripts.urban_grid import load as load_urban
    uf, un = load_urban()
    u = uf[df.iy.values, df.ix.values][:, None].astype(np.float32)
    u3 = un[df.iy.values, df.ix.values][:, None].astype(np.float32)
    off = Xc.shape[1] + A.shape[1]
    ra = base[:, off + fit_v20.NAMES.index("r_aifs_pk6")][:, None]
    rg = base[:, off + fit_v20.NAMES.index("r_ag_pk6")][:, None]
    lf = us_land_frac()
    from scipy import ndimage as ndi_
    ufl = np.where(lf >= 0.05, np.minimum(uf / np.maximum(lf, 1e-6), 1.0), uf).astype(np.float32)
    uL = ufl[df.iy.values, df.ix.values][:, None]
    uL3 = ndi_.maximum_filter(ufl, size=3)[df.iy.values, df.ix.values][:, None]
    ta, tg = np.maximum(ra - 0.5, 0), np.maximum(rg - 0.5, 0)
    # exactly as deployed: hfa.urban_columns casts the products to float32 (a float64 product differs by ~3e-8, which
    # moves some capped-map outputs by up to 0.24 - see the step-map sensitivity note in VALIDATION.md section 59)
    U2 = np.hstack([base, hfa.urban_columns(df.iy.values, df.ix.values, ra[:, 0], rg[:, 0])])
    f32 = lambda a: a.astype(np.float32)
    specs = {"U2L": np.hstack([base, uL, uL3, f32(uL * ra), f32(uL * rg)]), "U3": np.hstack([base, u, u3, f32(u * ta), f32(u * tg)]),
             "U3x": np.hstack([base, f32(u * ta), f32(u * tg)])}
    for nm_, (la_, lo_) in {"Miami": (25.75, -80.25), "New York": (40.75, -74.0), "San Diego": (32.75, -117.15),
                            "San Francisco": (37.75, -122.4), "Phoenix": (33.45, -112.07)}.items():
        j_, i_ = np.unravel_index(np.argmin((grid.LAT2D - la_) ** 2 + (grid.LON2D - lo_) ** 2), uf.shape)
        lines.append(f"  {nm_:14s} u_frac {uf[j_, i_]:.2f} -> per US land {ufl[j_, i_]:.2f} (land {lf[j_, i_]:.2f})")
    d13r = (df.day <= 3).to_numpy()
    lines.append(f"urban rows (Days 1-3): u_frac > 0 {np.mean(u[d13r, 0] > 0):.1%}, > 0.25 {np.mean(u[d13r, 0] > .25):.2%}")

    def refit(X, d):
        fit_v12.rng = np.random.default_rng(0)
        return fit_v20.preds(X, y, df, d, True)[0]
    worst = 0.0
    for d in (1, 2, 3):
        m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
        worst = max(worst, float(np.nanmax(np.abs(refit(U2, d)[m] - z["p_v20"][m]))))
    lines.append(f"reproduction check (U2 refit vs hfa_u_oof, Days 1-3): max |diff| {worst:.2e}")
    chain = {}
    for nm, X in specs.items():
        full = z["p_v20"].astype(float).copy()
        for d in (1, 2, 3):
            m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
            full[m] = refit(X, d)[m]
        f2 = fr.copy()
        f2["p_v20"] = full[f2.k.values]
        chain[nm] = with_gconv(f2, deployed(f2, full, yw), sev)[0]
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
                if sn == "cool" and g in ("WEST", "PLAINS") and pw >= 0.5:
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
        paths[k] = C.PROCESSED / f"early_detect_preds_s59_{k}.npz"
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
    ucell = uf[df.iy.values, df.ix.values] >= 0.25
    rmax = np.maximum(ra[:, 0], rg[:, 0])
    for k, a in {"current": cur, **cands}.items():  # reported: "nuisance" SLGT+ in urban cells on low ratios
        nm = d13 & ucell & (rmax < 0.25) & (a >= 0.15)
        lines.append(f"urban SLGT+ with r < 0.25 {k}: {int(nm.sum())} cell-days, impact hit rate {imp[nm].mean() if nm.any() else float('nan'):.3f}")
    from scripts.coastal_small import CORR
    import pandas as pd
    for k, a in {"current": cur, **cands}.items():  # reported: SE FL corridor, impact days with SLGT+ / non-impact days with SLGT+
        hit = fa = n = 0
        rows13 = np.flatnonzero(d13)
        for _, idx in pd.Series(rows13).groupby([df.valid.values[rows13], df.day.values[rows13]]).indices.items():
            rows = rows13[idx]
            c = CORR[df.iy.values[rows], df.ix.values[rows]]
            if not c.any():
                continue
            y_, p_ = bool(imp[rows][c].any()), bool(a[rows][c].max() >= 0.15)
            n += y_; hit += y_ and p_; fa += (not y_) and p_
        lines.append(f"SE FL corridor SLGT+ {k}: impact days caught {hit}/{n}, non-impact days with SLGT+ {fa}")
    passing = [k for k in cands if verdict[k]]
    if worst > 1e-6:
        lines.append("VERDICT: void - the reproduction check failed")
    elif passing:
        best = max(passing, key=lambda k: pooled[k][0])
        cur_imp = bss(fit_v20.cat_table(cur, imp, df, d13))
        if pooled[best][0] - cur_imp < 0.0005:
            lines.append(f"VERDICT: {best} passes but is within 0.0005 of the incumbent ({pooled[best][0]:.4f} vs {cur_imp:.4f}): incumbent stays (section 59)")
        else:
            lines.append(f"VERDICT: {best} passes (section 59); double checks next, then the user's OK")
    else:
        lines.append("VERDICT: no candidate passes; incumbent U2 stays (section 59)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
