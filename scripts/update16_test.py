"""Section 49: trained Day 1 16Z update (rules: VALIDATION.md section 49 / 49b, written before any data was pulled).

Candidates (Day 1 only): U-noobs (v2.0 Stage B refit on 06Z + 12Z HRRR columns and Stage A' = models/v2a_hrrr_lgbm_u16),
U (+ MRMS Pass1 rain observed 12-14Z), U+06 (U with 06Z GEFS / AI inputs; added when that history is complete,
UPDATE16_WITH_06=1). Each runs through the deployed Day 1 pipeline with the 06Z + 12Z HRRR values in the map regime and
G-conv checks. Compared with the deployed 00Z Day 1 first guess on the same valid days; WPC 16Z Day 1 reported.
    V2A_TAG=2run python -m scripts.update16_test   -> output/update16_test.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
import io
import zipfile

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "update16_test.txt"
HCOLS = ("p_hrrr", "hrrr_tot", "hrrr_pk1", "r_hrrr_pk1", "r_hrrr_pk3", "r_hrrr_tot")


def obs_columns(df):
    """Rain observed 12-14Z (MRMS Pass1 01H, hours ending 13Z and 14Z) for Day 1 rows; zeros elsewhere / when missing.
    max 1-h (cell max), 2-h total cell mean, 2-h total cell max (sum of the hourly cell maxima, an upper bound), 2-h
    total max / 1-h FFG, 3x3-cell max of the max 1-h. Amounts as log1p(mm / 25.4)."""
    out = np.zeros((len(df), 5), np.float32)
    d1 = np.flatnonzero((df.day == 1).to_numpy())
    sub = df.iloc[d1]
    for v, j in sub.groupby("valid").indices.items():
        p = C.PROCESSED / "mrms_sofar" / f"sofar_{v}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        mx1 = np.fmax(z["h13_max"], z["h14_max"])
        tmean = np.nansum(np.stack([z["h13_mean"], z["h14_mean"]]), 0)
        tmax = np.nansum(np.stack([z["h13_max"], z["h14_max"]]), 0)
        fp = C.PROCESSED / "ffg" / f"ffg_{v}.npz"
        ffg1 = np.load(fp)["ffg1"].astype(np.float32) if fp.exists() else np.full(mx1.shape, np.nan, np.float32)
        nb = ndi.maximum_filter(np.nan_to_num(mx1), size=3)
        rows = d1[j]
        iy, ix = df.iy.values[rows], df.ix.values[rows]
        lg = lambda a: np.log1p(np.clip(np.nan_to_num(a), 0, None) / 25.4)
        out[rows] = np.column_stack([lg(mx1[iy, ix]), lg(tmean[iy, ix]), lg(tmax[iy, ix]),
                                     np.clip(np.nan_to_num(tmax[iy, ix] / ffg1[iy, ix]), 0, 5), lg(nb[iy, ix])])
    return out


def wpc16(valids):
    """{valid: WPC 16Z Day 1 category grid} from the local IEM archives."""
    from shapely import contains_xy, make_valid
    from shapely.geometry import shape
    import shapefile
    want, out = set(int(v) for v in valids), {}
    for y in sorted({v // 10000 for v in want}):
        p = C.RAW / f"wpc_ero_{y}.zip"
        z = zipfile.ZipFile(p)
        stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
        r = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")), shx=io.BytesIO(z.read(stem + ".shx")))
        for sr in r.iterShapeRecords():
            rec = sr.record
            v = int(rec["ISSUE"][:8])
            if rec["CYCLE"] != 16 or rec["DAY"] != 1 or v not in want or rec["THRESHOLD"] not in C.ERO_LEVELS:
                continue
            g = out.setdefault(v, np.zeros((grid.NY, grid.NX), np.uint8))
            inside = contains_xy(make_valid(shape(sr.shape.__geo_interface__)), grid.LON2D, grid.LAT2D)
            g[inside] = np.maximum(g[inside], C.ERO_LEVELS[rec["THRESHOLD"]])
    return out


def main():
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 49: trained Day 1 16Z update (VALIDATION.md section 49)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    cur = with_gconv(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)[0]
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)  # official labels, as the live v2.0
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    fit_v20.fit = lr_fit(1.0)
    V2 = fit_v20.v20_matrix(df)
    sfx0 = fit_v20.SFX
    fit_v20.SFX = "_u16"
    V16 = fit_v20.v20_matrix(df)
    fit_v20.SFX = sfx0
    OBS = obs_columns(df)
    d1 = (df.day == 1).to_numpy()
    lines.append(f"Day 1 rows {int(d1.sum())}; observed-so-far nonzero rows {int((OBS[d1, 0] > 0).sum())}; "
                 f"u16 HRRR inputs present {np.mean(V16[d1, fit_v20.NAMES.index('miss_hrrr')] == 0):.3f}")

    def v20_day1(X):
        fit_v12.rng = np.random.default_rng(0)
        p, *_ = fit_v20.preds(X, y, df, 1, True)
        return p
    rep = v20_day1(np.hstack([X12, V2]))
    m1 = d1 & np.isfinite(z["p_v20"])
    lines.append(f"reproduction check (v2.0 Day 1 refit vs cached): max |diff| {np.nanmax(np.abs(rep[m1] - z['p_v20'][m1])):.2e}")
    # 16Z-HRRR frame values for the map regime / G-conv on Day 1
    fr16 = fr.copy()
    rows1 = np.flatnonzero((fr16.day == 1).to_numpy())
    for init, j in fr16.iloc[rows1].groupby("init").indices.items():
        p = C.PROCESSED / "v20_inputs_u16" / f"{init}.npz"
        if not p.exists():
            continue
        f = np.load(p)
        rr = rows1[j]
        for c in HCOLS:
            if f"1_{c}" in f.files:
                fr16.loc[fr16.index[rr], c] = f[f"1_{c}"][fr16.iy.values[rr], fr16.ix.values[rr]]
    cands = {}
    specs = {"U-noobs": np.hstack([X12, V16]), "U": np.hstack([X12, V16, OBS])}
    if os.environ.get("UPDATE16_WITH_06") == "1":
        from scripts.update16_06 import matrix_06
        specs["U+06"] = np.hstack([matrix_06(df, X12), V16, OBS])
    for nm, X in specs.items():
        p1 = v20_day1(X)
        full = z["p_v20"].astype(float).copy()
        full[m1] = p1[m1]
        f2 = fr16.copy()
        f2["p_v20"] = full[f2.k.values]
        cand = with_gconv(f2, deployed(f2, full, yw), sev)[0]
        a = cur.copy()
        a[m1] = cand[m1]  # Days 2-3 identical to the current first guess
        cands[nm] = a
        lines.append(f"{nm}: Day 1 cells >= 15% {int((cur[m1] >= .15).sum())} -> {int((a[m1] >= .15).sum())}, >= 40% {int((cur[m1] >= .4).sum())} -> {int((a[m1] >= .4).sum())}")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    mm = m1 & np.isfinite(cur)
    prim, g3 = {}, {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        T0 = fit_v20.cat_table(cur, yy, df, mm)
        for k, a in cands.items():
            T1 = fit_v20.cat_table(a, yy, df, mm)
            lines.append(f"Day 1 fair BSS {tn:8s}: 00Z first guess {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
            if tn == "impact":
                prim[k] = bss(T1) > bss(T0)
    W16 = wpc16(np.unique(z["valid"][mm]))
    wm = np.zeros(len(df), bool); wa = np.full(len(df), np.nan)
    mid = np.array([0, .09, .25, .5, .75])
    for v, idx in pd.Series(np.flatnonzero(mm)).groupby(z["valid"][mm]).indices.items():
        if int(v) in W16:
            rows = np.flatnonzero(mm)[idx]
            wa[rows] = mid[W16[int(v)][z["iy"][rows], z["ix"][rows]]]
            wm[rows] = True
    for tn, yy in (("impact", imp), ("v2w", yw)):
        T0 = fit_v20.cat_table(np.where(wm, wa, 0), yy, df, mm & wm)
        lines.append(f"reported: Day 1 fair BSS {tn} on WPC 16Z days ({len(W16)}): WPC 16Z {bss(T0):.4f}; 00Z first guess "
                     f"{bss(fit_v20.cat_table(cur, yy, df, mm & wm)):.4f}; " + ", ".join(f"{k} {bss(fit_v20.cat_table(a, yy, df, mm & wm)):.4f}" for k, a in cands.items()))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    z1 = {k: (np.where(z["day"] == 1, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}  # gap45 scores day >= 4
    gap = {k: gap45(a, z1, {(v, 4): c for (v, d), c in W.items() if d == 1}, cell_cwa, tree, ids)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = {"current": C.PROCESSED / "early_detect_preds_s49_current.npz"}
    np.savez_compressed(paths["current"], **{**{q: z[q] for q in z.files}, "p_v20": cur})
    for k, a in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s49_{k.replace('+', 'p').replace('-', '_')}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

    def wcsi1(st):
        ws = wt = 0.0
        for lv in LEVELS:
            h, n, fa, nf = st.get(("FG", lv, 1), [0, 0, 0, 0])
            if n >= 10 and lv in WEIGHTS:
                ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod1 = lambda st: st[("FG", 0.40, 1)][0] / max(st[("FG", 0.40, 1)][1], 1)
    lines.append("Day 1 (v2w): weighted CSI " + ", ".join(f"{k} {wcsi1(res[k][1]):.4f}" for k in res) + "; 40% POD " +
                 ", ".join(f"{k} {pod1(res[k][1]):.3f}" for k in res))
    wsp = {k: west_summer_pod(a, z, U) for k, a in {"current": cur, **cands}.items()}  # Days 2-3 identical across candidates
    lines.append("WEST Jun-Sep 15%-level event POD (Days 1-3, only Day 1 differs): " + ", ".join(f"{k} {p_:.3f}" for k, (p_, n) in wsp.items()))
    verdict = {}
    for k in cands:
        r2 = wcsi1(res[k][1]) >= 1.00 * wcsi1(res["current"][1])
        r3 = pod1(res[k][1]) >= 0.97 * pod1(res["current"][1])
        r4 = gap[k] <= gap["current"] + 0.02
        r5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = prim[k] and r2 and r3 and r4 and r5
        lines.append(f"{k}: (1) impact BSS {prim[k]}; (2) CSI {r2}; (3) 40% POD {r3}; (4) office gap {r4}; (5) West summer {r5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if "U+06" not in cands:
        lines.append("\n(U+06 not yet included: preliminary, no verdict until the 06Z history is complete)")
    elif passing:
        Ti = {k: bss(fit_v20.cat_table(cands[k], imp, df, mm)) for k in passing}
        top = max(Ti.values())
        best = min([k for k in passing if top - Ti[k] < 0.0005], key=["U-noobs", "U", "U+06"].index)
        lines.append(f"\nVERDICT: {best} passes (section 49); live change only with the user's OK")
    else:
        lines.append("\nVERDICT: no candidate passes; the informal update stays informal (section 49)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
