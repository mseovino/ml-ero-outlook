"""Section 44: Days 4-5 cool-season West map (W) and doctrine gate (G) on the v1.2 first-guess base (rules:
VALIDATION.md section 44 + the standing standard). Peak 6-h QPF fields are member means in inches (v1.4 inputs), so
the doctrine's 25.4 mm is 1.0 here.
    V2A_TAG=2run python -m scripts.d45_fixes   -> output/d45_fixes.txt, models/d45_fixes.json (full-data W maps)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import json

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "d45_fixes.txt"
MODEL = C.MODELS / "d45_fixes.json"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
THR = [0.05, 0.15, 0.40, 0.70]


def frame45(z):
    from scripts.fit_v12r import group_of
    df = pd.DataFrame({k: z[k] for k in ("init", "day", "valid", "iy", "ix", "p_v12")})
    df["k"] = np.arange(len(df))
    df = df[(df.day >= 4) & np.isfinite(df.p_v12)].reset_index(drop=True)
    A = {k: np.full(len(df), np.nan, np.float32) for k in ("cape_max", "ag_peak6", "gf_peak6")}
    for init, idx in df.groupby("init").indices.items():
        p = C.PROCESSED / "d45_inputs" / f"{init}.npz"
        if not p.exists():
            continue
        f = np.load(p)
        for day, j in df.iloc[idx].groupby("day").indices.items():
            rows = idx[j]
            for k in A:
                A[k][rows] = f[f"{int(day)}_{k}"][df.iy.values[rows], df.ix.values[rows]]
    for k, v in A.items():
        df[k] = v
    df["region"] = group_of(grid.LAT2D, grid.LON2D)[df.iy, df.ix]
    df["month"] = (df.valid // 100) % 100
    return df


def gap45(arr, z, W, cell_cwa, tree, ids):
    """Office-scale calibration gap Days 4-5 (sum over MRGL/SLGT/MDT of |our CWA LSR rate - WPC's|) and the rates."""
    import datetime as dt
    from shapely import points
    from scripts.office_scale import lsr_points
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix")})
    df["p"] = arr
    cnt = {(prod, c): [0, 0] for prod in ("ours", "wpc") for c in (1, 2, 3)}
    cw = sorted(set(cell_cwa.flat) - {""})
    masks = {c: cell_cwa == c for c in cw}
    pos = np.flatnonzero((df.day >= 4).to_numpy())  # .indices are positions in the filtered frame
    for (v, d), j in df.iloc[pos].groupby(["valid", "day"]).indices.items():
        idx = pos[j]
        if (int(v), int(d)) not in W:
            continue
        vd = dt.datetime.strptime(str(v), "%Y%m%d").date()
        fl, ff = lsr_points(vd, "LSRREG"), lsr_points(vd, "LSRFLASH")
        if fl is None or ff is None:
            continue
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[df.iy.values[idx], df.ix.values[idx]] = np.nan_to_num(df.p.values[idx])
        ours = np.searchsorted(THR, g, side="right")
        wpc = W[(int(v), int(d))]
        lsr = set()
        for pts in (fl, ff):
            if len(pts):
                h = tree.query(points(pts[:, 0], pts[:, 1]), predicate="within")
                lsr.update(ids[k] for k in h[1])
        for c in cw:
            m = masks[c]
            for prod, grd in (("ours", ours), ("wpc", wpc)):
                cat = int(min(grd[m].max(), 3))
                if cat >= 1:
                    cnt[(prod, cat)][0] += 1
                    cnt[(prod, cat)][1] += c in lsr
    rate = {k: v[1] / max(v[0], 1) for k, v in cnt.items()}
    return sum(abs(rate[("ours", c)] - rate[("wpc", c)]) for c in (1, 2, 3)), rate, cnt


def west_summer_pod45(arr, z, U):
    from scipy import ndimage as ndi
    from scripts.early_detect import components, near
    from scripts.fit_v12r import group_of
    from scripts.report_data import PP_SIGMA
    L = grid.land_mask()
    norm = ndi.gaussian_filter(L.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix")})
    hits = n = 0
    cache = {}
    pos = np.flatnonzero((df.day >= 4).to_numpy())  # .indices are positions in the filtered frame
    for (v, d), j in df.iloc[pos].groupby(["valid", "day"]).indices.items():
        idx = pos[j]
        if (int(v) // 100) % 100 not in (6, 7, 8, 9) or int(v) not in U:
            continue
        if v not in cache:
            pp = ndi.gaussian_filter(np.where(L, U[int(v)].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
            cache[v] = [e for e in components(pp >= 0.15) if (GRP[e] == "WEST").mean() > 0.5]
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[df.iy.values[idx], df.ix.values[idx]] = np.nan_to_num(arr[idx])
        for e in cache[v]:
            n += 1
            hits += bool(((g >= 0.15) & near(e)).any())
    return hits / max(n, 1), n


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 44: Days 4-5 cool-season West map (W) and doctrine gate (G) on v1.2 (VALIDATION.md section 44)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    base = z["p_v12"].astype(float).copy()
    p = fr.p_v12.to_numpy(float)
    lon = grid.LON2D[fr.iy, fr.ix]
    # W: LOMO maps, WEST Oct-May, p >= 5%, CAPE < 500
    W_ = p.copy()
    maps = {}
    for day in (4, 5):
        dm = (fr.day == day).to_numpy() & (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & (p >= 0.05) & (fr.cape_max.to_numpy() < 500)
        mo = (fr.valid // 100).to_numpy()
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a, b = fit_map(p[tr], fr.label.values[tr], fr.valid.values[tr])
            W_[te] = apply_map(p[te], a, b, True)
        maps[str(day)] = list(fit_map(p[idx], fr.label.values[idx], fr.valid.values[idx]))
        lines.append(f"W Day {day}: regime cells {len(idx)}, obs v2w {fr.label.values[idx].mean():.3f}, v1.2 {p[idx].mean():.3f}, "
                     f"corrected (LOMO) {W_[idx].mean():.3f}; full-data map {maps[str(day)][0]:+.2f},{maps[str(day)][1]:.2f}")

    def gate(q):
        q = q.copy()
        rate = np.fmax(fr.ag_peak6.to_numpy(float), fr.gf_peak6.to_numpy(float))
        pac = (fr.region == "WEST").to_numpy() & (lon < -117)
        with np.errstate(invalid="ignore"):
            m = (q >= 0.15) & (fr.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
        q[m] = 0.14
        return q, m
    G_, gm = gate(p)
    WG_, wgm = gate(W_)
    lines.append(f"G: gated rows {int(gm.sum())} ({gm.sum() / max((p >= .15).sum(), 1):.1%} of >= 15% rows); W+G gated {int(wgm.sum())}")
    cands = {}
    for nm, q in (("W", W_), ("G", G_), ("W+G", WG_)):
        a = base.copy(); a[fr.k.values] = q; cands[nm] = a
    # impact labels for Days 4-5 rows
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    r = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(r["dates"].tolist(), r["obs"].astype(bool)))
    imp = np.zeros(len(yo))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            rows = fr.k.values[idx]
            imp[rows] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base)
    res_bss = {}
    for tn, y in (("impact", imp), ("v2w", yw), ("official", yo)):
        T0 = fit_v20.cat_table(base, y, df, m45)
        for k, a in cands.items():
            T1 = fit_v20.cat_table(a, y, df, m45)
            pw = p_worse(T1, T0)
            res_bss[(tn, k)] = (bss(T0), bss(T1), pw)
            lines.append(f"fair BSS Days 4-5 {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
    # office-scale gap
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    Wd = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gaps = {}
    for k, a in {"current": base, **cands}.items():
        gaps[k], rate, cnt = gap45(a, z, Wd, cell_cwa, tree, ids)
        lines.append(f"office-scale gap Days 4-5 {k:8s}: {gaps[k]:.3f}; our LSR rate MRGL/SLGT/MDT " +
                     " / ".join(f"{rate[('ours', c)]:.0%} (n={cnt[('ours', c)][0]})" for c in (1, 2, 3)) +
                     "; WPC " + " / ".join(f"{rate[('wpc', c)]:.0%}" for c in (1, 2, 3)))
    # event scores Days 4-5
    paths = {"current": C.PROCESSED / "early_detect_preds_s44_current.npz"}
    np.savez_compressed(paths["current"], **{**{q: z[q] for q in z.files}, "p_v12": base})
    for k, a in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s44_{k.replace('+', 'p')}.npz"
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
        lines.append(f"Days 4-5 (v2w): weighted CSI {k} {wcsi45(res[k][1]):.4f}; 15% POD {pod15(res[k][1]):.3f}")
    wsp = {k: west_summer_pod45(a, z, U) for k, a in {"current": base, **cands}.items()}
    lines.append("WEST Jun-Sep 15% event POD Days 4-5: " + ", ".join(f"{k} {p_:.3f} (n={n})" for k, (p_, n) in wsp.items()))
    verdict = {}
    for k in cands:
        prim = res_bss[("impact", k)][1] >= res_bss[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res[k][1]) >= 0.97 * pod15(res["current"][1])
        g2 = wcsi45(res[k][1]) >= 0.97 * wcsi45(res["current"][1]) and res_bss[("official", k)][1] >= res_bss[("official", k)][0] - 0.005
        g3 = not (res_bss[("impact", k)][1] < res_bss[("impact", k)][0] - 0.001 and res_bss[("impact", k)][2] >= 0.8)
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = prim and g1 and g2 and g3 and g5
        lines.append(f"{k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G4 n/a; G5 {g5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if passing:
        imp_b = {k: res_bss[("impact", k)][1] for k in passing}
        best = max(passing, key=lambda k: imp_b[k])
        order = {"G": 0, "W": 1, "W+G": 2}
        tied = [k for k in passing if imp_b[best] - imp_b[k] < 0.0005]
        best = min(tied, key=lambda k: order[k])
        lines.append(f"\nVERDICT: adopt {best} for Days 4-5 (section 44)")
        if os.environ.get("D45_WRITE_MODEL") == "1":  # reruns must not touch the deployed config
            MODEL.write_text(json.dumps({"candidate": best, "w_maps": maps, "cool_months": list(COOL), "g_cape": 50,
                                         "g_peak6_in": 1.0, "live": False}, indent=1))
    else:
        lines.append("\nVERDICT: not adopted; nothing changes (section 44)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
