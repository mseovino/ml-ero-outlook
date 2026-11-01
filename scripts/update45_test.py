"""Daytime-update test, Days 4-5 (forecaster's request 2026-11-01; rules fixed here and committed before any result).

Current = the deployed Days 4-5 base E2 (section 66: v1.2 design + the previous day's 12Z EPS block, refit with the
same folds as scripts/dc66.py), then W (WEST Oct-May maps, LOMO) and G. Candidate T45 (start ~16:50Z; the 12Z AIFS
Single of T2 is not a Days 4-5 input, so T1 = T2 here): the same E2 design refit on the update-time inputs -
12Z D GEFS (v1.0 d15 base, gefs_agree, extended CAPE max, member peak 6-h), 06Z D AIFS ENS ep, the 00Z D AIGEFS (the
06Z history stops at f90; 12Z arrives 19:17Z), and the 00Z D EPS (12 h newer than the 12Z D-1 run the nightly uses)
(scripts/update20_inputs.py d45). Not refreshed: ptype add-ons. Compared on the same rows (inits with all inputs).
Pass (section 50 criteria, Days 4-5) vs the current: (1) impact-truth fair BSS (FFW + UFVS reports, as section 66)
improves; (2) weighted event CSI (v2w) >= 1.00x; (3) 15%-level event POD >= 0.97x; (4) office-scale gap not worse by
> 0.02 on each day; (5) WEST Jun-Sep 15%-level event POD (Days 4-5) >= 0.95x. A pass is a candidate for live with the
user's OK. Reported: v2w fair BSS, cell counts, WPC 20Z Days 4-5 where available.
    V2A_TAG=2run python -m scripts.update45_test   -> output/update45_test.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
from scipy import ndimage as ndi

from ero import aiens, config as C, grid, stack
from ero.stack import logit

REPORT = C.OUTPUT / "update45_test.txt"
U45 = C.PROCESSED / "update45"


def eps00_rows(df):
    """eps_rows with the 00Z D EPS file in place of the 12Z D-1 one (same layout, same ERO day windows)."""
    from scripts.eps66 import NMAX, TH
    X = np.zeros((len(df), 11))
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        if day < 4:
            continue
        p = aiens.AI_DIR / f"ifsens_ep_{int(init)}00.npz"
        if not p.exists():
            X[idx, 10] = 1
            continue
        with np.load(p) as z:
            th = list(z["thresholds_mm"])
            g = [z["prob"][th.index(t), int(day) - 1].astype(np.float32) for t in TH]
        g += [ndi.maximum_filter(g[TH.index(t)], size=5, mode="nearest") for t in NMAX]
        v = np.stack(g)[:, df.iy.values[idx], df.ix.values[idx]].T
        X[idx, :10] = logit(v / 100)
    return X


def x12_rows45(df, Xc):
    X = Xc.copy()
    have = np.zeros(len(df), bool)
    for init, idx in df.groupby("init").indices.items():
        p = U45 / f"{init}.npz"
        if not p.exists():
            continue
        u = np.load(p)
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            day = int(day)
            if day < 4 or f"{day}_base" not in u.files:
                continue
            g = {k: u[f"{day}_{k}"].astype(np.float32) for k in stack.V12_BASE}
            g.update({k: u[f"{day}_{k}"] for k in ("aifsens_missing", "aigefs_missing")})
            g["gefs_missing"] = np.full((grid.NY, grid.NX), float(np.isnan(g["gefs_agree"]).all()), np.float32)
            for k in stack.V12_BASE:
                g[k + "_nmax"] = np.where(np.isnan(g[k]), np.nan, ndi.maximum_filter(np.nan_to_num(g[k], nan=-1), size=5, mode="nearest"))
            rows = idx[j]
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            X[rows] = stack.v12_design(np.nan_to_num(u[f"{day}_base"][iy, ix]), {k: g[k][iy, ix] for k in stack.V12_FEATS if k != "base"})
            have[rows] = True
    return X, have


def main():
    from scripts import fit_v12, fit_v20
    from scripts.d45_base import wg
    from scripts.d45_fixes import frame45, gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    L = ["Daytime-update test, Days 4-5 (scripts/update45_test.py; rules in its header)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    Aon, _, _ = addon_matrix(df)

    def refit(X):
        fit_v20.fit = lr_fit(1.0)
        p = np.full(len(df), np.nan)
        for day in (4, 5):
            fit_v12.rng = np.random.default_rng(0)
            pp, _, _, _ = fit_v20.preds(X, yo, df, day, False)
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        return p
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    kk = fr.k.values
    base = z["p_v12"].astype(float)

    def final(r, f):
        a = base.copy()
        a[kk] = wg(f, np.where(np.isfinite(r[kk]), r[kk], f.p_v12.to_numpy(float)))
        return a
    cur = final(refit(np.hstack([Xc, Aon, eps_rows(df, True)])), fr)
    ref = np.load(C.PROCESSED / "early_detect_preds_s66_E2.npz")["p_v12"]
    m45all = (df.day >= 4).to_numpy() & np.isfinite(z["p_v12"])
    L.append(f"current (E2 rebuild) vs section 66 file: max |diff| {np.nanmax(np.abs(cur[m45all] - ref[m45all])):.2e}")
    X12, have = x12_rows45(df, Xc)
    E00 = eps00_rows(df)
    have &= E00[:, 10] == 0
    m45 = m45all & have
    L.append(f"rows: Days 4-5 with update-time inputs {int(m45.sum())} of {int(m45all.sum())}")
    f2 = fr.copy()
    for init, idx in f2.groupby("init").indices.items():
        p = U45 / f"{init}.npz"
        if not p.exists():
            continue
        u = np.load(p)
        for day, j in f2.iloc[idx].groupby("day").indices.items():
            rr = idx[j]
            for k in ("cape_max", "ag_peak6", "gf_peak6"):
                if f"{int(day)}_{k}" in u.files:
                    f2.iloc[rr, f2.columns.get_loc(k)] = u[f"{int(day)}_{k}"][f2.iy.values[rr], f2.ix.values[rr]]
    r = refit(np.hstack([X12, Aon, E00]))
    cand = final(r, f2)
    a = cur.copy()
    a[m45] = cand[m45]
    L.append(f"T45: cells >= 15% {int((cur[m45] >= .15).sum())} -> {int((a[m45] >= .15).sum())}, >= 40% "
             f"{int((cur[m45] >= .4).sum())} -> {int((a[m45] >= .4).sum())}")
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp = np.zeros(len(yo))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[kk[idx]] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    tabs = {}
    for tn, yy in (("impact", imp), ("v2w", yw)):
        T0, T1 = fit_v20.cat_table(cur, yy, df, m45), fit_v20.cat_table(a, yy, df, m45)
        tabs[tn] = (bss(T0), bss(T1))
        L.append(f"T45 fair BSS {tn:6s}: current {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gap = {}
    for nm, arr in (("current", cur), ("T45", a)):
        for day in (4, 5):
            zd = {q: (np.where((z["day"] == day) & m45, 4, 0) if q == "day" else z[q]) for q in ("day", "valid", "iy", "ix")}
            gap[(nm, day)] = gap45(arr, zd, {(v, 4): c for (v, d), c in W.items() if d == day}, cell_cwa, tree, ids)[0]
    L.append("office-scale gap: " + ", ".join(f"{k} D{d} {v:.3f}" for (k, d), v in gap.items()))
    paths = {}
    for nm, arr in (("current", cur), ("T45", a)):
        q = z["p_v12"].astype(float).copy()
        q[m45] = arr[m45]
        q[(z["day"] >= 4) & ~m45] = np.nan  # score the same rows
        paths[nm] = C.PROCESSED / f"early_detect_preds_u45_{nm}.npz"
        np.savez_compressed(paths[nm], **{**{k: z[k] for k in z.files}, "p_v12": q})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

    def pooled(st):
        out = {}
        for lv in LEVELS:
            s = np.zeros(4)
            for d in (4, 5):
                s += np.array(st.get(("FG", lv, d), [0, 0, 0, 0]), float)
            out[lv] = s
        return out

    def wcsi(st):
        P, ws, wt = pooled(st), 0.0, 0.0
        for lv in LEVELS:
            h, n, fa, _ = P[lv]
            if n >= 10 and lv in WEIGHTS:
                ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod15 = lambda st: pooled(st)[0.15][0] / max(pooled(st)[0.15][1], 1)
    zz = {k: z[k] for k in ("day", "valid", "iy", "ix")}
    zz["day"] = np.where(m45, np.where(z["day"] == 4, 2, 3), 9)  # west_summer_pod scores days <= 3: Days 4-5 rows only
    wsp = {nm: west_summer_pod(arr, zz, U)[0] for nm, arr in (("current", cur), ("T45", a))}
    c0, c1 = wcsi(res["current"][1]), wcsi(res["T45"][1])
    q0, q1 = pod15(res["current"][1]), pod15(res["T45"][1])
    r1 = tabs["impact"][1] > tabs["impact"][0]
    r2, r3 = c1 >= 1.00 * c0, q1 >= 0.97 * q0
    r4 = all(gap[("T45", d)] <= gap[("current", d)] + 0.02 for d in (4, 5))
    r5 = wsp["T45"] >= 0.95 * wsp["current"]
    L.append(f"weighted CSI {c0:.4f} -> {c1:.4f}; 15% POD {q0:.3f} -> {q1:.3f}; WEST Jun-Sep POD {wsp['current']:.3f} -> {wsp['T45']:.3f}")
    L.append(f"(1) impact BSS {r1}; (2) CSI {r2}; (3) 15% POD {r3}; (4) office gap {r4}; (5) West summer {r5} -> "
             f"{'PASS' if r1 and r2 and r3 and r4 and r5 else 'FAIL'}")
    L.append("A pass is a candidate for live only with the user's OK.")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
