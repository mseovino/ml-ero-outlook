"""Section 65: ECMWF ENS (12Z-lagged EPS) at Days 4-5 (rules: VALIDATION.md section 65).

Reproduction check (v1.2 refit == cached v1.2, Days 4-5), then E (v1.2 design + EPS block) and E-cal (v1.2 design +
long-history p_eps), each with the deployed Day 4-5 fixes (W refitted LOMO, G), against the deployed Days 4-5.
    V2A_TAG=2run python -m scripts.eps65   -> output/eps65.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ero import aiens, config as C, grid
from ero.stack import logit

REPORT = C.OUTPUT / "eps65.txt"
TH = (20, 25, 50, 100)
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
P_START, P_END = 20230118, 20250701
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


_EPS = {}


def eps_grids(init):
    """{day: (8, NY, NX) logits of EPS P(>=20/25/50/100 mm) and their 5x5 maxima} for Days 4-5, or None."""
    if init in _EPS:
        return _EPS[init]
    p = aiens.AI_DIR / f"ifsens_ep12_{init}00.npz"
    out = None
    if p.exists():
        with np.load(p) as z:
            th = list(z["thresholds_mm"])
            out = {}
            for day in (4, 5):
                g = [z["prob"][th.index(t), day - 1].astype(np.float32) / 100 for t in TH]
                g += [ndi.maximum_filter(x, size=5, mode="nearest") for x in g[:4]]
                out[day] = np.stack([logit(x) for x in g])
    _EPS[init] = out
    return out


def eps_block(init, day, iy, ix):
    """(n, 9): 8 EPS logits + eps_missing for rows of one (init, day)."""
    g = eps_grids(int(init))
    if g is None:
        return np.column_stack([np.zeros((len(iy), 8)), np.ones(len(iy))])
    return np.column_stack([g[int(day)][:, iy, ix].T, np.zeros(len(iy))])


def eps_matrix(df):
    X = np.zeros((len(df), 9))
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        if day >= 4:
            X[idx] = eps_block(init, day, df.iy.values[idx], df.ix.values[idx])
    return X


def side_design(df, A):
    """p_eps design: EPS block, lead day, region x season indicators, PW anomaly and its cool / cool-WEST interactions."""
    from scripts.fit_v12r import group_of
    from scripts.gar58 import row_anom
    E = eps_matrix(df)
    reg = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    cool = np.isin((df.valid.values // 100) % 100, COOL)
    pwa = row_anom(A, df.init.values, df.day.values, df.iy.values, df.ix.values)
    pmiss = ~np.isfinite(pwa)
    pwa = np.nan_to_num(pwa)
    ind = [((reg == r) & (cool == c)).astype(float) for r in REGS for c in (True, False)][1:]
    wc = (reg == "WEST") & cool
    return np.column_stack([E, (df.day.values == 5).astype(float), *ind, pwa, pwa * cool, pwa * wc, pmiss.astype(float)])


def fit_side(X, y, seed=0):
    rng = np.random.default_rng(seed)
    keep = (y == 1) | (rng.random(len(y)) < 0.25)
    w = np.where(y[keep] == 1, 1.0, 4.0)
    sc = StandardScaler().fit(X[keep])
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[keep]), y[keep], sample_weight=w)
    return lambda Z: lr.predict_proba(sc.transform(Z))[:, 1]


def bs_skill(p, y, clim):
    return 1 - np.mean((p - y) ** 2) / np.mean((clim - y) ** 2)


def long_history(A):
    """Rows for p_eps (Days 4-5, inits 2023-01-18 .. 2025-07-01, official labels) + the descriptive comparison."""
    cols = ["init", "valid", "day", "iy", "ix", "label"]
    d = ds.dataset(C.PROCESSED / "dataset_d15m.parquet").to_table(
        columns=cols, filter=ds.field("day").isin([4, 5]) & (ds.field("init") >= P_START) & (ds.field("init") <= P_END)
    ).to_pandas()
    d = d[[aiens.AI_DIR.joinpath(f"ifsens_ep12_{i}00.npz").exists() for i in d.init.values]].reset_index(drop=True)
    X = side_design(d, A)
    y = d.label.to_numpy().astype(int)
    log(f"p_eps fit rows {len(d):,} (inits {d.init.min()} .. {d.init.max()}, {d.init.nunique()} inits), event rate {y.mean():.4f}")
    model = fit_side(X, y)
    # descriptive: leave-one-quarter-out p_eps vs the GEFS-only Days 4-5 OOF (section 64), official and FFW truth
    q = (d.valid.values // 100 % 100 - 1) // 3 + 4 * (d.valid.values // 10000)
    lq = np.zeros(len(d))
    for qq in np.unique(q):
        tr, te = q != qq, q == qq
        lq[te] = fit_side(X[tr], y[tr])(X[te])
    o = pd.read_parquet(C.PROCESSED / "oof45_s64.parquet", columns=["init", "day", "iy", "ix", "prob"])
    m = d.merge(o, on=["init", "day", "iy", "ix"], how="left")
    g = m.prob.to_numpy()
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    ffw = np.full(len(d), np.nan)
    for v, idx in d.groupby("valid").indices.items():
        if int(v) in F:
            ffw[idx] = F[int(v)][d.iy.values[idx], d.ix.values[idx]]
    from scripts.fit_v12r import group_of
    reg = group_of(grid.LATS[d.iy.values], grid.LONS[d.ix.values])
    cool = np.isin((d.valid.values // 100) % 100, COOL)
    ok = np.isfinite(g) & np.isfinite(ffw)
    for nm, mm in (("all", ok), ("WEST cool", ok & (reg == "WEST") & cool), ("WEST warm", ok & (reg == "WEST") & ~cool),
                   ("SE cool", ok & (reg == "SE") & cool), ("PLAINS warm", ok & (reg == "PLAINS") & ~cool)):
        row = []
        for tn, yy in (("official", y.astype(float)), ("FFW", ffw)):
            # recalibrate each probability to the truth by leave-one-quarter-out logistic on its logit (fair comparison)
            res = []
            for p_ in (g, lq):
                cal = np.zeros(mm.sum())
                xq, yq, qv = logit(p_[mm])[:, None], yy[mm], q[mm]
                for qq in np.unique(qv):
                    tr, te = qv != qq, qv == qq
                    if yq[tr].sum() < 5:
                        cal[te] = yq[tr].mean()
                        continue
                    cal[te] = LogisticRegression(C=1e4).fit(xq[tr], yq[tr]).predict_proba(xq[te])[:, 1]
                res.append(bs_skill(cal, yq, np.full(len(yq), yq.mean())))
            row.append(f"{tn}: GEFS-only {res[0]:.4f} vs p_eps {res[1]:.4f}")
        log(f"   long history {nm:11s} (n={int(mm.sum()):,}): " + "; ".join(row))
    return model


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20
    from scripts.d45_base import wg
    from scripts.d45_fixes import frame45, gap45, west_summer_pod45
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.gar58 import pw_anomaly
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 65: ECMWF ENS (12Z-lagged EPS) at Days 4-5 (VALIDATION.md section 65).")
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    Aon, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, Aon])

    def refit(X):
        fit_v20.fit = lr_fit(1.0)
        p = np.full(len(df), np.nan)
        for day in (4, 5):
            fit_v12.rng = np.random.default_rng(0)
            pp, _, _, _ = fit_v20.preds(X, yo, df, day, False)
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        return p
    m45 = (df.day >= 4).to_numpy() & np.isfinite(z["p_v12"])
    rep = refit(X12)
    diff = float(np.nanmax(np.abs(rep[m45] - z["p_v12"][m45])))
    log(f"reproduction check (v1.2 refit vs cached, Days 4-5): max |diff| {diff:.2e}")
    if not diff < 1e-6:
        log("VERDICT: stopped - the v1.2 refit does not reproduce the cached Days 4-5 (section 65)")
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    E = eps_matrix(df)
    miss = E[m45, 8].mean()
    log(f"EPS block on Days 4-5 sample rows: missing share {miss:.3%} ({df[m45 & (E[:, 8] == 1)].init.nunique()} inits)")
    inits = sorted(set(int(i) for i in np.unique(z["init"])) | set(range(0)))
    A = pw_anomaly(sorted(set(inits)))
    import datetime as dt
    d0 = dt.date(2023, 1, 18)
    A.update(pw_anomaly([int((d0 + dt.timedelta(days=k)).strftime("%Y%m%d")) for k in range((dt.date(2025, 7, 1) - d0).days + 1)]))
    side = long_history(A)
    pe = side(side_design(df, A))
    pe_g = np.full(len(df), np.nan)
    pe_g[m45] = pe[m45]
    # logit(p_eps) and its 5x5 maximum (per init/day grid)
    Xe = np.zeros((len(df), 2))
    for (init, day), idx in df[m45].groupby(["init", "day"]).indices.items():
        rows = np.flatnonzero(m45)[idx]
        gg = np.zeros((grid.NY, grid.NX), np.float32)
        gg[df.iy.values[rows], df.ix.values[rows]] = pe[rows]
        nm = ndi.maximum_filter(gg, size=5, mode="nearest")
        Xe[rows] = np.column_stack([logit(pe[rows]), logit(nm[df.iy.values[rows], df.ix.values[rows]])])
    raw = {"E": refit(np.hstack([X12, E])), "E-cal": refit(np.hstack([X12, Xe]))}
    log("candidates fitted")
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    base = z["p_v12"].astype(float)
    cur = base.copy(); cur[fr.k.values] = wg(fr, fr.p_v12.to_numpy(float))
    arrays = {"current": cur}
    for k, r in raw.items():
        a = base.copy()
        a[fr.k.values] = wg(fr, np.where(np.isfinite(r[fr.k.values]), r[fr.k.values], fr.p_v12.to_numpy(float)))
        arrays[k] = a
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    rr = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr["dates"].tolist(), rr["obs"].astype(bool)))
    imp = np.zeros(len(yo))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[fr.k.values[idx]] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    sc = {}
    for tn, y in (("impact", imp), ("v2w", yw), ("official", yo)):
        T0 = fit_v20.cat_table(cur, y, df, m45)
        for k in raw:
            T1 = fit_v20.cat_table(arrays[k], y, df, m45)
            sc[(tn, k)] = (bss(T0), bss(T1), p_worse(T1, T0))
            log(f"fair BSS Days 4-5 {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {sc[(tn, k)][2]:.0%})")
    month = (df.valid // 100 % 100).to_numpy()
    seas = {"cool": m45 & np.isin(month, COOL), "warm": m45 & ~np.isin(month, COOL),
            "held-back Jul-Oct 2026": m45 & (df.init >= fit_v12.HOLD_START).to_numpy()}
    g67 = {k: True for k in raw}
    for sn, mm in seas.items():
        T0 = fit_v20.cat_table(cur, imp, df, mm)
        row = []
        for k in raw:
            T1 = fit_v20.cat_table(arrays[k], imp, df, mm)
            pw = p_worse(T1, T0)
            row.append(f"{k} {bss(T1):.4f} (P(worse) {pw:.0%})")
            if bss(T1) < bss(T0) - 0.001 and pw >= 0.8:
                g67[k] = False
        log(f"impact fair BSS Days 4-5 {sn}: current {bss(T0):.4f} -> " + ", ".join(row))
    from scripts.fit_v12r import group_of
    grp = np.full(len(df), "", object)
    grp[m45] = group_of(grid.LATS[df.iy.values[m45]], grid.LONS[df.ix.values[m45]])
    for g in REGS:
        for sn in ("cool", "warm"):
            mm = seas[sn] & (grp == g)
            if imp[mm].sum() < 30:
                continue
            T0 = fit_v20.cat_table(cur, imp, df, mm)
            log(f"   {g:7s} {sn}: current {bss(T0):+.4f} -> " + ", ".join(
                f"{k} {bss(fit_v20.cat_table(arrays[k], imp, df, mm)):+.4f} ({p_worse(fit_v20.cat_table(arrays[k], imp, df, mm), T0):.0%})" for k in raw))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    Wd = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gaps = {}
    for k, a in arrays.items():
        gaps[k], rate, cnt = gap45(a, z, Wd, cell_cwa, tree, ids)
        log(f"office-scale Days 4-5 {k:8s}: gap {gaps[k]:.3f}; our CWA LSR rate MRGL/SLGT/MDT " +
            " / ".join(f"{rate[('ours', c)]:.0%} (n={cnt[('ours', c)][0]})" for c in (1, 2, 3)) +
            "; WPC " + " / ".join(f"{rate[('wpc', c)]:.0%}" for c in (1, 2, 3)))
    paths = {}
    for k, a in arrays.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s65_{k}.npz"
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
        log(f"Days 4-5 (v2w): {k:8s} weighted CSI {wcsi45(res[k][1]):.4f}; 15% POD {pod15(res[k][1]):.3f}")
    wsp = {k: west_summer_pod45(a, z, U) for k, a in arrays.items()}
    log("WEST Jun-Sep 15% event POD Days 4-5: " + ", ".join(f"{k} {p_:.3f} (n={n})" for k, (p_, n) in wsp.items()))
    kk = fr.k.values
    for k, a in arrays.items():
        log(f"SLGT+ cell-days Days 4-5 {k}: {int((a[kk] >= 0.15).sum())}; WEST cool SLGT+ impact hit "
            f"{imp[kk][(a[kk] >= 0.15) & (fr.region == 'WEST').to_numpy() & fr.month.isin(COOL).to_numpy()].mean():.3f}")
    verdict = {}
    for k in raw:
        prim = sc[("impact", k)][1] >= sc[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res[k][1]) >= 0.97 * pod15(res["current"][1])
        g2 = wcsi45(res[k][1]) >= 0.97 * wcsi45(res["current"][1]) and sc[("official", k)][1] >= sc[("official", k)][0] - 0.005
        g3 = not (sc[("impact", k)][1] < sc[("impact", k)][0] - 0.001 and sc[("impact", k)][2] >= 0.8)
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = prim and g1 and g2 and g3 and g5 and g67[k]
        log(f"{k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G5 {g5}; G6+G7 {g67[k]} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in raw if verdict[k]]
    if passing:
        best = max(passing, key=lambda k: sc[("impact", k)][1])
        if "E" in passing and sc[("impact", best)][1] - sc[("impact", "E")][1] < 0.0005:
            best = "E"
        log(f"VERDICT: {best} passes (section 65) - double checks next, then the user's OK")
    else:
        log("VERDICT: not adopted; nothing changes (section 65)")
    np.savez_compressed(C.PROCESSED / "eps65_raw.npz", **{k.replace("-", "_"): v for k, v in raw.items()}, p_eps=pe_g)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
