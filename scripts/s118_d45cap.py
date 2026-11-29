"""Section 118: Days 4-5 G cap exemption for extreme relative QPF (R50 / R75). Cloned from scripts/eps66.py (rules: section 66 judge + 118 extras).
    V2A_TAG=2run python -m scripts.s118_d45cap   -> output/s118_d45cap.txt
"""

import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression

from ero import aiens, config as C, grid
from ero.stack import logit

REPORT = C.OUTPUT / "s118_d45cap.txt"
TH = (1, 5, 10, 20, 25, 50, 100)
NMAX = (10, 25, 50)
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
P_START, P_END = 20230118, 20250701
PARAMS = dict(objective="binary", num_leaves=31, min_data_in_leaf=2000, learning_rate=0.05, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, deterministic=True, num_threads=8)
ROUNDS = 400
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


_EPS = {}


def eps_pct(init):
    """{day: (10, NY, NX) percent: P(>=1..100 mm) and 5x5 maxima of P(>=10/25/50)} for Days 4-5, or None."""
    if init in _EPS:
        return _EPS[init]
    p = aiens.AI_DIR / f"ifsens_ep12_{init}00.npz"
    out = None
    if p.exists():
        with np.load(p) as z:
            th = list(z["thresholds_mm"])
            out = {}
            for day in (4, 5):
                g = [z["prob"][th.index(t), day - 1].astype(np.float32) for t in TH]
                g += [ndi.maximum_filter(g[TH.index(t)], size=5, mode="nearest") for t in NMAX]
                out[day] = np.stack(g)
    _EPS[init] = out
    return out


def eps_rows(df, as_logit):
    """(n, 11) EPS values (logits or percent) + eps_missing for Days 4-5 rows (other rows zero)."""
    X = np.zeros((len(df), 11))
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        if day < 4:
            continue
        g = eps_pct(int(init))
        if g is None:
            X[idx, 10] = 1
            continue
        v = g[int(day)][:, df.iy.values[idx], df.ix.values[idx]].T
        X[idx, :10] = logit(v / 100) if as_logit else v
    return X


def static_elev():
    d = ds.dataset(C.PROCESSED / "dataset_d15m.parquet").to_table(
        columns=["iy", "ix", "elev"], filter=(ds.field("day") == 1) & (ds.field("init") >= 20230101) & (ds.field("init") <= 20231231)).to_pandas()
    e = np.full((grid.NY, grid.NX), np.nan, np.float32)
    m = d.groupby(["iy", "ix"]).elev.mean()
    e[m.index.get_level_values(0), m.index.get_level_values(1)] = m.values
    return e


def tree_design(df, A, elev):
    from scripts.gar58 import row_anom
    E = eps_rows(df, False)
    pwa = row_anom(A, df.init.values, df.day.values, df.iy.values, df.ix.values)
    vd = pd.to_datetime(df.valid.astype(str))
    doy = vd.dt.dayofyear.to_numpy()
    return np.column_stack([E, pwa, grid.LATS[df.iy.values], grid.LONS[df.ix.values], elev[df.iy.values, df.ix.values],
                            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), df.day.values.astype(float)])


def fit_tree(X, y, seed=0):
    rng = np.random.default_rng(seed)
    keep = (y == 1) | (rng.random(len(y)) < 0.25)
    w = np.where(y[keep] == 1, 1.0, 4.0)
    b = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(X[keep], y[keep], weight=w), ROUNDS)
    return lambda Z: b.predict(Z)


def bs_skill(p, y):
    return 1 - np.mean((p - y) ** 2) / np.mean((y.mean() - y) ** 2)


def long_rows():
    cols = ["init", "valid", "day", "iy", "ix", "label"]
    d = ds.dataset(C.PROCESSED / "dataset_d15m.parquet").to_table(
        columns=cols, filter=ds.field("day").isin([4, 5]) & (ds.field("init") >= P_START) & (ds.field("init") <= P_END)
    ).to_pandas()
    have = {i for i in np.unique(d.init) if (aiens.AI_DIR / f"ifsens_ep12_{i}00.npz").exists()}
    return d[d.init.isin(have)].reset_index(drop=True)


def long_history(d, X, y):
    """Descriptive: leave-one-quarter-out p_eps2 vs the GEFS-only Days 4-5 OOF (section 64)."""
    q = (d.valid.values // 100 % 100 - 1) // 3 + 4 * (d.valid.values // 10000)
    lq = np.zeros(len(d))
    for qq in np.unique(q):
        tr, te = q != qq, q == qq
        lq[te] = fit_tree(X[tr], y[tr])(X[te])
    o = pd.read_parquet(C.PROCESSED / "oof45_s64.parquet", columns=["init", "day", "iy", "ix", "prob"])
    g = d.merge(o, on=["init", "day", "iy", "ix"], how="left").prob.to_numpy()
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
                res.append(bs_skill(cal, yq))
            row.append(f"{tn}: GEFS-only {res[0]:.4f} vs p_eps2 {res[1]:.4f}")
        log(f"   long history {nm:11s} (n={int(mm.sum()):,}): " + "; ".join(row))


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20
    from scripts.d45_base import wg
    from scripts.d45_fixes import frame45, gap45, west_summer_pod45
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.gar58 import pw_anomaly
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 66: EPS at Days 4-5, low thresholds + tree long-history model (VALIDATION.md section 66).")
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
        log("VERDICT: stopped - the v1.2 refit does not reproduce the cached Days 4-5 (section 66)")
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    E = eps_rows(df, True)
    log(f"EPS block v2 on Days 4-5 sample rows: missing share {E[m45, 10].mean():.3%}")

    e2 = refit(np.hstack([X12, E]))
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    base = z["p_v12"].astype(float)
    pe = np.where(np.isfinite(e2[fr.k.values]), e2[fr.k.values], fr.p_v12.to_numpy(float))
    from scripts import s118_wg
    cur = base.copy(); cur[fr.k.values] = s118_wg.wg(fr, pe, None)
    ref = np.load(C.PROCESSED / "early_detect_preds_s71d45_current.npz")["p_v12"]
    rdiff = float(np.nanmax(np.abs(cur[fr.k.values] - ref[fr.k.values])))
    log(f"reproduction (E2 -> W -> G vs early_detect_preds_s71d45_current, Days 4-5): max |diff| {rdiff:.2e}")
    if not rdiff < 1e-6:
        log("VERDICT: stopped - reproduction failed (section 118)")
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    relz = np.load(C.PROCESSED / "s116_feats.npz")
    rel = np.full(len(fr), np.nan)
    for (i0_, d0_), idx in fr.groupby(["init", "day"]).indices.items():
        kk_ = f"{i0_}_{d0_}_rel"
        if kk_ in relz.files:
            rel[idx] = relz[kk_][fr.iy.values[idx], fr.ix.values[idx]]
    raw = {"R50": 0.50, "R75": 0.75}
    arrays = {"current": cur}
    for k, r in raw.items():
        a = base.copy(); a[fr.k.values] = s118_wg.wg(fr, pe, np.nan_to_num(rel, nan=0.0) >= r); arrays[k] = a
        log(f"{k}: G cells exempted {int(((cur[fr.k.values] == 0.14) & (a[fr.k.values] > 0.14)).sum())}")
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    rr = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr["dates"].tolist(), rr["obs"].astype(bool)))
    imp = np.zeros(len(yo))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[fr.k.values[idx]] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    month = (df.valid // 100 % 100).to_numpy()
    seas = {"cool": m45 & np.isin(month, COOL), "warm": m45 & ~np.isin(month, COOL),
            "held-back Jul-Oct 2026": m45 & (df.init >= fit_v12.HOLD_START).to_numpy()}

    def scores(a):
        out = {}
        for tn, y in (("impact", imp), ("v2w", yw), ("official", yo)):
            T0, T1 = fit_v20.cat_table(cur, y, df, m45), fit_v20.cat_table(a, y, df, m45)
            out[tn] = (bss(T0), bss(T1), p_worse(T1, T0))
        g67 = True
        for sn, mm in seas.items():
            T0, T1 = fit_v20.cat_table(cur, imp, df, mm), fit_v20.cat_table(a, imp, df, mm)
            out[sn] = (bss(T0), bss(T1), p_worse(T1, T0))
            if bss(T1) < bss(T0) - 0.001 and out[sn][2] >= 0.8:
                g67 = False
        return out, g67
    sc, g67 = {}, {}
    for k in raw:
        sc[k], g67[k] = scores(arrays[k])
        for tn, (b0, b1, pw) in sc[k].items():
            log(f"impact/fair BSS Days 4-5 {tn:24s}: current {b0:.4f} -> {k} {b1:.4f} (P(worse) {pw:.0%})")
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
    Wd = {(int(v), int(d_)): c for v, d_, c in zip(wz["valid"], wz["day"], wz["cat"])}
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
        paths[k] = C.PROCESSED / f"early_detect_preds_s118_{k}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v12": a})
    res = builds([(k, pth) for k, pth in paths.items()], "ufvs_v2w_masked")

    def wcsi45(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d_ in (4, 5):
                h, n, fa, nf = st.get(("FG", lv, d_), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod15 = lambda st: sum(st[("FG", 0.15, d_)][0] for d_ in (4, 5)) / max(sum(st[("FG", 0.15, d_)][1] for d_ in (4, 5)), 1)
    for k in res:
        log(f"Days 4-5 (v2w): {k:8s} weighted CSI {wcsi45(res[k][1]):.4f}; 15% POD {pod15(res[k][1]):.3f}")
    wsp = {k: west_summer_pod45(a, z, U) for k, a in arrays.items()}
    log("WEST Jun-Sep 15% event POD Days 4-5: " + ", ".join(f"{k} {p_:.3f} (n={n})" for k, (p_, n) in wsp.items()))
    kk = fr.k.values
    for k, a in arrays.items():
        log(f"SLGT+ cell-days Days 4-5 {k}: {int((a[kk] >= 0.15).sum())}")

    def judge(k):
        s = sc[k]
        prim = s["impact"][1] >= s["impact"][0] or gaps[k] < gaps["current"]
        g1 = pod15(res[k][1]) >= 0.97 * pod15(res["current"][1])
        g2 = wcsi45(res[k][1]) >= 0.97 * wcsi45(res["current"][1]) and s["official"][1] >= s["official"][0] - 0.005
        g3 = not (s["impact"][1] < s["impact"][0] - 0.001 and s["impact"][2] >= 0.8)
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        log(f"{k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G5 {g5}; G6+G7 {g67[k]} -> {'PASS' if all((prim, g1, g2, g3, g5, g67[k])) else 'FAIL'}")
        return all((prim, g1, g2, g3, g5, g67[k]))
    verdict = {k: judge(k) for k in raw}
    # 118 extra: Days 4-5 SLGT+ busts (114 (e) rule, region-day, first guess vs WPC) and damage-tagged detections
    from scripts import s114_scorecard as S
    from scripts.s116_highend import sig_truth
    SIG = sig_truth()
    REG = S.regions()
    rg = REG[fr.iy.values, fr.ix.values]
    wc = df.wpc_cat.values[fr.k.values]
    yi = imp[fr.k.values]
    sg = np.array([SIG.get(int(v), np.zeros((grid.NY, grid.NX), bool))[i, j] for v, i, j in zip(fr.valid.values, fr.iy.values, fr.ix.values)])
    ext = {}
    for k, a in arrays.items():
        t = pd.DataFrame({"v": fr.valid.values, "d": fr.day.values, "r": rg, "y": yi, "s": sg, "m": a[fr.k.values] >= 0.15, "w": wc >= 2})
        t = t[t.r != ""]
        g = t.groupby(["v", "d", "r"])
        mo = wo = 0
        for _, x in g:
            bm = x.m.sum() >= 5 and x.y[x.m].mean() < 0.05
            bw = x.w.sum() >= 5 and x.y[x.w].mean() < 0.05
            mo += bm and not bw; wo += bw and not bm
        e = t[t.y > 0].groupby(["v", "d", "r"]).agg(n=("y", "size"), s=("s", "sum"), c=("m", "mean"))
        e = e[(e.n >= 3) & (e.s >= 1)]
        ext[k] = (mo, wo, int((e.c >= 0.25).sum()), len(e))
        log(f"{k}: Days 4-5 SLGT+ busts ML-only/WPC-only {mo}/{wo}; damage-tagged events detected (SLGT+ >= 25% of impacts) {ext[k][2]}/{ext[k][3]}")
    for k in raw:
        verdict[k] &= ext[k][0] <= 1.05 * ext["current"][0]
        log(f"{k}: with the bust check -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in raw if verdict[k]]
    log(f"VERDICT (118 backtest part): passers {passing or 'none'} (out-of-sample check next)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
