"""Section 62: one learned recalibration layer (K-lin logistic, K-gbm monotone LightGBM) in place of the hand-built
post-processing (Days 1-3: R-east + 36c + G-conv; Days 4-5: W + G), plus the section 63 held-down-signal flag report.
Rules: VALIDATION.md sections 62 and 63. Machinery from scripts/west60.py (Days 1-3) and scripts/gar58.py (Days 4-5).
    V2A_TAG=2run python -m scripts.consol62   -> output/consol62.txt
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

REPORT = C.OUTPUT / "consol62.txt"
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
THR = [0.05, 0.15, 0.40, 0.70]
GBM = dict(objective="binary", num_leaves=15, min_data_in_leaf=2000, learning_rate=0.05, lambda_l2=10.0,
           deterministic=True, force_row_wise=True, num_threads=8, verbose=-1, seed=0)
ROUNDS = 300


def lg(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cat(p):
    return np.searchsorted(THR, np.nan_to_num(p), side="right")


def raw13(day, g):
    """Raw inputs (NaN kept) from a getter g(name) -> array; Days 1-3. Columns: x0, region, cool, then the rest."""
    ffg6 = g("ffg6")
    rai, rag = g("r_aifs_pk6"), g("r_ag_pk6")
    with np.errstate(invalid="ignore"):
        pk6 = np.fmax(rai * ffg6, rag * ffg6)
    cols = {"x0": lg(g("p")), "region": g("region"), "cool": g("cool"), "cape": g("cape_max"),
            "rai": np.clip(rai, 0, 3), "rag": np.clip(rag, 0, 3), "pk6mm": pk6}
    if day == 1:
        cols.update(p_hrrr=g("p_hrrr"), rh1=np.clip(g("r_hrrr_pk1"), 0, 3), rh3=np.clip(g("r_hrrr_pk3"), 0, 3), hpk1=g("hrrr_pk1"))
    cols.update(pac=g("pac"), pwa=np.clip(g("pwa"), -3, 6))
    return cols


def raw45(g):
    ag, gf = g("ag_peak6"), g("gf_peak6")
    with np.errstate(invalid="ignore"):
        rate = np.fmax(ag, gf)
    return {"x0": lg(g("p")), "region": g("region"), "cool": g("cool"), "cape": g("cape_max"),
            "ag": np.clip(ag, 0, 4), "gf": np.clip(gf, 0, 4), "rate": rate, "pac": g("pac"), "pwa": np.clip(g("pwa"), -3, 6)}


def lin_design(cols):
    """Unstandardized K-lin design (NaN kept; standardized and imputed per fold). Returns (matrix, names)."""
    x0, reg, cool = cols["x0"], cols["region"].astype(int), cols["cool"].astype(bool)
    out = {"x0": x0}
    for r in range(5):
        for s, sm in (("cool", cool), ("warm", ~cool)):
            if (r, s) == (2, "warm"):  # reference cell: MDWST warm
                continue
            dmy = ((reg == r) & sm).astype(float)
            out[f"{REGS[r]}_{s}"] = dmy
            out[f"{REGS[r]}_{s}_x0"] = dmy * x0
    with np.errstate(invalid="ignore"):
        out["lcape"] = np.log1p(np.maximum(cols["cape"], 0))
        out["cape_lt50"] = (cols["cape"] < 50).astype(float)
        if "rai" in cols:
            out["rai"], out["rag"] = cols["rai"], cols["rag"]
            out["lpk6"] = np.log1p(np.maximum(cols["pk6mm"], 0))
            out["pk6_lt"] = (cols["pk6mm"] < 25.4).astype(float)
        else:
            out["ag"], out["gf"] = cols["ag"], cols["gf"]
            out["lrate"] = np.log1p(np.maximum(cols["rate"] * 25.4, 0))
            out["rate_lt"] = (cols["rate"] < 1.0).astype(float)
        if "p_hrrr" in cols:
            out["p_hrrr"], out["rh1"], out["rh3"] = cols["p_hrrr"], cols["rh1"], cols["rh3"]
            out["lhpk1"] = np.log1p(np.maximum(cols["hpk1"], 0))
            out["hpk1_lt"] = (cols["hpk1"] < 12.7).astype(float)
        out["pac"] = cols["pac"].astype(float)
        out["pwa"] = cols["pwa"]
        out["pwa_x0"] = cols["pwa"] * x0
    groups = {"cape": ["lcape"], "ai": ["rai", "rag", "lpk6", "ag", "gf", "lrate"], "hrrr": ["p_hrrr", "rh1", "rh3", "lhpk1"], "pwa": ["pwa"]}
    for gname, names in groups.items():
        present = [n for n in names if n in out]
        if present:
            out[f"miss_{gname}"] = np.any([~np.isfinite(out[n]) for n in present], axis=0).astype(float)
    names = list(out)
    return np.column_stack([np.asarray(out[n], float) for n in names]), names


def gbm_design(cols):
    names = list(cols)
    return np.column_stack([np.asarray(cols[n], float) for n in names]), names


class KLin:
    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.mu = np.nanmean(X, 0)
        self.sd = np.nanstd(X, 0)
        self.sd[~(self.sd > 0)] = 1.0
        self.m = LogisticRegression(C=1.0, max_iter=3000).fit(self._z(X), y)
        return self

    def _z(self, X):
        Z = (X - self.mu) / self.sd
        return np.where(np.isfinite(Z), Z, 0.0)

    def predict(self, X):
        return self.m.predict_proba(self._z(X))[:, 1]


class KGbm:
    def __init__(self, seed=None):
        self.seed = seed

    def fit(self, X, y, names):
        import lightgbm as lgb
        p = dict(GBM, monotone_constraints=[1 if n == "x0" else 0 for n in names])
        if self.seed is not None:
            p.update(bagging_fraction=0.8, bagging_freq=1, seed=self.seed, bagging_seed=self.seed)
        ds = lgb.Dataset(X, y, feature_name=names, categorical_feature=["region"], free_raw_data=False)
        self.b = lgb.train(p, ds, num_boost_round=ROUNDS)
        return self

    def predict(self, X):
        return self.b.predict(X)


def lomo(cols_fn, rows_df, label, kind, seed=None):
    """Leave-one-calendar-month-out predictions for rows_df (already restricted to one day and base >= .05)."""
    cols = cols_fn(rows_df)
    X, names = (lin_design if kind == "lin" else gbm_design)(cols)
    mo = (rows_df.valid.values // 100)
    out = np.full(len(rows_df), np.nan)
    for m in np.unique(mo):
        tr, te = mo != m, mo == m
        if kind == "lin":
            mdl = KLin().fit(X[tr], label[tr])
        else:
            mdl = KGbm(seed).fit(X[tr], label[tr], names)
        out[te] = mdl.predict(X[te])
    return out


def fit_all(cols_fn, rows_df, label, kind):
    cols = cols_fn(rows_df)
    X, names = (lin_design if kind == "lin" else gbm_design)(cols)
    return ((KLin().fit(X, label) if kind == "lin" else KGbm().fit(X, label, names)), names)


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import COOL as COOL45, frame45, gap45, west_summer_pod45
    from scripts.doctrine_gate import HIGH_TAU, west_summer_pod
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.ec_instability import COOL, deployed, with_gconv
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.gar58 import pw_anomaly, row_anom
    from scripts.impact_gate import impact_labels
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 62: consolidated recalibration layer; section 63: held-down-signal flag (VALIDATION.md)."]
    log = lambda s: (lines.append(s), print(s, flush=True))
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    A = pw_anomaly(sorted(int(i) for i in np.unique(z["init"])))
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y_off = z["label"].astype(float)
    LON = grid.LON2D
    # ================= Days 1-3
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = with_gconv(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)[0]
    ref = np.load(C.PROCESSED / "early_detect_preds_s60_current.npz")["p_v20"]
    both = np.isfinite(cur) & np.isfinite(ref)
    worst13 = float(np.max(np.abs(cur[both] - ref[both]))) if both.any() else np.inf
    log(f"reproduction Days 1-3 (current chain vs section 60 current): max |diff| {worst13:.2e}, finite masks equal {bool((np.isfinite(cur) == np.isfinite(ref)).all())}")
    fr["pwa"] = row_anom(A, fr.init.values, fr.day.values, fr.iy.values, fr.ix.values)
    fr["cool"] = fr.month.isin(COOL).to_numpy()
    fr["pac"] = ((fr.region == "WEST").to_numpy() & (LON[fr.iy, fr.ix] < -117))
    fr["rcode"] = fr.region.map({r: i for i, r in enumerate(REGS)}).to_numpy()
    lab13 = yw[fr.k.values]
    lines.append(f"PW anomaly finite on {np.isfinite(fr.pwa).mean():.1%} of Days 1-3 rows")

    def cols13(d):
        day = int(d.day.iloc[0])
        g = lambda n: (d.p_v20.to_numpy(float) if n == "p" else d.rcode.to_numpy(float) if n == "region"
                       else d[n].to_numpy(float))
        return raw13(day, g)
    base_full = z["p_v20"].astype(float)
    cands13 = {}
    seeds13 = {}
    for kind in ("lin", "gbm"):
        a = base_full.copy()
        for day in (1, 2, 3):
            rows = fr[(fr.day == day) & (fr.p_v20 >= 0.05)]
            a[rows.k.values] = lomo(cols13, rows, lab13[rows.index.values], kind)
        cands13[f"K-{kind}"] = a
        log(f"built K-{kind} Days 1-3")
    for s in (1, 2, 3):
        a = base_full.copy()
        for day in (1, 2, 3):
            rows = fr[(fr.day == day) & (fr.p_v20 >= 0.05)]
            a[rows.k.values] = lomo(cols13, rows, lab13[rows.index.values], "gbm", seed=s)
        seeds13[s] = a
        log(f"built K-gbm seed {s} Days 1-3")
    d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    cands13 = {k: np.where(d13, a, cur) for k, a in cands13.items()}
    seeds13 = {k: np.where(d13, a, cur) for k, a in seeds13.items()}
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    perday, pooled = {}, {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y_off)):
        for d in (1, 2, 3, "pooled"):
            mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
            T0 = fit_v20.cat_table(cur, yy, df, mm)
            row = [f"current {bss(T0):.4f}"]
            for k, a in cands13.items():
                T1 = fit_v20.cat_table(a, yy, df, mm)
                row.append(f"{k} {bss(T1):.4f} ({p_worse(T1, T0):.0%})")
                perday[(tn, k, d)] = (bss(T0), bss(T1))
            lines.append(f"fair BSS {tn:8s} Day {d}: " + ", ".join(row))
    seed_ok = True
    for s, a in seeds13.items():
        r1 = []
        for d in (1, 2, 3, "pooled"):
            mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
            b0, b1 = bss(fit_v20.cat_table(cur, imp, df, mm)), bss(fit_v20.cat_table(a, imp, df, mm))
            r1.append(b1 >= b0 - (0.0005 if d == "pooled" else 0.001))
            if d == "pooled":
                pv = b1
        v0, v1 = bss(fit_v20.cat_table(cur, yw, df, d13)), bss(fit_v20.cat_table(a, yw, df, d13))
        ok = all(r1) and v1 >= v0 - 0.0005
        seed_ok &= ok
        lines.append(f"K-gbm seed {s}: pooled impact {pv:.4f}, v2w {v1:.4f}; rules (1) and (7) {'pass' if ok else 'FAIL'}")
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    cool_ok = {k: True for k in cands13}
    lines.append("region x season impact fair BSS (current -> candidates, P(worse)):")
    for g in sorted(set(grp[d13])):
        for sn, sm in (("warm", warm), ("cool", ~warm)):
            mm = d13 & (grp == g) & sm
            if imp[mm].sum() < 50:
                continue
            T0 = fit_v20.cat_table(cur, imp, df, mm)
            row = []
            for k, a in cands13.items():
                T1 = fit_v20.cat_table(a, imp, df, mm)
                row.append(f"{k} {bss(T1):+.4f} ({p_worse(T1, T0):.0%})")
                if sn == "cool" and g in ("WEST", "PLAINS") and bss(T1) < bss(T0) - 0.005:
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
    gap = {k: gap45(a, z1, {(v, 4): c for (v, d), c in W.items() if d == 1}, cell_cwa, tree, ids)[0] for k, a in {"current": cur, **cands13}.items()}
    lines.append("Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = {}
    for k, a in {"current": cur, **cands13}.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s62_{k}.npz"
        np.savez_compressed(paths[k], **{**z, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

    def wcsi(st, days):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in days:
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")

    def pod(st, lv, days):
        return sum(st.get(("FG", lv, d), [0, 0])[0] for d in days) / max(sum(st.get(("FG", lv, d), [0, 0])[1] for d in days), 1)
    ev = {k: (wcsi(res[k][1], (1, 2, 3)), pod(res[k][1], 0.40, (1, 2, 3))) for k in res}
    lines.append("weighted event CSI / 40% POD (v2w, Days 1-3): " + ", ".join(f"{k} {a:.4f} / {b:.3f}" for k, (a, b) in ev.items()))
    wsp = {k: west_summer_pod(a, z, U)[0] for k, a in {"current": cur, **cands13}.items()}
    lines.append("WEST Jun-Sep 15% event POD: " + ", ".join(f"{k} {v:.3f}" for k, v in wsp.items()))
    wc = d13 & (grp == "WEST") & ~warm

    def rel_bin(a):
        m = wc & (a >= 0.40)
        return (float(a[m].mean()) if m.any() else float("nan"), float(yw[m].mean()) if m.any() else float("nan"), int(m.sum()))
    rb0 = rel_bin(cur)
    lines.append(f"(8) WEST Oct-May >= 40% bin (v2w): current fc {rb0[0]:.3f} obs {rb0[1]:.3f} n={rb0[2]}")
    verdict13 = {}
    for k in cands13:
        f_, o_, n_ = rel_bin(cands13[k])
        lines.append(f"    {k}: fc {f_:.3f} obs {o_:.3f} n={n_}")
        r8 = True if n_ < 300 else abs(f_ - o_) <= abs(rb0[0] - rb0[1]) + 0.02
        r = [all(perday[("impact", k, d)][1] >= perday[("impact", k, d)][0] - 0.001 for d in (1, 2, 3))
             and perday[("impact", k, "pooled")][1] >= perday[("impact", k, "pooled")][0] - 0.0005,
             ev[k][0] >= 0.99 * ev["current"][0], ev[k][1] >= 0.97 * ev["current"][1], gap[k] <= gap["current"] + 0.02,
             wsp[k] >= 0.95 * wsp["current"], cool_ok[k],
             perday[("v2w", k, "pooled")][1] >= perday[("v2w", k, "pooled")][0] - 0.0005, r8]
        if k == "K-gbm":
            r.append(seed_ok)
        verdict13[k] = all(r) and worst13 < 1e-6
        lines.append(f"Days 1-3 {k}: " + "; ".join(f"({i + 1}) {v}" for i, v in enumerate(r[:8])) +
                     (f"; seeds {r[8]}" if k == "K-gbm" else "") + f" -> {'PASS' if verdict13[k] else 'FAIL'}")
    # reported: category moves, West PW >= 3 sd, Model B HIGH candidates
    kk = fr.k.values
    cc = cat(cur[kk])
    pwa = fr.pwa.to_numpy()
    wpw = (fr.region == "WEST").to_numpy() & (pwa >= 3)
    for k, a in cands13.items():
        ck = cat(a[kk])
        lines.append(f"{k} vs current (Days 1-3 rows): raised >= 1 category {int((ck > cc).sum())}, lowered {int((ck < cc).sum())}; "
                     f"SLGT+ cell-days {int((a[kk] >= 0.15).sum())} vs {int((cur[kk] >= 0.15).sum())}")
    for k, a in {"current": cur, **cands13}.items():
        m = wpw & (a[kk] >= 0.15)
        lines.append(f"WEST PW >= 3 sd, SLGT+ {k}: {int(m.sum())} cell-days, impact hit {lab[m].mean() if m.any() else np.nan:.3f}, v2w hit {lab13[m].mean() if m.any() else np.nan:.3f} "
                     f"(all WEST >= 3 sd rows {int(wpw.sum())}, impact rate {lab[wpw].mean():.3f})")
    hi = (fr.day.to_numpy() == 1) & (sev >= HIGH_TAU.get(1, 9)) & (cur[kk] >= 0.40)
    for k, a in cands13.items():
        lines.append(f"Model B HIGH candidates (Day 1, current >= .40, sev >= tau) {int(hi.sum())}: {k} lowers {int((hi & (a[kk] < 0.40)).sum())} below .40")
    # ================= Days 4-5 (as section 58)
    z45 = {k: z0[k] for k in z0.files}
    y45, U45 = truth_labels("ufvs_v2w_masked", z45)
    f45 = frame45(z45)
    f45["label"] = y45[f45.k.values]
    base45 = z45["p_v12"].astype(float).copy()
    p = f45.p_v12.to_numpy(float)
    W_ = p.copy()
    for day in (4, 5):
        dm = (f45.day == day).to_numpy() & (f45.region == "WEST").to_numpy() & f45.month.isin(COOL45).to_numpy() & (p >= 0.05) & (f45.cape_max.to_numpy() < 500)
        mo = (f45.valid // 100).to_numpy()
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a_, b_ = fit_map(p[tr], f45.label.values[tr], f45.valid.values[tr])
            W_[te] = apply_map(p[te], a_, b_, True)
    rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
    pac45 = (f45.region == "WEST").to_numpy() & (LON[f45.iy, f45.ix] < -117)
    with np.errstate(invalid="ignore"):
        g45 = (W_ >= 0.15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac45
    cur45 = base45.copy(); q = W_.copy(); q[g45] = 0.14; cur45[f45.k.values] = q
    ref45 = np.load(C.PROCESSED / "early_detect_preds_s58d45_current.npz")["p_v12"]
    b2 = np.isfinite(cur45) & np.isfinite(ref45)
    worst45 = float(np.max(np.abs(cur45[b2] - ref45[b2])))
    log(f"reproduction Days 4-5 (current W+G vs section 58 current): max |diff| {worst45:.2e}")
    f45["pwa"] = row_anom(A, f45.init.values, f45.day.values, f45.iy.values, f45.ix.values)
    f45["cool"] = f45.month.isin(COOL).to_numpy()
    f45["pac"] = pac45
    f45["rcode"] = f45.region.map({r: i for i, r in enumerate(REGS)}).to_numpy()

    def cols45(d):
        g = lambda n: (d.p_v12.to_numpy(float) if n == "p" else d.rcode.to_numpy(float) if n == "region" else d[n].to_numpy(float))
        return raw45(g)
    fimp = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(fimp["dates"].tolist(), fimp["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp45 = np.zeros(len(base45))
    for v, idx in f45.groupby("valid").indices.items():
        if v in F:
            imp45[f45.k.values[idx]] = F[v][f45.iy.values[idx], f45.ix.values[idx]] | (R[v][f45.iy.values[idx], f45.ix.values[idx]] if v in R else False)
    cands45, seeds45 = {}, {}
    for kind, seed in (("lin", None), ("gbm", None), ("gbm", 1), ("gbm", 2), ("gbm", 3)):
        a = base45.copy()
        for day in (4, 5):
            rows = f45[(f45.day == day) & (f45.p_v12 >= 0.05)]
            a[rows.k.values] = lomo(cols45, rows, f45.label.values[rows.index.values], kind, seed)
        if seed is None:
            cands45[f"K-{kind}"] = a
        else:
            seeds45[seed] = a
        log(f"built K-{kind}{'' if seed is None else f' seed {seed}'} Days 4-5")
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base45)
    rb = {}
    for tn, yy in (("impact", imp45), ("v2w", y45), ("official", z45["label"].astype(float))):
        T0 = fit_v20.cat_table(cur45, yy, df, m45)
        for k, a in cands45.items():
            T1 = fit_v20.cat_table(a, yy, df, m45)
            pw_ = p_worse(T1, T0)
            rb[(tn, k)] = (bss(T0), bss(T1), pw_)
            lines.append(f"Days 4-5 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw_:.0%})")
    gaps = {k: gap45(a, z45, W, cell_cwa, tree, ids)[0] for k, a in {"current": cur45, **cands45, **{f"seed{s}": a for s, a in seeds45.items()}}.items()}
    lines.append("Days 4-5 office gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    seed45_ok = True
    T0i = fit_v20.cat_table(cur45, imp45, df, m45)
    for s, a in seeds45.items():
        b1 = bss(fit_v20.cat_table(a, imp45, df, m45))
        ok = b1 >= bss(T0i) or gaps[f"seed{s}"] < gaps["current"]
        seed45_ok &= ok
        lines.append(f"Days 4-5 K-gbm seed {s}: impact {b1:.4f}, gap {gaps[f'seed{s}']:.3f}; primary {'pass' if ok else 'FAIL'}")
    paths45 = {"current": C.PROCESSED / "early_detect_preds_s62d45_current.npz"}
    np.savez_compressed(paths45["current"], **{**z45, "p_v12": cur45})
    for k, a in cands45.items():
        paths45[k] = C.PROCESSED / f"early_detect_preds_s62d45_{k}.npz"
        np.savez_compressed(paths45[k], **{**z45, "p_v12": a})
    res45 = builds(list(paths45.items()), "ufvs_v2w_masked")
    for k in res45:
        lines.append(f"Days 4-5 (v2w): weighted CSI {k} {wcsi(res45[k][1], (4, 5)):.4f}; 15% POD {pod(res45[k][1], 0.15, (4, 5)):.3f}")
    wsp45 = {k: west_summer_pod45(a, z45, U45) for k, a in {"current": cur45, **cands45}.items()}
    verdict45 = {}
    for k in cands45:
        prim = rb[("impact", k)][1] >= rb[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod(res45[k][1], 0.15, (4, 5)) >= 0.97 * pod(res45["current"][1], 0.15, (4, 5))
        g2 = wcsi(res45[k][1], (4, 5)) >= 0.97 * wcsi(res45["current"][1], (4, 5)) and rb[("official", k)][1] >= rb[("official", k)][0] - 0.005
        g3 = not (rb[("impact", k)][1] < rb[("impact", k)][0] - 0.001 and rb[("impact", k)][2] >= 0.8)
        g5 = wsp45[k][0] >= 0.95 * wsp45["current"][0]
        r = [prim, g1, g2, g3, g5] + ([seed45_ok] if k == "K-gbm" else [])
        verdict45[k] = all(r) and worst45 < 1e-6
        lines.append(f"Days 4-5 {k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G5 {g5}" + (f"; seeds {seed45_ok}" if k == "K-gbm" else "") +
                     f" -> {'PASS' if verdict45[k] else 'FAIL'}")
    k45 = f45.k.values
    c45 = cat(cur45[k45])
    wpw45 = (f45.region == "WEST").to_numpy() & (f45.pwa.to_numpy() >= 3)
    for k, a in cands45.items():
        ck = cat(a[k45])
        lines.append(f"Days 4-5 {k} vs current: raised >= 1 category {int((ck > c45).sum())}, lowered {int((ck < c45).sum())}; "
                     f"SLGT+ cell-days {int((a[k45] >= 0.15).sum())} vs {int((cur45[k45] >= 0.15).sum())}")
    for k, a in {"current": cur45, **cands45}.items():
        m = wpw45 & (a[k45] >= 0.15)
        lines.append(f"Days 4-5 WEST PW >= 3 sd, SLGT+ {k}: {int(m.sum())} cell-days, impact hit {imp45[k45][m].mean() if m.any() else np.nan:.3f} "
                     f"(all rows {int(wpw45.sum())}, impact rate {imp45[k45][wpw45].mean():.3f})")
    # ================= section 63 flag (base >= .25, final < .15)
    lines.append("Section 63 flag (base >= .25 and final < .15):")
    for rng_, base_, fin_set, kidx, yi, yv, reg_, val_ in (
            ("Days 1-3", base_full, {"current": cur, **cands13}, kk, lab, lab13, fr.region.to_numpy(), fr.valid.to_numpy()),
            ("Days 4-5", base45, {"current": cur45, **cands45}, k45, imp45[k45], f45.label.to_numpy(), f45.region.to_numpy(), f45.valid.to_numpy())):
        for k, fin in fin_set.items():
            b_, f_ = base_[kidx], fin[kidx]
            fl = (b_ >= 0.25) & (f_ < 0.15)
            lo = ~fl & (f_ >= 0.05) & (f_ < 0.15)
            sl = f_ >= 0.15
            show = (yi[fl].mean() >= yi[lo].mean()) if fl.any() else False
            lines.append(f"  {rng_} {k:8s}: flagged {int(fl.sum())} cell-days on {len(np.unique(val_[fl]))} valid days "
                         f"({', '.join(f'{r} {int((fl & (reg_ == r)).sum())}' for r in REGS)}); impact hit flagged "
                         f"{yi[fl].mean() if fl.any() else np.nan:.3f} vs unflagged .05-.15 {yi[lo].mean():.3f} vs SLGT+ {yi[sl].mean():.3f}; "
                         f"v2w {yv[fl].mean() if fl.any() else np.nan:.3f} / {yv[lo].mean():.3f} / {yv[sl].mean():.3f} -> show: {show}")
    # ================= 2026-10-28 replays (all-months fit on the live inputs; descriptive)
    try:
        replay_1028(lines, fr, f45, lab13, cols13, cols45, group_of)
    except Exception as e:  # descriptive only; never blocks the verdict
        lines.append(f"2026-10-28 replay failed: {e!r}")
    for rng_, ver, sc in (("Days 1-3", verdict13, {k: perday[("impact", k, "pooled")][1] for k in verdict13}),
                          ("Days 4-5", verdict45, {k: rb[("impact", k)][1] for k in verdict45})):
        passing = [k for k in ver if ver[k]]
        if passing:
            best = max(passing, key=lambda k: sc[k])
            if "K-lin" in passing and sc[best] - sc["K-lin"] < 0.0005:
                best = "K-lin"
            lines.append(f"VERDICT {rng_}: {best} passes (section 62); double checks next, then the user's OK")
        else:
            lines.append(f"VERDICT {rng_}: no candidate passes; the current rules stay (section 62)")
    if max(worst13, worst45) > 1e-6:
        lines.append("VERDICT: void - a reproduction check failed")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def replay_1028(lines, fr, f45, lab13, cols13, cols45, group_of):
    from scripts.ec_instability import COOL
    from scripts.gar58 import pw_anomaly
    from scripts.live_modelb import V20_INPUTS
    from scripts.ne_fix import OUT_DIR as INGR
    from scripts.build_d45_inputs import OUT as D45_DIR
    ii = 20261028
    init = dt.datetime(2026, 10, 28)
    an = pw_anomaly([ii])[ii]
    L = grid.land_mask()
    G = group_of(grid.LAT2D, grid.LON2D)
    rc = np.vectorize({r: i for i, r in enumerate(REGS)}.get)(G).astype(float)
    pac = ((G == "WEST") & (grid.LON2D < -117)).astype(float)
    sw = (grid.LAT2D > 31) & (grid.LAT2D < 38.5) & (grid.LON2D > -115) & (grid.LON2D < -106) & L
    v, ing, d45 = np.load(V20_INPUTS / f"{ii}.npz"), np.load(INGR / f"{ii}.npz"), np.load(D45_DIR / f"{ii}.npz")
    for day in (3, 5):
        valid = init + dt.timedelta(days=day - 1)
        if day <= 3:
            pa = np.load(C.OUTPUT / "live" / f"{init:%Y%m%d}" / f"day{day}_v20.npz")["prob"].astype(float)
            rows = fr[(fr.day == day) & (fr.p_v20 >= 0.05)]
            label = lab13[rows.index.values]
            fn = cols13
            live = {n: (v[f"{day}_{n}"].astype(float) if f"{day}_{n}" in v.files else np.full(pa.shape, np.nan))
                    for n in ("ffg6", "r_aifs_pk6", "r_ag_pk6", "p_hrrr", "r_hrrr_pk1", "r_hrrr_pk3", "hrrr_pk1")}
            live["cape_max"] = ing[f"{day}_cape_max"].astype(float)
        else:
            pa = np.load(C.OUTPUT / "live" / f"{init:%Y%m%d}" / f"day{day}_v12.npz")["prob"].astype(float)
            rows = f45[(f45.day == day) & (f45.p_v12 >= 0.05)]
            label = f45.label.values[rows.index.values]
            fn = cols45
            live = {n: d45[f"{day}_{n}"].astype(float) for n in ("cape_max", "ag_peak6", "gf_peak6")}
        fin = np.load(C.OUTPUT / "live" / f"{init:%Y%m%d}" / f"day{day}_modelb20.npz")["prob"]
        m = L & (pa >= 0.05)
        live.update(p=pa, region=rc, cool=np.full(pa.shape, float(valid.month in COOL)), pac=pac, pwa=an[day - 1])
        g = lambda n: live[n][m]
        cols = raw13(day, g) if day <= 3 else raw45(g)
        out = [f"2026-10-28 Day {day} SW box: base max {pa[sw].max():.2f}, live first guess max {fin[sw].max():.2f} "
               f"(>= 15% {int((fin[sw] >= 0.15).sum())}, >= 40% {int((fin[sw] >= 0.40).sum())})"]
        for kind in ("lin", "gbm"):
            mdl, names = fit_all(fn, rows, label, kind)
            X, nm2 = (lin_design if kind == "lin" else gbm_design)(cols)
            assert nm2 == names
            q = pa.copy()
            q[m] = mdl.predict(X)
            out.append(f"K-{kind} max {q[sw].max():.2f} (>= 15% {int((q[sw] >= 0.15).sum())}, >= 40% {int((q[sw] >= 0.40).sum())})")
            if kind == "lin" and day in (3, 5):
                coef = dict(zip(names, mdl.m.coef_[0]))
                top = sorted(coef.items(), key=lambda t: -abs(t[1]))[:12]
                lines.append(f"K-lin Day {day} all-months fit, largest standardized coefficients: " + ", ".join(f"{n} {c:+.2f}" for n, c in top))
        lines.append("; ".join(out))


if __name__ == "__main__":
    main()
