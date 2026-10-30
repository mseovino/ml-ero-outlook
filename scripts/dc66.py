"""Section 66 double checks for E2 (v1.2 + low-threshold EPS block, Days 4-5): seeds, reliability, forward split, and
the recent live runs (10/17-10/29) replayed with a frozen E2 against the live first guess and WPC's 08Z outlooks.
    V2A_TAG=2run python -m scripts.dc66   -> output/dc66.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid, plot, stack

REPORT = C.OUTPUT / "dc66.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
SPLIT = 202604
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts import fit_v12, fit_v20
    from scripts.d45_base import wg
    from scripts.d45_fixes import frame45
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.eps66 import eps_pct, eps_rows
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 66 double checks for E2 (VALIDATION.md section 66).")
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    df, Xc = fit_v12.load("v10")
    Aon, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, Aon])
    E = eps_rows(df, True)
    XE = np.hstack([X12, E])
    m45 = (df.day >= 4).to_numpy() & np.isfinite(z["p_v12"])

    def refit(X, seed=0):
        fit_v20.fit = lr_fit(1.0)
        p = np.full(len(df), np.nan)
        for day in (4, 5):
            fit_v12.rng = np.random.default_rng(seed)
            pp, _, _, _ = fit_v20.preds(X, yo, df, day, False)
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        return p
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    base = z["p_v12"].astype(float)
    kk = fr.k.values

    def final(r):
        a = base.copy()
        a[kk] = wg(fr, np.where(np.isfinite(r[kk]), r[kk], fr.p_v12.to_numpy(float)))
        return a
    cur = final(base)
    e2 = final(refit(XE))
    ref = np.load(C.PROCESSED / "early_detect_preds_s66_E2.npz")["p_v12"]
    log(f"E2 rebuild vs section 66 file: max |diff| {np.nanmax(np.abs(e2[m45] - ref[m45])):.2e}")
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    rr = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr["dates"].tolist(), rr["obs"].astype(bool)))
    imp = np.zeros(len(yo))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[kk[idx]] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    month = (df.valid // 100 % 100).to_numpy()
    grp = np.full(len(df), "", object)
    grp[m45] = group_of(grid.LATS[df.iy.values[m45]], grid.LONS[df.ix.values[m45]])
    sets = {"pooled": m45, "cool": m45 & np.isin(month, COOL), "warm": m45 & ~np.isin(month, COOL),
            "WEST cool": m45 & np.isin(month, COOL) & (grp == "WEST")}

    def sc(a, mm):
        T0, T1 = fit_v20.cat_table(cur, imp, df, mm), fit_v20.cat_table(a, imp, df, mm)
        return bss(T0), bss(T1), p_worse(T1, T0)
    # 1. seeds
    for s in (1, 2, 3):
        a = final(refit(XE, s))
        log(f"1. seed {s}: " + "; ".join(f"{n} {sc(a, mm)[0]:.4f} -> {sc(a, mm)[1]:.4f} ({sc(a, mm)[2]:.0%})" for n, mm in sets.items()))
    # 2. reliability (Days 4-5, final first guess categories)
    for nm, mm in (("all", m45), ("WEST cool", sets["WEST cool"])):
        for k, a in (("current", cur), ("E2", e2)):
            parts = []
            for lo, hi in ((0.05, 0.15), (0.15, 0.40), (0.40, 1.01)):
                b = mm & (a >= lo) & (a < hi)
                parts.append(f"[{lo:.2f},{hi:.2f}) n={int(b.sum())} fc {a[b].mean():.3f} impact {imp[b].mean():.3f} v2w {yw[b].mean():.3f}")
            log(f"2. reliability {nm:9s} {k:7s}: " + "; ".join(parts))
    # 3. forward split: both stacks fitted on valid months < SPLIT (isotonic on leave-one-month-out within), W maps too
    vm = (df.valid // 100).to_numpy()

    def fwd(X):
        fit_v20.fit = lr_fit(1.0)
        p = np.full(len(df), np.nan)
        for day in (4, 5):
            fit_v12.rng = np.random.default_rng(0)
            d = (df.day == day).to_numpy()
            fp, tp = d & (vm < SPLIT), d & (vm >= SPLIT)
            oof = np.zeros(len(df))
            for mo in np.unique(vm[fp]):
                tr, te = fp & (vm != mo), fp & (vm == mo)
                oof[te] = fit_v20.fit(X[tr], yo[tr]).predict_proba(X[te])[:, 1]
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], yo[fp])
            p[tp] = iso.predict(fit_v20.fit(X[fp], yo[fp]).predict_proba(X[tp])[:, 1])
        return p

    def wg_fwd(p):
        q = p.copy()
        mo = (fr.valid // 100).to_numpy()
        for day in (4, 5):
            dm = (fr.day == day).to_numpy() & (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & (p >= 0.05) & (fr.cape_max.to_numpy() < 500) & np.isfinite(p)
            tr, te = np.where(dm & (mo < SPLIT))[0], np.where(dm & (mo >= SPLIT))[0]
            a_, b_ = fit_map(p[tr], fr.label.values[tr], fr.valid.values[tr])
            q[te] = apply_map(p[te], a_, b_, True)
        rate = np.fmax(fr.ag_peak6.to_numpy(float), fr.gf_peak6.to_numpy(float))
        pac = (fr.region == "WEST").to_numpy() & (grid.LON2D[fr.iy, fr.ix] < -117)
        with np.errstate(invalid="ignore"):
            g = (q >= 0.15) & (fr.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
        q[g] = 0.14
        return q
    cf, ef = fwd(X12), fwd(XE)
    # W map fitted on the in-sample fit-period predictions (LOMO OOF from section 66 / cached), applied to the test months
    for nm, src_fit, src_test in (("current", base, cf), ("E2", refit(XE), ef)):
        p = np.where(vm[kk] < SPLIT, src_fit[kk], src_test[kk])
        out = base.copy(); out[kk] = wg_fwd(p)
        if nm == "current":
            cfa = out
        else:
            efa = out
    mt = m45 & (vm >= SPLIT)
    for nm, mm in (("all test", mt), ("cool test (Apr-May, Oct)", mt & np.isin(month, COOL)), ("warm test (Jun-Sep)", mt & ~np.isin(month, COOL)),
                   ("WEST cool test", mt & np.isin(month, COOL) & (grp == "WEST"))):
        for tn, y in (("impact", imp), ("v2w", yw)):
            T0, T1 = fit_v20.cat_table(cfa, y, df, mm), fit_v20.cat_table(efa, y, df, mm)
            log(f"3. forward (fit < {SPLIT}) {nm:26s} {tn:6s}: current {bss(T0):.4f} -> E2 {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    # 4. live replay 10/17 - 10/29: frozen current v1.2 (models/stack_v12.json) vs frozen E2 (fit period, isotonic on LOMO OOF)
    from scripts.build_d45_inputs import OUT as D45_DIR
    from scripts.live_v12 import addon_A
    from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows
    m12 = json.loads((C.MODELS / "stack_v12.json").read_text())
    d45cfg = json.loads((C.MODELS / "d45_fixes.json").read_text())
    fit_v20.fit = lr_fit(1.0)
    frozen, wmaps = {}, {}
    e2_all = refit(XE)
    for day in (4, 5):
        fit_v12.rng = np.random.default_rng(0)
        d = (df.day == day).to_numpy()
        fp = d & (df.init <= fit_v12.FIT_END).to_numpy()
        oof = np.zeros(len(df))
        for mo in np.unique(vm[fp]):
            tr, te = fp & (vm != mo), fp & (vm == mo)
            oof[te] = fit_v20.fit(XE[tr], yo[tr]).predict_proba(XE[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], yo[fp])
        frozen[day] = (fit_v20.fit(XE[fp], yo[fp]), iso)
        p = e2_all[kk]
        dm = (fr.day == day).to_numpy() & (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & (p >= 0.05) & (fr.cape_max.to_numpy() < 500)
        wmaps[day] = fit_map(p[dm], fr.label.values[dm], fr.valid.values[dm])
    log(f"4. W maps (full sample): current {d45cfg['w_maps']}, E2 {wmaps}")
    _init_worker(PLAN[m12["base"]])
    L = grid.land_mask()
    G = group_of(grid.LAT2D, grid.LON2D)
    pac = (G == "WEST") & (grid.LON2D < -117)
    sw = (grid.LAT2D > 31) & (grid.LAT2D < 38.5) & (grid.LON2D > -115) & (grid.LON2D < -106) & L
    agree = {"current": [0, 0], "E2": [0, 0]}

    def chain(pa, day, valid, d45, maps):
        cape = d45[f"{day}_cape_max"].astype(float)
        rate = np.fmax(d45[f"{day}_ag_peak6"].astype(float), d45[f"{day}_gf_peak6"].astype(float))
        if valid.month in d45cfg["cool_months"]:
            a, b = maps
            with np.errstate(invalid="ignore"):
                mw = (G == "WEST") & (pa >= 0.05) & np.isfinite(cape) & (cape < 500)
            pa = np.where(mw, apply_map(pa, a, b, True), pa)
        with np.errstate(invalid="ignore"):
            g = (pa >= 0.15) & np.isfinite(cape) & (cape < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
        return small_rule(np.where(g, 0.14, pa).astype(np.float32))
    for init in pd.date_range("2026-10-17", "2026-10-29"):
        ii = int(f"{init:%Y%m%d}")
        try:
            rows = base_rows(init.to_pydatetime())
            d45 = np.load(D45_DIR / f"{ii}.npz")
        except Exception as e:
            log(f"   {ii}: inputs missing ({e!r})")
            continue
        wp = C.PROCESSED / "wpc_cycles" / f"wpc_{ii}.npz"
        wp = np.load(wp) if wp.exists() else None
        for day in (4, 5):
            r = rows[rows.day == day]
            bp = np.zeros((grid.NY, grid.NX), np.float32)
            bp[r.iy.values, r.ix.values] = r.prob.values
            bp = plot.smooth_prob(bp)
            fl = stack.v12_fields(init.to_pydatetime(), day)
            Xg = np.hstack([stack.v12_design(bp.ravel(), {k: v.ravel() for k, v in fl.items()}),
                            addon_A(init.to_pydatetime(), day).reshape(-1, 3)])
            p12 = np.where(L, stack.predict(m12, day, Xg).reshape(grid.NY, grid.NX), 0)
            live12 = C.OUTPUT / "live" / f"{ii}" / f"day{day}_v12.npz"
            rep = float(np.abs(p12 - np.load(live12)["prob"]).max()) if live12.exists() else np.nan
            g = eps_pct(ii)
            if g is None:
                eb = np.column_stack([np.zeros((Xg.shape[0], 10)), np.ones(Xg.shape[0])])
            else:
                eb = np.column_stack([stack.logit(g[day].reshape(10, -1).T / 100), np.zeros(Xg.shape[0])])
            mdl, iso = frozen[day]
            pe = np.where(L, iso.predict(mdl.predict_proba(np.hstack([Xg, eb]))[:, 1]).reshape(grid.NY, grid.NX), 0)
            valid = init + dt.timedelta(days=day - 1)
            fc = chain(p12, day, valid, d45, d45cfg["w_maps"][str(day)])
            fe = chain(pe, day, valid, d45, wmaps[day])
            livef = C.OUTPUT / "live" / f"{ii}" / f"day{day}_modelb20.npz"
            rep2 = float(np.abs(fc - np.load(livef)["prob"]).max()) if livef.exists() else np.nan
            o, k_ = (fc >= 0.15) & L, (fe >= 0.15) & L
            msg = (f"   {init:%m/%d} Day {day} (valid {valid:%m/%d}) [v1.2 repro {rep:.1e}, first-guess repro {rep2:.1e}]: "
                   f"SLGT+ current {int(o.sum())} / E2 {int(k_.sum())}; max current {fc[L].max():.2f} / E2 {fe[L].max():.2f}")
            if wp is not None and f"c08_d{day}" in wp.files:
                w = (wp[f"c08_d{day}"] >= 2) & L
                msg += f" / WPC {int(w.sum())}; overlap current {int((o & w).sum())}, E2 {int((k_ & w).sum())}"
                agree["current"][0] += int((o & w).sum()); agree["E2"][0] += int((k_ & w).sum())
                agree["current"][1] += int(w.sum()); agree["E2"][1] += int(w.sum())
            if ii in (20261027, 20261028) and (sw & (np.maximum(fc, fe) >= 0.05)).any():
                msg += (f"; SW box max current {fc[sw].max():.2f} ({int((fc[sw] >= 0.15).sum())} SLGT) / E2 {fe[sw].max():.2f} "
                        f"({int((fe[sw] >= 0.15).sum())} SLGT); raw v1.2 {p12[sw].max():.2f} vs E2 raw {pe[sw].max():.2f}")
            log(msg)
    for k, (h, n) in agree.items():
        log(f"   share of WPC 08Z SLGT+ cells also SLGT+ in {k}: {h}/{n} = {h / max(n, 1):.2f}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
