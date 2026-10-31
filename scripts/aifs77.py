"""Section 77: threshold-relative AIFS 24-h QPF in the v2.0 stack (Layer 1; rules: VALIDATION.md section 77).
Evaluation only.
    V2A_TAG=2run python -m scripts.aifs77   -> output/aifs77.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "aifs77.txt"
EMBARGO = 10
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def ari24_filled():
    from scripts.ens76 import ari_cells
    g = ari_cells()["q24"]
    bad = ~np.isfinite(g)
    _, (iy, ix) = ndi.distance_transform_edt(bad, return_indices=True)
    return g[iy, ix], int((bad & grid.land_mask()).sum())


def preds_embargo(X, y, df, day, fit, capped_map):
    """As ens76.preds_embargo, also returning the fit-period model and map (for the replay)."""
    from scripts.fit_v12 import FIT_END, HOLD_START
    d = (df.day == day).to_numpy()
    fp, hp = d & (df.init <= FIT_END).to_numpy(), d & (df.init >= HOLD_START).to_numpy()
    month = (df.valid // 100).to_numpy()
    od = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in df.valid.values])
    oof = np.zeros(len(df))
    for mo in np.unique(month[fp]):
        te = fp & (month == mo)
        lo, hi = od[te].min(), od[te].max()
        tr = fp & ((od < lo - EMBARGO) | (od > hi + EMBARGO))
        oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    _, (cx, cy) = capped_map(oof[fp], y[fp], df.valid.values[fp])
    p = np.full(len(df), np.nan)
    p[fp] = np.interp(oof[fp], cx, cy)
    hs = dt.date(HOLD_START // 10000, HOLD_START // 100 % 100, HOLD_START % 100).toordinal()
    trh = fp & (od < hs - EMBARGO)
    lr = fit(X[trh], y[trh])
    p[hp] = np.interp(lr.predict_proba(X[hp])[:, 1], cx, cy)
    return p, lr, (cx, cy)


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.cap71 import ni
    from scripts.early_detect import CACHE, components, near
    from scripts.ens76 import bboot
    from scripts.fit_v12_addons import addon_matrix
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 77: threshold-relative AIFS 24-h QPF (VALIDATION.md section 77). Evaluation only.")
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A_, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    X = np.hstack([Xc, A_, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A_.shape[1]
    X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                        X[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
    jt = off + fit_v20.NAMES.index("l_aifs_tot")
    jm = off + fit_v20.NAMES.index("miss_aifs")
    ari, nfill = ari24_filled()
    aifs_mm = np.expm1(X[:, jt].astype(float)) * 25.4
    ratio = np.where(X[:, jm] > 0, np.nan, aifs_mm / ari[df.iy.values, df.ix.values])
    XR = X.copy()
    XR[:, jt] = np.where(X[:, jm] > 0, 0.0, np.log1p(np.nan_to_num(ratio, nan=0.0)))
    XD = np.delete(X, jt, axis=1)
    d13 = (df.day <= 3).to_numpy()
    log(f"cells given the nearest ARI: {nfill}; Days 1-3 rows {int(d13.sum())}; AIFS present {int((d13 & np.isfinite(ratio)).sum())}; "
        f"ratio pct 50/90/99/99.9 {np.round(np.nanpercentile(ratio[d13], [50, 90, 99, 99.9]), 3).tolist()}")

    oofU = np.load(hfa.OOF_U)["p_v20"]
    rep = np.full(len(df), np.nan)
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        p, _, _, _ = fit_v20.preds(X, y, df, day, True)
        m = (df.day == day).to_numpy() & np.isfinite(z["p_v20"])
        rep[m] = p[m]
    both = np.isfinite(rep) & np.isfinite(oofU) & d13
    md = float(np.max(np.abs(rep[both] - oofU[both])))
    log(f"reproduction C0 (original folds) vs hfa_u_oof: max |diff| {md:.2e} -> {'ok' if md < 1e-6 else 'STOP'}")
    if md >= 1e-6:
        REPORT.write_text("\n".join(lines) + "\n")
        return

    P, MOD = {}, {}
    for name, Xm in (("C0", X), ("R24", XR), ("DROP", XD)):
        out = np.full(len(df), np.nan)
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            p, lr, mp = preds_embargo(Xm, y, df, day, fit_v20.fit, fit_v20.capped_map)
            m = (df.day == day).to_numpy() & np.isfinite(z["p_v20"])
            out[m] = p[m]
            MOD[(name, day)] = (lr, mp)
        P[name] = out
        log(f"{name}: built")
    for day in (1, 2, 3):
        log(f"   Day {day} coefficient on the 24-h AIFS term: C0 (absolute) {MOD[('C0', day)][0].coef_[0][jt]:+.3f}; R24 (ratio) {MOD[('R24', day)][0].coef_[0][jt]:+.3f}")

    fr = frame()
    imp_r, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = imp_r
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    T = {"official": y, "impact": imp, "v2w": yw.astype(float)}
    m3 = d13 & np.isfinite(P["C0"]) & np.isfinite(P["R24"])
    lat, lon = grid.LATS[df.iy.values], grid.LONS[df.ix.values]
    cape = np.full(len(df), np.nan); rr = np.full(len(df), np.nan)
    cape[fr.k.values] = fr.cape_max.to_numpy(float)
    with np.errstate(invalid="ignore"):
        rr[fr.k.values] = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
        cool = np.isin((df.valid // 100 % 100).to_numpy(), (10, 11, 12, 1, 2, 3, 4, 5))
        popD = m3 & (P["C0"] >= 0.40) & (aifs_mm >= 25.4) & (ratio < 1)
        popH = m3 & (ratio >= 1)
        popS = (m3 & (lat >= 31) & (lat <= 42) & (lon >= -117) & (lon <= -102) & (cape < 250) & (rr < 0.5) & cool
                & (P["C0"] >= 0.40))
    bss = lambda a, tn, mm: fit_v20.cat_table(a, T[tn], df, mm)
    Lm = grid.land_mask(); norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    u = np.load(C.PROCESSED / "ufvs_v2_masked.npz"); U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    evc = {}

    def pod(names, mask):
        hits = {n: 0 for n in names}; nev = 0
        for (v, d_), idx in df[mask].groupby(["valid", "day"]).indices.items():
            rows = np.flatnonzero(mask)[idx]
            if v not in evc:
                pp = ndi.gaussian_filter(np.where(Lm, U.get(int(v), np.zeros(Lm.shape, bool)).astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
                evc[v] = [near(e) for e in components(pp >= 0.40)]
            gs = {}
            for n in names:
                g = np.zeros(Lm.shape, bool)
                g[df.iy.values[rows], df.ix.values[rows]] = P[n][rows] >= 0.40
                gs[n] = g
            for e in evc[v]:
                nev += 1
                for n in names:
                    hits[n] += bool((gs[n] & e).any())
        return hits, nev

    hits, nev = pod(["C0", "R24", "DROP"], m3)
    res = {}
    for nm in ("R24", "DROP"):
        log(f"\n===== {nm} vs C0 (system-safe folds){'' if nm == 'R24' else ' - diagnostic, reported only'} =====")
        b = ni(bss(P[nm], "official", m3), bss(P["C0"], "official", m3), 0.0)
        br0, br1 = np.mean((P["C0"][m3] - y[m3]) ** 2), np.mean((P[nm][m3] - y[m3]) ** 2)
        r1 = b[0] > 0 and (1 - b[4]) >= 0.90 and br1 < br0
        log(f"(1) official fair BSS delta {b[0]:+.4f} (5/50/95% {b[1]:+.4f} / {b[2]:+.4f} / {b[3]:+.4f}); P(better) {1 - b[4]:.0%}; Brier {br0:.6f} -> {br1:.6f} -> {r1}")
        def gap(pop, label):
            g0, g1 = abs(P["C0"][pop].mean() - y[pop].mean()), abs(P[nm][pop].mean() - y[pop].mean())
            log(f"{label} n={int(pop.sum())} on {df.valid[pop].nunique()} days; observed {y[pop].mean():.3f}; C0 {P['C0'][pop].mean():.3f} -> {nm} "
                f"{P[nm][pop].mean():.3f} ({'down' if P[nm][pop].mean() < P['C0'][pop].mean() else 'up'}); |gap| {g0:.3f} -> {g1:.3f} -> {g1 <= g0}")
            return g1 <= g0
        r2 = gap(popD, "(2) D (C0 >= 40%, AIFS >= 1 in, ratio < 1):")
        dbd = {}
        for v, idx in df[popH].groupby("valid").indices.items():
            rows = np.flatnonzero(popH)[idx]
            dbd[v] = (np.sum((P[nm][rows] - y[rows]) ** 2 - (P["C0"][rows] - y[rows]) ** 2), len(rows))
        bd = bboot(dbd)
        pw = float(np.mean(bd > 0.001))
        r3 = pw < 0.80 and hits[nm] >= 0.98 * hits["C0"]
        log(f"(3) H (ratio >= 1): n={int(popH.sum())} on {df.valid[popH].nunique()} days; Brier {np.mean((P['C0'][popH] - y[popH]) ** 2):.5f} -> "
            f"{np.mean((P[nm][popH] - y[popH]) ** 2):.5f}; P(worse by > 0.001) {pw:.0%}; 40% event POD official {hits['C0']}/{nev} -> {hits[nm]}/{nev} -> {r3}")
        r4 = gap(popS, "(4) SW (section 73 population, C0 >= 40%):")
        r5 = True
        for tn in ("impact", "v2w"):
            bb = ni(bss(P[nm], tn, m3), bss(P["C0"], tn, m3), 0.001)
            r5 &= bb[4] < 0.80
            log(f"(5) {tn} fair BSS delta {bb[0]:+.4f}; P(delta < -0.001) {bb[4]:.0%} -> {bb[4] < 0.80}")
        for day in (1, 2, 3):
            md_ = m3 & (df.day == day).to_numpy()
            a0, a1 = bss(P["C0"], "official", md_), bss(P[nm], "official", md_)
            dl = (1 - a1.e.sum() / a1.ec.sum()) - (1 - a0.e.sum() / a0.ec.sum())
            r5 &= dl >= -0.002
            log(f"(5) Day {day} official fair BSS delta {dl:+.4f} -> {dl >= -0.002}")
        mh = m3 & (df.init >= fit_v12.HOLD_START).to_numpy()
        a0, a1 = bss(P["C0"], "official", mh), bss(P[nm], "official", mh)
        dh = (1 - a1.e.sum() / a1.ec.sum()) - (1 - a0.e.sum() / a0.ec.sum())
        r5 &= dh >= -0.001
        log(f"(5) held-back Jul-Oct 2026 official fair BSS delta {dh:+.4f} -> {dh >= -0.001}")
        res[nm] = r1 and r2 and r3 and r4 and r5
        log(f"{nm}: {'PASS' if res[nm] else 'FAIL'}  [(1) {r1} (2) {r2} (3) {r3} (4) {r4} (5) {r5}]")

    log("\nMechanism: mean contribution of the 24-h AIFS term (coef x value, logits), fit-period models:")
    for day in (1, 2, 3):
        dm = (df.day == day).to_numpy()
        for pn, pop in (("D", popD), ("H", popH)):
            q = pop & dm
            if q.any():
                c0 = MOD[("C0", day)][0].coef_[0][jt] * X[q, jt]
                c1 = MOD[("R24", day)][0].coef_[0][jt] * XR[q, jt]
                log(f"   Day {day} {pn} (n={int(q.sum())}): C0 {c0.mean():+.3f} -> R24 {c1.mean():+.3f}; forecast C0 {P['C0'][q].mean():.3f} -> R24 "
                    f"{P['R24'][q].mean():.3f}; observed {y[q].mean():.3f}")
    # 10/31 Dakotas replay (live inputs captured from the scratch rerun of the live v2.0)
    cap = os.environ.get("ERO_CAP3")
    if cap and os.path.exists(cap):
        Xl = np.load(cap)["X"]
        iy = int(np.argmin(abs(grid.LATS - 45.5))); ix = int(np.argmin(abs(grid.LONS + 96.0)))
        x = Xl[iy * grid.NX + ix].astype(float).copy()
        a_mm = np.expm1(x[jt]) * 25.4
        xr = x.copy(); xr[jt] = np.log1p(a_mm / ari[iy, ix])
        for nm, xx in (("C0", x), ("R24", xr)):
            lr, (cx, cy) = MOD[(nm, 3)]
            p = float(np.interp(lr.predict_proba(xx[None])[:, 1][0], cx, cy))
            log(f"   10/31 Day 3 Dakotas cell, fit-period {nm} model: {p:.3f} (24-h term {lr.coef_[0][jt] * xx[jt]:+.3f} logits; AIFS {a_mm / 25.4:.2f} in, "
                f"ARI {ari[iy, ix] / 25.4:.2f} in, ratio {a_mm / ari[iy, ix]:.2f})")
    log(f"\nVERDICT (primary candidate R24): {'PASS' if res['R24'] else 'FAIL - nothing changes'}")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
