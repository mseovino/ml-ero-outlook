"""Section 76: ensemble FFG / 5-yr ARI exceedance fractions as v2.0 stack inputs (Layer 1; rules: VALIDATION.md
section 76). Evaluation only.
    V2A_TAG=2run python -m scripts.ens76   -> output/ens76.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "ens76.txt"
FEATS = C.PROCESSED / "ens76_features.npz"
EMBARGO = 10
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def ari_cells():
    """Cell 5-yr ARI thresholds (mm): 25th percentile of the Stage IV points inside each 0.5-deg cell."""
    z = np.load(C.PROCESSED / "stage4" / "ari5_empirical_forward_fit20240531.npz")
    h = np.load(C.PROCESSED / "stage4" / "hrap_latlon.npz")
    lat, lon = h["lat"].ravel(), h["lon"].ravel()
    lon = np.where(lon > 180, lon - 360, lon)
    iy = np.rint((lat - grid.LATS[0]) / (grid.LATS[1] - grid.LATS[0])).astype(int)
    ix = np.rint((lon - grid.LONS[0]) / (grid.LONS[1] - grid.LONS[0])).astype(int)
    ok = (iy >= 0) & (iy < grid.NY) & (ix >= 0) & (ix < grid.NX)
    out = {}
    for name in ("q6", "q24"):
        q = z[name].ravel().astype(float)
        g = np.full((grid.NY, grid.NX), np.nan)
        m = ok & np.isfinite(q) & (q > 0)
        cell = iy[m] * grid.NX + ix[m]
        order = np.argsort(cell)
        cs, qs = cell[order], q[m][order]
        starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        ends = np.r_[starts[1:], len(cs)]
        for s, e in zip(starts, ends):
            g.flat[cs[s]] = np.percentile(qs[s:e], 25)
        out[name] = g
    return out


def build(df):
    """Feature rows aligned with df: logit-smoothed shares (f_ffg, f_ari6, f_ari24) and the raw f_ffg count/valid."""
    from scripts import fit_v20
    A = ari_cells()
    F = np.zeros((len(df), 3), np.float32)
    cnt = np.full(len(df), -1, np.int16)
    nval = np.zeros(len(df), np.int16)
    v20_dir = C.PROCESSED / f"v20_inputs{fit_v20.SFX}"
    lg = lambda c, n: np.log((c + 0.5) / (n + 1 - c - 0.5 + 1e-9))
    for init, idx in df.groupby("init").indices.items():
        sub = df.iloc[idx]
        pa = C.DATA / "ai" / f"aigefs_{init}00.npz"
        pv = v20_dir / f"{init}.npz"
        ag = np.load(pa) if pa.exists() else None
        vv = np.load(pv) if pv.exists() else None
        for day, j in sub.groupby("day").indices.items():
            rows = idx[j]
            if day > 3:
                continue
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            c3 = np.zeros((len(rows), 3)); nv = np.zeros(len(rows))
            if ag is not None:
                fh = list(ag["fhrs"])
                need = [12 + 24 * (day - 1) + h for h in (6, 12, 18, 24)]
                if all(h in fh for h in need):
                    m = ag["mem_apcp"][:, [fh.index(h) for h in need]][:, :, iy, ix].astype(float)  # members x 4 x rows
                    valid = np.isfinite(m).all(1)
                    pk = np.where(valid, np.nanmax(m, 1), np.nan)
                    tot = np.where(valid, np.nansum(m, 1), np.nan)
                    nv = valid.sum(0)
                    ffg = vv[f"{day}_ffg6"][iy, ix].astype(float) if vv is not None and f"{day}_ffg6" in vv.files else np.full(len(rows), np.nan)
                    with np.errstate(invalid="ignore"):
                        c3[:, 0] = np.where(np.isfinite(ffg), (pk >= ffg[None]).sum(0), 0)
                        c3[:, 1] = np.where(np.isfinite(A["q6"][iy, ix]), (pk >= A["q6"][iy, ix][None]).sum(0), 0)
                        c3[:, 2] = np.where(np.isfinite(A["q24"][iy, ix]), (tot >= A["q24"][iy, ix][None]).sum(0), 0)
                    cnt[rows] = np.where(np.isfinite(ffg), c3[:, 0], -1)
                    nval[rows] = nv
            F[rows] = lg(c3, nv[:, None]).astype(np.float32)
    return F, cnt, nval


def preds_embargo(X, y, df, day, fit, capped_map):
    """fit_v20.preds with system-safe folds: +/- EMBARGO-day buffer around each held-out fit-period month; the
    held-back model drops the last EMBARGO days before HOLD_START."""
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
    p[hp] = np.interp(fit(X[trh], y[trh]).predict_proba(X[hp])[:, 1], cx, cy)
    return p


def bboot(diff_by_day, n=2000, seed=76):
    days = np.sort(np.array(list(diff_by_day)))
    bl = [days[i:i + 14] for i in range(0, len(days), 14)]
    s = np.array([sum(diff_by_day[d][0] for d in b) for b in bl]); w = np.array([sum(diff_by_day[d][1] for d in b) for b in bl])
    pick = np.random.default_rng(seed).integers(0, len(bl), (n, len(bl)))
    return s[pick].sum(1) / np.maximum(w[pick].sum(1), 1)


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.cap71 import ni
    from scripts.early_detect import CACHE, components, near
    from scripts.fit_v12_addons import addon_matrix
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.support72 import regime_of
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 76: ensemble FFG / 5-yr ARI exceedance inputs (VALIDATION.md section 76). Evaluation only.")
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
    if FEATS.exists():
        f = np.load(FEATS); Fe, cnt, nval = f["F"], f["cnt"], f["nval"]
    else:
        Fe, cnt, nval = build(df)
        np.savez_compressed(FEATS, F=Fe, cnt=cnt, nval=nval)
    d13 = (df.day <= 3).to_numpy()
    log(f"features: Days 1-3 rows {int(d13.sum())}; with AIGEFS members {int((d13 & (nval > 0)).sum())}; "
        f"f_ffg count 0 on {np.mean(cnt[d13 & (cnt >= 0)] == 0):.1%} of rows with FFG; mean shares ffg/ari6/ari24 (rows with members) "
        + " / ".join(f"{np.mean(1 / (1 + np.exp(-Fe[d13 & (nval > 0), j]))):.4f}" for j in range(3)))

    # reproduction: C0 with the original folds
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

    P = {}
    for name, Xm in (("C0", X), ("FA", np.hstack([X, Fe])), ("F", np.hstack([X, Fe[:, :1]]))):
        out = np.full(len(df), np.nan)
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            p = preds_embargo(Xm, y, df, day, fit_v20.fit, fit_v20.capped_map)
            m = (df.day == day).to_numpy() & np.isfinite(z["p_v20"])
            out[m] = p[m]
        P[name] = out
        log(f"{name}: built")
    for day in (1, 2, 3):
        dd = (df.day == day).to_numpy() & (df.init <= fit_v12.FIT_END).to_numpy()
        fit_v12.rng = np.random.default_rng(0)
        lr = fit_v20.fit(np.hstack([X, Fe])[dd], y[dd])
        log(f"   FA Day {day} fit-period coefficients (f_ffg, f_ari6, f_ari24): " + ", ".join(f"{c:+.3f}" for c in lr.coef_[0][-3:]))

    # truths and masks
    fr = frame()
    imp_r, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = imp_r
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    m3 = d13 & np.isfinite(P["C0"]) & np.isfinite(P["FA"])
    T = {"official": y, "impact": imp, "v2w": yw.astype(float)}

    def bss_tab(a, tn, mm):
        return fit_v20.cat_table(a, T[tn], df, mm)

    res = {}
    for nm in ("FA", "F"):
        log(f"\n===== {nm} vs C0 (system-safe folds) =====")
        t0, t1 = bss_tab(P["C0"], "official", m3), bss_tab(P[nm], "official", m3)
        b = ni(t1, t0, 0.0)
        br0, br1 = np.mean((P["C0"][m3] - y[m3]) ** 2), np.mean((P[nm][m3] - y[m3]) ** 2)
        r1 = b[0] > 0 and (1 - b[4]) >= 0.90 and br1 < br0
        log(f"(1) official fair BSS delta {b[0]:+.4f} (5/50/95% {b[1]:+.4f} / {b[2]:+.4f} / {b[3]:+.4f}); P(better) {1 - b[4]:.0%}; "
            f"Brier {br0:.6f} -> {br1:.6f} -> {r1}")
        zr = m3 & (P["C0"] >= 0.40) & (cnt == 0)
        g0, g1 = abs(P["C0"][zr].mean() - y[zr].mean()), abs(P[nm][zr].mean() - y[zr].mean())
        r2 = bool(zr.any() and g1 < g0)
        log(f"(2) C0 >= 40% & no member reaching FFG: n={int(zr.sum())} on {df.valid[zr].nunique()} days; observed {y[zr].mean():.3f}; "
            f"C0 {P['C0'][zr].mean():.3f} -> {nm} {P[nm][zr].mean():.3f}; |gap| {g0:.3f} -> {g1:.3f} -> {r2}")
        hi_ = m3 & (cnt >= 0) & (nval > 0) & (cnt / np.maximum(nval, 1) >= 0.2)
        dbd = {}
        for v, idx in df[hi_].groupby("valid").indices.items():
            rows = np.flatnonzero(hi_)[idx]
            dbd[v] = (np.sum((P[nm][rows] - y[rows]) ** 2 - (P["C0"][rows] - y[rows]) ** 2), len(rows))
        bd = bboot(dbd)
        pw = float(np.mean(bd > 0.001))
        log(f"(3a) rows with f_ffg >= 0.2: n={int(hi_.sum())}; Brier {np.mean((P['C0'][hi_] - y[hi_]) ** 2):.5f} -> {np.mean((P[nm][hi_] - y[hi_]) ** 2):.5f}; "
            f"P(worse by > 0.001) {pw:.0%}")
        # 40% event POD (official), events as section 74
        Lm = grid.land_mask(); norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
        u = np.load(C.PROCESSED / "ufvs_v2_masked.npz"); U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
        hits = {"C0": 0, nm: 0}; n_ev = 0
        sub = df[m3]
        evc = {}
        for (v, dd_), idx in sub.groupby(["valid", "day"]).indices.items():
            rows = np.flatnonzero(m3)[idx]
            if v not in evc:
                pp = ndi.gaussian_filter(np.where(Lm, U.get(int(v), np.zeros(Lm.shape, bool)).astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
                evc[v] = [near(e) for e in components(pp >= 0.40)]
            gs = {}
            for kname in ("C0", nm):
                g = np.zeros(Lm.shape, bool)
                g[df.iy.values[rows], df.ix.values[rows]] = P[kname][rows] >= 0.40
                gs[kname] = g
            for e in evc[v]:
                n_ev += 1
                for kname in gs:
                    hits[kname] += bool((gs[kname] & e).any())
        r3 = pw < 0.80 and hits[nm] >= 0.98 * hits["C0"]
        log(f"(3b) 40% event POD official: C0 {hits['C0']}/{n_ev} -> {nm} {hits[nm]}/{n_ev} ({hits[nm] / max(hits['C0'], 1):.3f} x) -> (3) {r3}")
        r4 = True
        for tn in ("impact", "v2w"):
            bb = ni(bss_tab(P[nm], tn, m3), bss_tab(P["C0"], tn, m3), 0.001)
            ok = bb[4] < 0.80
            r4 &= ok
            log(f"(4) {tn} fair BSS delta {bb[0]:+.4f}; P(delta < -0.001) {bb[4]:.0%} -> {ok}")
        for day in (1, 2, 3):
            md_ = m3 & (df.day == day).to_numpy()
            a0, a1 = bss_tab(P["C0"], "official", md_), bss_tab(P[nm], "official", md_)
            dl = (1 - a1.e.sum() / a1.ec.sum()) - (1 - a0.e.sum() / a0.ec.sum())
            ok = dl >= -0.002
            r4 &= ok
            log(f"(4) Day {day} official fair BSS delta {dl:+.4f} -> {ok}")
        mh = m3 & (df.init >= fit_v12.HOLD_START).to_numpy()
        a0, a1 = bss_tab(P["C0"], "official", mh), bss_tab(P[nm], "official", mh)
        dh = (1 - a1.e.sum() / a1.ec.sum()) - (1 - a0.e.sum() / a0.ec.sum())
        r4 &= dh >= 0
        log(f"(4) held-back Jul-Oct 2026 official fair BSS delta {dh:+.4f} -> {dh >= 0}")
        res[nm] = r1 and r2 and r3 and r4
        log(f"{nm}: {'PASS' if res[nm] else 'FAIL'}  [(1) {r1} (2) {r2} (3) {r3} (4) {r4}]" + ("" if nm == "FA" else "  (ablation, reported only)"))

        # reported: regime R 40%+ reliability, boxes
        rows_fr = fr.k.values
        cape = np.full(len(df), np.nan); ratio = np.full(len(df), np.nan)
        cape[rows_fr] = fr.cape_max.to_numpy(float)
        with np.errstate(invalid="ignore"):
            ratio[rows_fr] = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
        rg = regime_of(cape, ratio)
        lat, lon = grid.LATS[df.iy.values], grid.LONS[df.ix.values]
        for bn, bm in (("CONUS", np.ones(len(df), bool)),
                       ("interior SW", (lat >= 31) & (lat <= 42) & (lon >= -117) & (lon <= -102)),
                       ("north-central", (lat >= 40) & (lat <= 49) & (lon >= -104) & (lon <= -89))):
            mm = m3 & bm & (rg == "R") & (P["C0"] >= 0.40)
            if mm.any():
                log(f"   reported R & C0 >= 40% {bn}: n={int(mm.sum())} days {df.valid[mm].nunique()}: observed {y[mm].mean():.3f}; "
                    f"C0 {P['C0'][mm].mean():.3f} -> {nm} {P[nm][mm].mean():.3f}")
    log(f"\nVERDICT (primary candidate FA): {'PASS' if res['FA'] else 'FAIL - nothing changes'}")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
