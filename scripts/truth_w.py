"""Section 43: WPC-weighted truth (practically-perfect weights) and the v2.0 refit (rules: VALIDATION.md section 43).

Truth W per cell and ERO day, values {0, 0.5, 1}: 1 if a report layer hits the cell (UFVS 40-km rasterization), else
0.5 if the masked Stage IV layers hit it (truth v2w: WEST Oct-May ARI-only already removed), else 0.
  W-eq   : LSR flash, LSR regular flood and USGS all weight 1 (WPC configuration)
  W-flash: LSR regular flood weight 0.5 (flood vs flash caveat)
Refit: v2.0 stack with soft labels (fractional rows split into weighted y=1 / y=0 rows), same folds/seeds; first guess
= refit + R-east + 36c West map (soft-label maps, LOMO on the refit's predictions) + HIGH gate + small-area rule.
    V2A_TAG=2run python -m scripts.truth_w build   -> data/processed/truth_w_eq.npz, truth_w_flash.npz
    V2A_TAG=2run python -m scripts.truth_w         -> output/truth_w.txt
"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ero import config as C, grid, ufvs

REPORT = C.OUTPUT / "truth_w.txt"
OUTS = {"W-eq": C.PROCESSED / "truth_w_eq.npz", "W-flash": C.PROCESSED / "truth_w_flash.npz"}
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def _reports(v):
    d = dt.datetime.strptime(str(v), "%Y%m%d").date()
    fl = ufvs._rasterize_day(d, ["LSRFLASH", "USGS"])
    rg = ufvs._rasterize_day(d, ["LSRREG"])
    z = np.zeros((grid.NY, grid.NX), bool)
    return v, (fl if fl is not None else z), (rg if rg is not None else z)


def build():
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    dates, st = u["dates"], u["obs"].astype(bool)
    with ProcessPoolExecutor(6) as ex:
        rep = {v: (f, r) for v, f, r in ex.map(_reports, dates.tolist(), chunksize=8)}
    weq = np.zeros(st.shape, np.float32)
    wfl = np.zeros(st.shape, np.float32)
    for k, v in enumerate(dates.tolist()):
        f, r = rep[v]
        weq[k] = np.where(f | r, 1.0, np.where(st[k], 0.5, 0.0))
        wfl[k] = np.where(f, 1.0, np.where(r | st[k], 0.5, 0.0))
    np.savez_compressed(OUTS["W-eq"], dates=dates, obs=weq)
    np.savez_compressed(OUTS["W-flash"], dates=dates, obs=wfl)
    L = grid.land_mask()
    print(f"W-eq: cells 1 {int((weq[:, L] == 1).sum())}, 0.5 {int((weq[:, L] == 0.5).sum())}; "
          f"W-flash: 1 {int((wfl[:, L] == 1).sum())}, 0.5 {int((wfl[:, L] == 0.5).sum())}")


def labels(name, z):
    w = np.load(OUTS[name])
    Wd = dict(zip(w["dates"].tolist(), w["obs"]))
    y = np.zeros(len(z["valid"]), np.float32)
    for v in np.unique(z["valid"]):
        idx = np.where(z["valid"] == v)[0]
        y[idx] = Wd[int(v)][z["iy"][idx], z["ix"][idx]]
    return y


def soft_fit(c=1.0):
    """Logistic fit on soft labels: rows with y > 0 enter as (y=1, w=y) and (y=0, w=1-y); pure zeros subsampled as
    in stack_alternatives.lr_fit (500k, reweighted), same rng."""
    from sklearn.linear_model import LogisticRegression
    from scripts import fit_v12

    def f(X, y):
        pos = np.where(y > 0)[0]
        neg = np.where(y == 0)[0]
        n = min(len(neg), 500_000)
        negk = fit_v12.rng.choice(neg, size=n, replace=False)
        Xs = np.vstack([X[pos], X[pos], X[negk]])
        ys = np.concatenate([np.ones(len(pos)), np.zeros(len(pos)), np.zeros(n)])
        ws = np.concatenate([y[pos], 1 - y[pos], np.full(n, len(neg) / n)])
        keep = ws > 0
        return LogisticRegression(C=c, max_iter=1000).fit(Xs[keep], ys[keep], sample_weight=ws[keep])
    return f


def soft_fit_map(p, y, valid):
    """lowrate_cal.fit_map with soft labels."""
    from sklearn.linear_model import LogisticRegression
    from scripts.lowrate_cal import K, lg
    if len(p) < 50 or y.sum() < 3:
        return 0.0, 1.0
    x = lg(p)[:, None]
    Xs = np.vstack([x, x])
    ys = np.concatenate([np.ones(len(p)), np.zeros(len(p))])
    ws = np.concatenate([y, 1 - y])
    keep = ws > 0
    lr = LogisticRegression(C=1e4).fit(Xs[keep], ys[keep], sample_weight=ws[keep])
    s = len(np.unique(valid)) / (len(np.unique(valid)) + K)
    return float(lr.intercept_[0] * s), float(1 + (lr.coef_[0, 0] - 1) * s)


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20, lowrate_cal
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.habit_layer import deployed_base
    from scripts.impact_gate import impact_labels
    from scripts.inputs_ds import with_maps
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 43: WPC-weighted truth and the v2.0 refit (VALIDATION.md section 43)."]
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    fr = frame()
    cur = deployed_base(fr, z, yw)
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    m3 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    fit_v20.fit = soft_fit(1.0)
    arrays, Y = {"current": cur}, {}
    orig_map = lowrate_cal.fit_map
    VARIANTS = ("W-eq",)  # W-flash withdrawn before results (LSRFLASH == USGS in WPC's feed; VALIDATION.md section 43)
    for nm in VARIANTS:
        y = labels(nm, z).astype(float)
        Y[nm] = y
        p = np.full(len(df), np.nan)
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            pp, _, _, _ = fit_v20.preds(X20, y, df, day, True)
            m = (df.day == day).to_numpy()
            p[m] = pp[m]
        lowrate_cal.fit_map = soft_fit_map
        try:
            arrays[nm] = with_maps(fr, np.where(np.isfinite(p), p, z["p_v20"]), y)
        finally:
            lowrate_cal.fit_map = orig_map
        lines.append(f"{nm}: label mean {y[m3].mean():.4f} (v2w {yw[m3].mean():.4f}, official {yo[m3].mean():.4f})")
        print(f"{nm} done", flush=True)
    ok1, ok2, impb = {}, {}, {}
    for nm in VARIANTS:
        for tn, y in ((nm, Y[nm]), ("impact", imp), ("official", yo), ("v2w", yw)):
            T0, T1 = fit_v20.cat_table(cur, y, df, m3), fit_v20.cat_table(arrays[nm], y, df, m3)
            pw = p_worse(T1, T0)
            lines.append(f"{nm} fair BSS on {tn:8s}: current {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {pw:.0%})")
            if tn == nm:
                ok1[nm] = bss(T1) >= bss(T0) and not pw >= 0.8
            if tn == "impact":
                ok2[nm] = not (bss(T1) < bss(T0) - 0.001 and pw >= 0.8)
                impb[nm] = bss(T1)
        a = arrays[nm]
        lines.append(f"   cells >= 15% / >= 40% per day-lead: current {(cur[m3] >= .15).sum() / m3.sum() * 6307:.1f} / {(cur[m3] >= .4).sum() / m3.sum() * 6307:.1f}"
                     f" -> {nm} {(a[m3] >= .15).sum() / m3.sum() * 6307:.1f} / {(a[m3] >= .4).sum() / m3.sum() * 6307:.1f}")
    paths = {}
    for k, arr in arrays.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s43_{k.replace('-', '_')}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": arr})
    jobs = [(k, p) for k, p in paths.items()]
    res = builds(jobs, "ufvs_v2_masked")
    resw = builds(jobs, "ufvs_v2w_masked")
    pod = lambda R, k: sum(R[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(R[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    for tn, R in (("official", res), ("v2w", resw)):
        lines.append(f"{tn:8s}: weighted CSI " + ", ".join(f"{k} {R[k][0]:.4f}" for k in R) + "; 40% POD " + ", ".join(f"{k} {pod(R, k):.3f}" for k in R))
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    Ub = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs = []
    for v, g0 in resw["current"][2].items():
        if v not in Ub:
            continue
        ppf = ndi.gaussian_filter(np.where(Lm, Ub[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        fc = {1: ({"FG-v20": g0},) if g0 is not None else None}
        for foot in systems_for(v, ppf, fc, W):
            rr = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(ppf[foot].max())))
            for k in resw:
                g = resw[k][2].get(v)
                if g is not None:
                    rr[k] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(rr)
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"Systems (Day 1, {len(sy)}, v2w): overshoot / peak right: " +
                 ", ".join(f"{k} {np.mean(sy[k] > sy.obs):.1%} / {np.mean(sy[k] == sy.obs):.1%}" for k in resw))
    ok5 = {k: True for k in VARIANTS}
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in resw}
        for k in ok5:
            if pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                ok5[k] = False
        lines.append(f"   {reg:7s} n={len(q):3d}: peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in resw))
    verdict = {}
    for k in VARIANTS:
        r3 = res[k][0] >= 0.97 * res["current"][0]
        r4 = pod(res, k) >= 0.95 * pod(res, "current")
        verdict[k] = ok1[k] and ok2[k] and r3 and r4 and ok5[k]
        lines.append(f"{k}: (1) own-truth fair BSS {ok1[k]}; (2) impact {ok2[k]}; (3) official CSI {r3}; (4) official 40% POD {r4}; "
                     f"(5) peak-right {ok5[k]} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in verdict if verdict[k]]
    if passing:
        best = max(passing, key=lambda k: impb[k])
        lines.append(f"\nVERDICT: adopt the {best} refit (section 43)")
    else:
        lines.append("\nVERDICT: not adopted; nothing changes (section 43)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else main()
