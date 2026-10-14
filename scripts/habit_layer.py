"""Section 38: WPC-habit layer in Model B (rules: VALIDATION.md section 38).

H1 = P(WPC >= MRGL), H2 = P(WPC >= SLGT) per lead from our forecast field + setup (WPC 08Z history as labels only).
Trims on the deployed first guess: T1 (>= 15% with low H1 -> 0.14), T2 (>= 40% with low H2 -> 0.39); thresholds = the
largest values whose demoted fit-period cells verified (v2w) below 0.15 / 0.40.
    V2A_TAG=2run python -m scripts.habit_layer   -> output/habit_layer.txt, models/habit_layer.json (thresholds)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "habit_layer.txt"
MODEL = C.MODELS / "habit_layer.json"
GROUPS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
HIGH_TAU = {1: 0.4050632911392405, 3: 0.13307984790874525}
FIT_END = 20260630
PARAMS = dict(objective="binary", num_leaves=15, learning_rate=0.05, min_child_samples=50, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, verbose=-1, seed=0)
ROUNDS = 200


def lg(p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def deployed_base(fr, z, yw):
    """Out-of-sample deployed first-guess base: v2.0 + R-east (LOMO) + 36c West Oct-May map (LOMO, v2w labels)."""
    from scripts.lowrate_cal import CANDS, apply_map, corrected, fit_map, regime
    base = corrected(fr, len(z["p_v20"]), cands={"R-east": CANDS["R-east"]})["R-east"]
    q = fr.copy()
    q["label"] = yw[q.k.values]
    for day in (1, 2, 3):
        d = q[(q.day == day) & (q.p_v20 >= 0.05) & (q.region == "WEST") & q.month.isin(COOL)]
        d = d[regime(day, d).to_numpy()]
        mo = (d.valid // 100).to_numpy()
        for mm in np.unique(mo):
            tr, te = mo != mm, mo == mm
            a, b = fit_map(d.p_v20.values[tr], d.label.values[tr], d.valid.values[tr])
            base[d.k.values[te]] = apply_map(d.p_v20.values[te], a, b, True)
    return base


def context(fr, b):
    """Neighbourhood features from the base field of each (valid, day)."""
    L = grid.land_mask()
    nmax = np.zeros(len(fr), np.float32)
    share = np.zeros(len(fr), np.float32)
    n40 = np.zeros(len(fr), np.float32)
    for (v, d), idx in fr.groupby(["valid", "day"]).indices.items():
        g = np.zeros((grid.NY, grid.NX), np.float32)
        iy, ix = fr.iy.values[idx], fr.ix.values[idx]
        g[iy, ix] = b[idx]
        nmax[idx] = ndi.maximum_filter(g, size=5)[iy, ix]
        share[idx] = ndi.uniform_filter((g >= 0.15).astype(np.float32), size=7)[iy, ix]
        n40[idx] = np.log1p(((g >= 0.40) & L).sum())
    return nmax, share, n40


def design(day, g, b, nmax, share, n40, region, month):
    """Columns (same in backtest and live). g: mapping of input arrays."""
    n = len(b)
    f = lambda k: np.asarray(g[k], float) if k in g and g[k] is not None else np.full(n, np.nan)
    cols = [lg(b), lg(nmax), share, n40, np.sin(2 * np.pi * np.asarray(month) / 12), np.cos(2 * np.pi * np.asarray(month) / 12),
            np.log1p(f("ffg6") / 25.4), np.log1p(np.maximum(f("cape_max"), 0)) / 8, f("pwat_mean") / 50, f("peak_frac"),
            f("cl_speed") / 20]
    if day == 1:
        cols += [lg(np.nan_to_num(f("p_hrrr"), nan=0.05)), f("r_hrrr_pk1"), f("r_hrrr_pk3")]
    else:
        cols += [f("r_aifs_pk6"), f("r_ag_pk6")]
    cols += [(np.asarray(region) == r).astype(float) for r in GROUPS]
    return np.column_stack(cols).astype(np.float32)


def main():
    from scripts.early_detect import CACHE
    from scripts.ne_analogs import frame
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    lines = ["Section 38: WPC-habit layer in Model B (VALIDATION.md section 38)."]
    z = np.load(CACHE)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    base_full = deployed_base(fr, z, yw)
    b = base_full[fr.k.values]
    fr["b"], fr["yw"], fr["sev"] = b, yw[fr.k.values], z["sev"][fr.k.values]
    nmax, share, n40 = context(fr, b)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    wcat = np.full(len(fr), -1, np.int16)
    for (v, d), idx in fr.groupby(["valid", "day"]).indices.items():
        w = W.get((int(v), int(d)))
        if w is not None:
            wcat[idx] = w[fr.iy.values[idx], fr.ix.values[idx]]
    month_k = (fr.valid // 100).to_numpy()
    fit_m = (fr.init <= FIT_END).to_numpy()
    H = {"H1": np.full(len(fr), np.nan), "H2": np.full(len(fr), np.nan)}
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (b >= 0.05) & (wcat >= 0)
        X = design(day, fr, b, nmax, share, n40, fr.region.values, fr.month.values)
        for hn, lv in (("H1", 1), ("H2", 2)):
            y = (wcat >= lv).astype(int)
            for mo in np.unique(month_k[dm]):
                tr, te = dm & (month_k != mo), dm & (month_k == mo)
                bst = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), ROUNDS)
                H[hn][te] = bst.predict(X[te])
            lines.append(f"Day {day} {hn}: rows {dm.sum()}, WPC rate {y[dm].mean():.3f}, mean H {H[hn][dm].mean():.3f}")
        print(f"day {day} habit models done", flush=True)
    # thresholds on the fit period (truth v2w)
    grid_t = np.round(np.arange(0.0, 0.96, 0.01), 2)
    t1, t2 = {}, {}
    for day in (1, 2, 3):
        dd = fit_m & (fr.day == day).to_numpy()
        ex = (fr.sev.values >= HIGH_TAU[day]) if day in HIGH_TAU else np.zeros(len(fr), bool)
        for name, lo, hn, cap, tt in (("t1", 0.15, "H1", 0.15, t1), ("t2", 0.40, "H2", 0.40, t2)):
            elig = dd & (b >= lo) & np.isfinite(H[hn]) & (~ex if name == "t2" else True)
            best = 0.0
            for t in grid_t:
                dem = elig & (H[hn] < t)
                if dem.sum() and fr.yw.values[dem].mean() < cap:
                    best = float(t)
            tt[day] = best
            dem = elig & (H[hn] < best)
            lines.append(f"Day {day} {name} = {best:.2f}: fit-period demoted cells {dem.sum()} verify (v2w) {fr.yw.values[dem].mean() if dem.any() else float('nan'):.3f}"
                         f" of eligible {elig.sum()} ({fr.yw.values[elig].mean():.3f})")
    # trimmed arrays
    arrays = {"current": base_full}
    a1 = base_full.copy()
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (b >= 0.15) & np.isfinite(H["H1"]) & (H["H1"] < t1[day])
        a1[fr.k.values[dm]] = 0.14
    arrays["T1"] = a1
    a12 = a1.copy()
    for day in (1, 2, 3):
        ex = (fr.sev.values >= HIGH_TAU[day]) if day in HIGH_TAU else np.zeros(len(fr), bool)
        cur = a12[fr.k.values]
        dm = (fr.day == day).to_numpy() & (cur >= 0.40) & ~ex & np.isfinite(H["H2"]) & (H["H2"] < t2[day])
        a12[fr.k.values[dm]] = 0.39
    arrays["T1+T2"] = a12
    # cell-level reports
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    imp = np.zeros(len(fr), bool)
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[idx] = F[v][fr.iy.values[idx], fr.ix.values[idx]]
    fl = (fr.region == "SE").to_numpy() & (grid.LAT2D[fr.iy, fr.ix] <= 30.75) & (grid.LON2D[fr.iy, fr.ix] >= -87.6)
    nd = fr.valid.nunique()
    for nm, arr in arrays.items():
        a = arr[fr.k.values]
        for lv, thr, wc in (("SLGT+", 0.15, 2), ("MDT+", 0.40, 3)):
            m = (fr.day <= 3).to_numpy() & (a >= thr)
            mw = (fr.day <= 3).to_numpy() & (wcat >= wc)
            lines.append(f"{nm:6s} {lv:5s}: cells/day/lead {m.sum() / nd / 3:6.1f} (WPC {mw.sum() / nd / 3:5.1f}); v2w {fr.yw.values[m].mean():.3f}, "
                         f"official {fr.label.values[m].mean():.3f}, FFW {imp[m].mean():.3f}; FL {int((m & fl).sum())} cells, WEST {int((m & (fr.region == 'WEST').to_numpy()).sum())}")
    # builds
    paths = {}
    for nm, arr in arrays.items():
        paths[nm] = C.PROCESSED / f"early_detect_preds_s38_{nm.replace('+', 'p')}.npz"
        np.savez_compressed(paths[nm], **{**{k: z[k] for k in z.files}, "p_v20": arr})
    jobs = [(nm, paths[nm]) for nm in arrays]
    res = builds(jobs, "ufvs_v2w_masked")
    res_off = builds(jobs, "ufvs_v2_masked")
    pod = lambda R, nm: sum(R[nm][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(R[nm][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    for tn, R in (("v2w", res), ("official", res_off)):
        for nm in R:
            lines.append(f"{tn:8s} {nm:6s}: weighted CSI {R[nm][0]:.4f}; 40% event POD Days 1-3 {pod(R, nm):.3f}; Day-1 40%/70% hits "
                         f"{R[nm][1][('FG', 0.40, 1)][0]}/{R[nm][1][('FG', 0.70, 1)][0]}")
    # philosophy gap and systems (v2w)
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12r import group_of
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    gap = {nm: [0, 0] for nm in res}
    recs = []
    for v, g0 in res["current"][2].items():
        if v not in U:
            continue
        obs = U[v] & Lm
        near40 = grid.points_within(grid.LAT2D[obs], grid.LON2D[obs], km=40.0) & Lm if obs.any() else np.zeros_like(Lm)
        fg = {nm: (small_rule(res[nm][2][v]) if res[nm][2].get(v) is not None else None) for nm in res}
        w1 = W.get((v, 1))
        if w1 is not None:
            for nm in fg:
                if fg[nm] is not None:
                    m = (fg[nm] >= 0.25) & (w1 == 0) & Lm
                    gap[nm][0] += int(m.sum()); gap[nm][1] += int((m & near40).sum())
        pp = ndi.gaussian_filter(np.where(Lm, U[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        fc = {1: ({"FG-v20": g0},) if g0 is not None else None}
        for foot in systems_for(v, pp, fc, W):
            r = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(pp[foot].max())))
            for nm in fg:
                if fg[nm] is not None:
                    r[nm] = cat_of(float(fg[nm][foot].max()))
            recs.append(r)
    lines.append("Philosophy gap (Day-1 first guess >= 25% where WPC 08Z had no risk area): " +
                 ", ".join(f"{nm} {gap[nm][0]} cells ({gap[nm][1] / max(gap[nm][0], 1):.0%} verified v2w)" for nm in res))
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"\nSystems (Day 1, {len(sy)}, v2w): overshoot all / WEST / NE / SE / PLAINS; undershoot all; peak right")
    for nm in res:
        ov = lambda q: np.mean(q[nm] > q.obs)
        lines.append(f"   {nm:6s}: {ov(sy):.1%} / {ov(sy[sy.region == 'WEST']):.1%} / {ov(sy[sy.region == 'NE']):.1%} / "
                     f"{ov(sy[sy.region == 'SE']):.1%} / {ov(sy[sy.region == 'PLAINS']):.1%}; {np.mean(sy[nm] < sy.obs):.1%}; {np.mean(sy[nm] == sy.obs):.1%}")
    ok4 = {nm: True for nm in ("T1", "T1+T2")}
    lines.append("Peak right on systems observed SLGT+ by region (" + " / ".join(res) + "):")
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {nm: np.mean(q[nm] == q.obs) for nm in res}
        for nm in ok4:
            if pr["current"] - pr[nm] > max(0.05, 2 / len(q)):
                ok4[nm] = False
        lines.append(f"   {reg:7s} n={len(q):3d}: " + " / ".join(f"{pr[nm]:.0%}" for nm in res))
    verdict = {}
    for nm in ok4:
        r1 = res[nm][0] >= 0.99 * res["current"][0]
        r2 = pod(res, nm) >= 0.95 * pod(res, "current")
        r3 = gap[nm][0] <= 0.75 * gap["current"][0]
        verdict[nm] = r1 and r2 and r3 and ok4[nm]
        lines.append(f"{nm}: (1) CSI {res['current'][0]:.4f} -> {res[nm][0]:.4f} {r1}; (2) 40% POD {pod(res, 'current'):.3f} -> {pod(res, nm):.3f} {r2}; "
                     f"(3) gap {gap['current'][0]} -> {gap[nm][0]} {r3}; (4) peak-right {ok4[nm]} -> {'PASS' if verdict[nm] else 'FAIL'}")
    passing = [nm for nm in verdict if verdict[nm]]
    if passing:
        best = max(passing, key=lambda nm: res[nm][0])
        if len(passing) == 2 and abs(res["T1"][0] - res["T1+T2"][0]) < 0.0005:
            best = "T1"
        lines.append(f"\nVERDICT: adopt {best} (section 38)")
        MODEL.write_text(json.dumps({"candidate": best, "t1": {str(k): v for k, v in t1.items()},
                                     "t2": {str(k): v for k, v in t2.items()}, "params": PARAMS, "rounds": ROUNDS,
                                     "live": False}, indent=1))
    else:
        lines.append("\nVERDICT: no candidate passes; first guess unchanged (section 38)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
