"""Section 37: impact merit for MDT in the first guess (rules: VALIDATION.md section 37).

Impact truth = FFW polygons (data/processed/ffw_truth.npz) OR UFVS reports layers. Per-lead logistic impact model on
cells with base >= 15%, fitted leave-one-month-out; candidates A (region terms as fitted) and B (region terms set to
the national average). Gate: base >= 40% keeps its value only if P(impact) >= tau_d (fit-period match to WPC's MDT
impact rate), else 0.39; Model B HIGH candidates exempt. Base = v2.0 + R-east (deployed), out of sample.
    V2A_TAG=2run python -m scripts.impact_gate   -> output/impact_gate.txt, models/impact_gate.json (full-data fit)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid

REPORT = C.OUTPUT / "impact_gate.txt"
MODEL = C.MODELS / "impact_gate.json"
GROUPS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
HIGH_TAU = {1: 0.4050632911392405, 3: 0.13307984790874525}  # scripts/early_detect.gate
FIT_END = 20260630


def lg(p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def design(day, g, base, region):
    """Columns (same in backtest and live). g: mapping of input arrays; region: array of group names."""
    n = len(base)
    f = lambda k: np.asarray(g[k], float) if k in g and g[k] is not None else np.full(n, np.nan)
    cols = [lg(base), np.log1p(np.nan_to_num(f("ffg6"), nan=50.0) / 25.4), np.log1p(np.maximum(np.nan_to_num(f("cape_max")), 0)) / 8,
            np.nan_to_num(f("pwat_mean"), nan=25.0) / 50, np.nan_to_num(f("peak_frac")), np.nan_to_num(f("cl_speed"), nan=15.0) / 20]
    if day == 1:
        ph = f("p_hrrr")
        cols += [lg(np.nan_to_num(ph, nan=0.05)), np.clip(np.nan_to_num(f("r_hrrr_pk1")), 0, 5), np.clip(np.nan_to_num(f("r_hrrr_pk3")), 0, 5),
                 (~np.isfinite(ph)).astype(float)]
    else:
        ra, rg = f("r_aifs_pk6"), f("r_ag_pk6")
        cols += [np.clip(np.nan_to_num(ra), 0, 5), np.clip(np.nan_to_num(rg), 0, 5), (~np.isfinite(ra)).astype(float),
                 (~np.isfinite(rg)).astype(float)]
    cols += [(np.asarray(region) == r).astype(float) for r in GROUPS]
    return np.column_stack(cols)


def impact_labels(df):
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    r = np.load(C.PROCESSED / "ufvs_reports.npz")
    R = dict(zip(r["dates"].tolist(), r["obs"].astype(bool)))
    out = np.zeros(len(df), np.int8)
    ffw = np.zeros(len(df), bool)
    rep = np.zeros(len(df), bool)
    for v, idx in df.groupby("valid").indices.items():
        iy, ix = df.iy.values[idx], df.ix.values[idx]
        if v in F:
            ffw[idx] = F[v][iy, ix]
        if v in R:
            rep[idx] = R[v][iy, ix]
    out[:] = ffw | rep
    return out, ffw, rep


def wpc_rate(df, lab, day, months):
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    hit = n = 0
    q = df[(df.day == day) & months]
    for v, idx in q.groupby("valid").indices.items():
        w = W.get((int(v), day))
        if w is None:
            continue
        m = w[q.iy.values[idx], q.ix.values[idx]] >= 3
        hit += lab[q.index.values[idx]][m].sum()
        n += m.sum()
    return hit / max(n, 1), n


def main():
    from scripts.early_detect import CACHE
    from scripts.lowrate_cal import CANDS, corrected
    from scripts.ne_analogs import frame
    from scripts.truth_v2w import builds
    lines = ["Section 37: impact merit for MDT (VALIDATION.md section 37)."]
    z = np.load(CACHE)
    n_all = len(z["p_v20"])
    fr = frame()
    base_full = corrected(fr, n_all, cands={"R-east": CANDS["R-east"]})["R-east"]
    fr["base"] = base_full[fr.k.values]
    fr["sev"] = z["sev"][fr.k.values]
    lab, ffw, rep = impact_labels(fr)
    fr["imp"], fr["ffw"], fr["rep"] = lab, ffw, rep
    fit_m = (fr.init <= FIT_END).to_numpy()
    hold_m = ~fit_m
    month = (fr.valid // 100).to_numpy()
    P = {"A": np.full(len(fr), np.nan), "B": np.full(len(fr), np.nan)}
    full = {}
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (fr.base >= 0.15).to_numpy()
        X = design(day, fr, fr.base.values, fr.region.values)
        y = fr.imp.values
        ng = len(GROUPS)
        for mo in np.unique(month[dm]):
            tr, te = dm & (month != mo), dm & (month == mo)
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
            P["A"][te] = lr.predict_proba(X[te])[:, 1]
            Xb = X[te].copy()
            Xb[:, -ng:] = X[tr][:, -ng:].mean(0)  # cell-weighted national average office
            P["B"][te] = lr.predict_proba(Xb)[:, 1]
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[dm], y[dm])
        full[str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                          "region_mean": [float(v) for v in X[dm][:, -ng:].mean(0)]}
        lines.append(f"Day {day}: impact-model rows {dm.sum()}, impact rate {y[dm].mean():.3f}; full-data coef "
                     + ", ".join(f"{c:+.2f}" for c in lr.coef_[0]))
    # thresholds: match WPC's fit-period MDT impact rate per lead
    tau = {}
    for day in (1, 2, 3):
        wr, wn = wpc_rate(fr, fr.imp.values, day, fit_m)
        m = fit_m & (fr.day == day).to_numpy() & (fr.base >= 0.40).to_numpy()
        exempt = (fr.sev.values >= HIGH_TAU.get(day, 9)) if day in HIGH_TAU else np.zeros(len(fr), bool)
        tau[day] = {}
        for c in P:
            cand = m & ~exempt
            best = None
            for t in np.linspace(0.0, 0.9, 181):
                keep = cand & (P[c] >= t)
                if keep.sum() == 0:
                    break
                if fr.imp.values[keep].mean() >= wr:
                    best = float(t)
                    break
            tau[day][c] = best if best is not None else 0.9
        base_rate = fr.imp.values[m].mean()
        lines.append(f"Day {day}: WPC fit-period MDT impact rate {wr:.3f} (n={wn}); ours ungated {base_rate:.3f}; tau A {tau[day]['A']:.3f}, B {tau[day]['B']:.3f}")
    # gated arrays (full cache length)
    G = {"current": base_full.copy()}
    for c in P:
        g = base_full.copy()
        for day in (1, 2, 3):
            m = (fr.day == day).to_numpy() & (fr.base >= 0.40).to_numpy()
            exempt = (fr.sev.values >= HIGH_TAU[day]) if day in HIGH_TAU else np.zeros(len(fr), bool)
            drop = m & ~exempt & (P[c] < tau[day][c])
            g[fr.k.values[drop]] = 0.39
        G[c] = g
    # rule 1 and reports: held-back MDT impact rates
    imp_rate = {}
    for nm in G:
        gg = G[nm][fr.k.values]
        for per, pm in (("fit", fit_m), ("held-back", hold_m)):
            m = pm & (fr.day <= 3).to_numpy() & (gg >= 0.40)
            imp_rate[(nm, per)] = fr.imp.values[m].mean()
            nd = fr[pm].valid.nunique()
            fl = m & (fr.region == "SE").to_numpy() & (grid.LAT2D[fr.iy, fr.ix] <= 30.75) & (grid.LON2D[fr.iy, fr.ix] >= -87.6)
            lines.append(f"{nm:8s} {per:9s}: MDT+ cells/day (Days 1-3 pooled) {m.sum() / max(nd, 1) / 3:.1f}; impact {fr.imp.values[m].mean():.3f} "
                         f"(FFW {fr.ffw.values[m].mean():.3f}, reports {fr.rep.values[m].mean():.3f}, UFVS {fr.label.values[m].mean():.3f}); "
                         f"FL cells {fl.sum()} impact {fr.imp.values[fl].mean() if fl.any() else float('nan'):.3f}")
    for d in (1, 2, 3):
        wr, wn = wpc_rate(fr, fr.imp.values, d, hold_m)
        lines.append(f"   WPC held-back Day {d} MDT impact rate {wr:.3f} (n={wn})")
    # first-guess builds on official truth
    paths = {}
    for nm, g in G.items():
        paths[nm] = C.PROCESSED / f"early_detect_preds_s37_{nm}.npz"
        np.savez_compressed(paths[nm], **{**{k: z[k] for k in z.files}, "p_v20": g})
    res = builds([(nm, paths[nm]) for nm in G], "ufvs_v2_masked")
    pod40 = {nm: sum(res[nm][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(res[nm][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
             for nm in res}
    for nm in res:
        lines.append(f"{nm:8s}: weighted event CSI {res[nm][0]:.4f}; 40% event POD Days 1-3 {pod40[nm]:.3f}; Day-1 40%/70% hits "
                     f"{res[nm][1][('FG', 0.40, 1)][0]}/{res[nm][1][('FG', 0.70, 1)][0]}")
    # systems (rule 4)
    from scipy import ndimage as ndi
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12r import group_of
    from scripts.report_data import PP_SIGMA
    from scripts.system_scorecard import cat_of, systems_for
    u = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs = []
    for v, g0 in res["current"][2].items():
        if v not in U:
            continue
        pp = ndi.gaussian_filter(np.where(Lm, U[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        fc = {1: ({"FG-v20": g0},) if g0 is not None else None}
        for foot in systems_for(v, pp, fc, W):
            r = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(pp[foot].max())))
            for nm in res:
                g = res[nm][2].get(v)
                if g is not None:
                    r[nm] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(r)
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"\nSystems (Day 1, {len(sy)}, official): overshoot all; peak right")
    for nm in res:
        lines.append(f"   {nm:8s}: {np.mean(sy[nm] > sy.obs):.1%}; {np.mean(sy[nm] == sy.obs):.1%}")
    ok4 = {c: True for c in P}
    lines.append("Peak right on systems observed SLGT+ by region (current / A / B):")
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {nm: np.mean(q[nm] == q.obs) for nm in res}
        for c in P:
            if pr["current"] - pr[c] > max(0.05, 2 / len(q)):
                ok4[c] = False
        lines.append(f"   {reg:7s} n={len(q):3d}: " + " / ".join(f"{pr[nm]:.0%}" for nm in res))
    verdict = {}
    for c in P:
        r1 = imp_rate[(c, "held-back")] - imp_rate[("current", "held-back")] >= 0.05
        r2 = res[c][0] >= 0.98 * res["current"][0]
        r3 = pod40[c] >= 0.90 * pod40["current"]
        verdict[c] = r1 and r2 and r3 and ok4[c]
        lines.append(f"{c}: (1) held-back MDT impact {imp_rate[('current', 'held-back')]:.3f} -> {imp_rate[(c, 'held-back')]:.3f} {r1}; "
                     f"(2) CSI {res['current'][0]:.4f} -> {res[c][0]:.4f} {r2}; (3) 40% POD {pod40['current']:.3f} -> {pod40[c]:.3f} {r3}; "
                     f"(4) regional peak-right {ok4[c]} -> {'PASS' if verdict[c] else 'FAIL'}")
    passing = [c for c in P if verdict[c]]
    if passing:
        best = "B" if "B" in passing else "A"
        if len(passing) == 2 and imp_rate[("A", "held-back")] - imp_rate[("B", "held-back")] >= 0.03:
            best = "A"
        lines.append(f"\nVERDICT: adopt {best} (section 37)")
        MODEL.write_text(json.dumps({"candidate": best, "tau": {str(d): tau[d][best] for d in tau}, "days": full,
                                     "groups": list(GROUPS), "high_tau": {str(k): v for k, v in HIGH_TAU.items()},
                                     "live": False}, indent=1))
    else:
        lines.append("\nVERDICT: no candidate passes; first guess unchanged (section 37)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
