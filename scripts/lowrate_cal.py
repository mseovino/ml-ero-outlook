"""Section 35: low-rate regional recalibration of the first-guess base (rules in VALIDATION.md section 35).

Per lead (Days 1-3) and region group, a shrunk Platt map on low-rate regime cells, fitted leave-one-month-out over
all months and applied to the cached out-of-sample v2.0. Candidates R-east (NE/SE/MDWST, lower only) and R-all.
Fair BSS vs v2.0, then each as first-guess base (HIGH gate + small-area rule): event + system scorecards.
    V2A_TAG=2run python -m scripts.lowrate_cal   -> output/lowrate_cal.txt, models/lowrate_cal.json (full-data maps)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid

REPORT = C.OUTPUT / "lowrate_cal.txt"
MAPS = C.MODELS / "lowrate_cal.json"
GROUPS, EAST, K = ("NE", "SE", "MDWST", "PLAINS", "WEST"), ("NE", "SE", "MDWST"), 30
CANDS = {"R-east": EAST, "R-all": GROUPS}


def lg(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def sg(x):
    return 1 / (1 + np.exp(-x))


def regime(day, g, partial=False):
    """Low-rate regime from a getter-like mapping (DataFrame columns or live grids). NaN -> False (unchanged).
    partial=True (live only, 2026-10-21 fix): on Days 2-3 an AI rate input that is missing (NaN) is ignored when the
    other one is present, so one missing feed (e.g. NOAA's AIGEFS not produced) no longer switches the maps off.
    Backtests keep partial=False, so recorded results are unchanged; with both inputs present the two agree exactly."""
    if int(day) == 1:
        return (g["p_hrrr"] < 0.10) & (g["r_hrrr_pk1"] < 0.5) & (g["r_hrrr_pk3"] < 0.35)
    if not partial:
        return (g["r_ag_pk6"] < 0.5) & (g["r_aifs_pk6"] < 0.5) & (g["cape_max"] < 500)
    ag, ai = np.asarray(g["r_ag_pk6"], float), np.asarray(g["r_aifs_pk6"], float)
    with np.errstate(invalid="ignore"):
        ok_ag = np.where(np.isfinite(ag), ag < 0.5, True)
        ok_ai = np.where(np.isfinite(ai), ai < 0.5, True)
        return ok_ag & ok_ai & (np.isfinite(ag) | np.isfinite(ai)) & (np.asarray(g["cape_max"], float) < 500)


def fit_map(p, y, valid):
    if len(p) < 50 or y.sum() < 3:
        return 0.0, 1.0
    lr = LogisticRegression(C=1e4).fit(lg(p)[:, None], y)
    s = len(np.unique(valid)) / (len(np.unique(valid)) + K)
    return float(lr.intercept_[0] * s), float(1 + (lr.coef_[0, 0] - 1) * s)


def apply_map(p, a, b, lower_only):
    q = sg(a + b * lg(p))
    return np.minimum(p, q) if lower_only else q


def corrected(df, n_cache, base=None, cands=None):
    """{cand: full-length cache array} with LOMO-corrected v2.0 (other rows unchanged). base: full-length v2.0
    (default: the cached one); df.p_v20 must hold the same values on its rows."""
    from scripts.early_detect import CACHE
    base = (np.load(CACHE)["p_v20"] if base is None else base).astype(float)
    cands = cands or CANDS
    out = {c: base.copy() for c in cands}
    month = (df.valid // 100).to_numpy()
    for day in (1, 2, 3):
        d = df[(df.day == day) & (df.p_v20 >= 0.05)]
        m = regime(day, d).to_numpy()
        d = d[m]
        for reg in GROUPS:
            q = d[d.region == reg]
            mo = (q.valid // 100).to_numpy()
            for mm in np.unique(mo):
                tr, te = mo != mm, mo == mm
                a, b = fit_map(q.p_v20.values[tr], q.label.values[tr], q.valid.values[tr])
                for c, regs in cands.items():
                    if reg in regs:
                        out[c][q.k.values[te]] = apply_map(q.p_v20.values[te], a, b, c == "R-east")
    assert all(len(v) == n_cache for v in out.values())
    return out


def full_maps(df):
    maps = {}
    for day in (1, 2, 3):
        d = df[(df.day == day) & (df.p_v20 >= 0.05)]
        d = d[regime(day, d).to_numpy()]
        for reg in GROUPS:
            q = d[d.region == reg]
            maps[f"{day}_{reg}"] = fit_map(q.p_v20.values, q.label.values, q.valid.values)
    return maps


def run_cand(args):
    """One first-guess build in its own process; returns the score, Day-1 stats and Day-1 first-guess grids."""
    name, path = args
    from scripts import early_detect as E
    from scripts.early_detect_consistency import fgb
    from scripts.early_detect_smallarea import small_rule
    E.CACHE = path
    stats, first, cands, rows_by_v, run = E.phase_b(run_default=False)
    stats.clear(); first.clear()

    def extra(f, dd, fc):
        cur = fgb(f)
        return {} if cur is None else {"FG": small_rule(cur)}
    run(["FG"], extra)
    _, score = E.report(stats, first, ["FG"])
    fg1 = {v: fgb(fc.get(1)) for v, (pp, fc) in rows_by_v.items()}
    return name, score["FG"], {k: v for k, v in stats.items() if k[0] == "FG"}, fg1


def main():
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.ne_analogs import frame
    from scripts.system_scorecard import cat_of, systems_for
    lines = ["Section 35: low-rate regional recalibration of the first-guess base (VALIDATION.md section 35)."]
    z = np.load(CACHE)
    n = len(z["p_v20"])
    df = frame()
    P = corrected(df, n)
    maps = full_maps(df)
    lines.append("Full-data maps (a, b) per lead/region: " + "; ".join(f"{k} {a:+.2f},{b:.2f}" for k, (a, b) in maps.items()))
    # regime cells: forecast vs observed before/after (LOMO), Day 1
    d1 = df[(df.day == 1) & (df.p_v20 >= 0.05)]
    d1 = d1[regime(1, d1).to_numpy()]
    for reg in GROUPS:
        q = d1[d1.region == reg]
        lines.append(f"   D1 regime {reg:6s} cells {len(q):6d}: obs {q.label.mean():.3f} | v2.0 {q.p_v20.mean():.3f} | " +
                     " | ".join(f"{c} {P[c][q.k.values].mean():.3f}" for c in CANDS))
    # fair BSS vs v2.0 (all months, and fit/held separately)
    L0, _ = fit_v12.load("v10")
    assert (L0.init.values == z["init"]).all() and (L0.iy.values == z["iy"]).all()
    y = L0.label.to_numpy().astype(float)
    base = z["p_v20"].astype(float)
    ok3 = {}
    for nm, pm in (("all months", L0.init > 0), ("fit period", L0.init <= fit_v12.FIT_END),
                   ("held-back", L0.init >= fit_v12.HOLD_START)):
        m = (pm & (L0.day <= 3)).to_numpy() & np.isfinite(base)
        T0 = fit_v20.cat_table(base, y, L0, m)
        for c in CANDS:
            T = fit_v20.cat_table(P[c], y, L0, m)
            pw = p_worse(T, T0)
            lines.append(f"{nm}: fair BSS Days 1-3 v2.0 {bss(T0):.4f} -> {c} {bss(T):.4f} ({bss(T) - bss(T0):+.4f}, "
                         f"P(worse) {pw:.0%}); " + ", ".join(f"D{d} {bss(T0.xs(d, level='day')):.4f}->{bss(T.xs(d, level='day')):.4f}" for d in (1, 2, 3)))
            if nm == "all months":
                ok3[c] = not (bss(T) < bss(T0) - 0.001 and pw >= 0.8)
    # first-guess builds, in parallel
    jobs = [("current", CACHE)]
    for c in CANDS:
        p = C.PROCESSED / f"early_detect_preds_lowrate_{c}.npz"
        np.savez_compressed(p, **{**{k: z[k] for k in z.files}, "p_v20": P[c]})
        jobs.append((c, p))
    with ProcessPoolExecutor(3) as ex:
        res = {r[0]: r[1:] for r in ex.map(run_cand, jobs)}
    for c in res:
        lines.append(f"{c}: weighted CSI {res[c][0]:.4f}; Day-1 hits 40% {res[c][1][('FG', 0.40, 1)][0]}, "
                     f"70% {res[c][1][('FG', 0.70, 1)][0]}; Day-1 FAR 15% "
                     f"{res[c][1][('FG', 0.15, 1)][2] / max(res[c][1][('FG', 0.15, 1)][3], 1):.2f}")
    # systems on the current first guess's footprints
    from scipy import ndimage as ndi
    from scripts.report_data import PP_SIGMA
    u = np.load(C.PROCESSED / f"{C.TRUTH}.npz")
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
            for c in res:
                g = res[c][2].get(v)
                if g is not None:
                    r[c] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(r)
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"\nSystems (Day 1, {len(sy)}): overshoot all / NE / SE / WEST; peak right")
    for c in res:
        ov = lambda q: np.mean(q[c] > q.obs)
        lines.append(f"   {c:8s}: {ov(sy):.1%} / {ov(sy[sy.region == 'NE']):.1%} / {ov(sy[sy.region == 'SE']):.1%} / "
                     f"{ov(sy[sy.region == 'WEST']):.1%}; peak right {np.mean(sy[c] == sy.obs):.1%}")
    sig = sy[sy.obs >= 2]
    ok4 = {c: True for c in CANDS}
    lines.append("Peak right on systems observed SLGT+ by region (current / " + " / ".join(CANDS) + "):")
    for reg, q in sig.groupby("region"):
        pr = {c: np.mean(q[c] == q.obs) for c in res}
        for c in CANDS:
            if pr["current"] - pr[c] > max(0.05, 2 / len(q)):
                ok4[c] = False
        lines.append(f"   {reg:7s} n={len(q):3d}: " + " / ".join(f"{pr[c]:.0%}" for c in res))
    ne = sy[sy.region == "NE"]
    verdict = {}
    for c in CANDS:
        c1 = np.mean(ne[c] > ne.obs) < np.mean(ne["current"] > ne.obs)
        c2 = res[c][0] >= res["current"][0]
        h = lambda name, lv: res[name][1][("FG", lv, 1)][0]
        c5 = all(h(c, lv) >= h("current", lv) - max(1, 0.02 * h("current", lv)) for lv in (0.40, 0.70))
        verdict[c] = c1 and c2 and ok3[c] and ok4[c] and c5
        lines.append(f"{c}: (1) NE overshoot drops {c1}; (2) weighted CSI {res['current'][0]:.4f} -> {res[c][0]:.4f} {c2}; "
                     f"(3) fair BSS not worse {ok3[c]}; (4) regional peak-right {ok4[c]}; (5) Day-1 40%/70% hits {c5} -> "
                     f"{'PASS' if verdict[c] else 'FAIL'}")
    passing = [c for c in CANDS if verdict[c]]
    if passing:
        best = max(passing, key=lambda c: res[c][0])
        if len(passing) == 2 and abs(res["R-east"][0] - res["R-all"][0]) < 0.0005:
            best = "R-east"
        lines.append(f"\nVERDICT: adopt {best} in the first guess (section 35)")
        MAPS.write_text(json.dumps({"candidate": best, "groups": list(CANDS[best]), "lower_only": best == "R-east",
                                    "maps": maps, "K": K}, indent=1))
    else:
        lines.append("\nVERDICT: no candidate passes; first guess unchanged (section 35)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
