"""Section 34: storm-motion / instability / duration inputs for the first-guess base (Northeast overshoot).

1. ingredient grids per 00Z init, Days 1-3, from the GEFS ensemble mean -> data/processed/ingr_inputs/<init>.npz
2. out-of-sample predictions (fit-period LOMO + held-back, as sections 25/33) for v2.0i (logistic, capped map) and
   v2.0Li (LightGBM), paired with the cached v2.0 / v2.0L predictions (same folds and subsample seeds)
3. fair categorical BSS vs v2.0; 4. each as first-guess base (HIGH gate + small-area rule): event scorecard and system
   scorecard on the current first guess's system footprints -> output/ne_fix.txt
    V2A_TAG=2run python -m scripts.ne_fix
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ero import config as C, grid

OUT_DIR = C.PROCESSED / "ingr_inputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NAMES = ["cl_speed", "llj_speed", "corfidi", "cape_max", "pwat_mean", "peak_frac", "rain_motion"]
ALT_CACHE = C.PROCESSED / "early_detect_preds_ne.npz"
REPORT = C.OUTPUT / "ne_fix.txt"


def ingr_fields(c, day):
    """Ingredient grids for one lead day from a loaded GEFS cycle (ero.gefs.load_cycle)."""
    fh, xf = list(c["fhrs"]), list(c["xfhrs"])
    win = C.day_fhrs(day)
    xs = [18 + 24 * (day - 1), 30 + 24 * (day - 1)]
    wi = [fh.index(h) for h in win]
    xi = [xf.index(h) for h in xs]
    xj = [fh.index(h) for h in xs]
    f = lambda k: np.nan_to_num(c[k].astype(np.float32))
    ucl = (f("x_u700")[xi] + f("x_u500")[xi] + f("x_u300")[xi]) / 3
    vcl = (f("x_v700")[xi] + f("x_v500")[xi] + f("x_v300")[xi]) / 3
    u8, v8 = f("mean_u850"), f("mean_v850")
    cl = np.hypot(ucl, vcl).mean(0)
    llj = np.hypot(u8[wi], v8[wi]).mean(0)
    corf = np.hypot(ucl - u8[xj], vcl - v8[xj]).mean(0)
    q = f("mean_apcp")[wi]
    tot, peak = q.sum(0), q.max(0)
    return {"cl_speed": cl, "llj_speed": llj, "corfidi": corf, "cape_max": f("mean_cape")[wi].max(0),
            "pwat_mean": f("mean_pwat")[wi].mean(0), "peak_frac": np.where(tot >= 1.0, peak / np.maximum(tot, 1e-6), 0.0),
            "rain_motion": np.log1p(tot / np.maximum(cl, 3.0))}


def build_one(init_int):
    from ero import gefs
    p = OUT_DIR / f"{init_int}.npz"
    if p.exists():
        return "exists"
    init = dt.datetime.strptime(str(init_int), "%Y%m%d")
    try:
        c = gefs.load_cycle(init, ext=False)
    except FileNotFoundError:
        return "missing"
    out = {}
    for d in (1, 2, 3):
        for k, v in ingr_fields(c, d).items():
            out[f"{d}_{k}"] = v.astype(np.float32)
    np.savez_compressed(p, **out)
    return "ok"


def transform(g):
    """Model columns (same in backtest and live)."""
    return [g["cl_speed"] / 20, g["llj_speed"] / 20, g["corfidi"] / 20, np.log1p(np.maximum(g["cape_max"], 0)) / 8,
            g["pwat_mean"] / 50, g["peak_frac"], g["rain_motion"]]


def matrix(df):
    M = np.zeros((len(df), len(NAMES)), np.float32)
    for init, idx in df.groupby("init").indices.items():
        z = np.load(OUT_DIR / f"{init}.npz")
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            day = int(day)
            if day > 3:
                continue
            rows = idx[j]
            g = {k: z[f"{day}_{k}"][df.iy.values[rows], df.ix.values[rows]] for k in NAMES}
            M[rows] = np.column_stack(transform(g))
    return M


def main():
    from scripts import fit_v12, fit_v20, early_detect as E
    from scripts.early_detect_consistency import fgb
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.stack_alternatives import lgb_fit, lr_fit
    from scripts.system_scorecard import cat_of, systems_for
    lines = ["Section 34: Northeast fix (storm motion / instability / duration inputs)."]
    df, Xc = fit_v12.load("v10")
    inits = sorted(df.init.unique())
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(build_one, inits, chunksize=8))
    print({r: res.count(r) for r in set(res)}, flush=True)
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    Xi = np.hstack([X20, matrix(df)])
    z = np.load(E.CACHE)
    assert (z["init"] == df.init.values).all() and (z["iy"] == df.iy.values).all()
    P = {"v2.0i": np.full(len(df), np.nan), "v2.0Li": np.full(len(df), np.nan)}
    FP = HP = None
    fpm, hpm = np.zeros(len(df), bool), np.zeros(len(df), bool)
    for name, f in (("v2.0i", lr_fit(1.0)), ("v2.0Li", lgb_fit)):
        fit_v20.fit = f
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            p, fp, hp, _ = fit_v20.preds(Xi, y, df, day, True)
            m = (df.day == day).to_numpy()
            P[name][m] = p[m]
            fpm |= fp; hpm |= hp
        print(f"{name} done", flush=True)
    # 3. fair BSS vs v2.0 (fit-period LOMO = check (3); held-back reported)
    base = {"v2.0": z["p_v20"], "v2.0L": z["p_v20l"]}
    for nm, pm in (("fit-period LOMO", fpm), ("held-back", hpm)):
        T = {k: fit_v20.cat_table(v, y, df, pm & np.isfinite(v)) for k, v in {**base, **P}.items()}
        for k in ("v2.0i", "v2.0Li", "v2.0L"):
            pw = p_worse(T[k], T["v2.0"])
            lines.append(f"{nm}: fair BSS Days 1-3 v2.0 {bss(T['v2.0']):.4f} -> {k} {bss(T[k]):.4f} "
                         f"({bss(T[k]) - bss(T['v2.0']):+.4f}, P(worse) {pw:.0%}); by day " +
                         ", ".join(f"D{d} {bss(T['v2.0'].xs(d, level='day')):.4f}->{bss(T[k].xs(d, level='day')):.4f}" for d in (1, 2, 3)))
    fitT = {k: fit_v20.cat_table(v, y, df, fpm & np.isfinite(v)) for k, v in {**base, **P}.items()}
    ok3 = {k: not (bss(fitT[k]) < bss(fitT["v2.0"]) - 0.001 and p_worse(fitT[k], fitT["v2.0"]) >= 0.8) for k in P}
    # 4. first-guess builds
    alt = {k: z[k] for k in z.files}
    results = {}
    for cand, key in (("current", None), ("v2.0i", "v2.0i"), ("v2.0Li", "v2.0Li")):
        d = dict(alt)
        if key:
            d["p_v20"] = np.where(np.isfinite(P[key]), P[key], np.nan)
        np.savez_compressed(ALT_CACHE, **d)
        E.CACHE = ALT_CACHE
        stats, first, cands, rows_by_v, run = E.phase_b(run_default=False)
        stats.clear(); first.clear()

        def extra(f, dd, fc):
            cur = fgb(f)
            return {} if cur is None else {"FG": small_rule(cur)}
        run(["FG"], extra)
        _, score = E.report(stats, first, ["FG"])
        results[cand] = dict(score=score["FG"], rows=rows_by_v)
        print(cand, "weighted CSI", round(score["FG"], 4), flush=True)
    # system scorecard on the current first guess's footprints
    u = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    L = grid.land_mask()
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs = []
    for v, (pp, fc) in results["current"]["rows"].items():
        for foot in systems_for(v, pp, fc, W):
            oc = cat_of(float(pp[foot].max()))
            r = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=oc, month=(v // 100) % 100)
            for cand in results:
                g = fgb(results[cand]["rows"][v][1].get(1))
                if g is not None:
                    r[cand] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(r)
    sy = pd.DataFrame(recs).dropna()
    lines.append("")
    lines.append(f"Systems (Day 1, {len(sy)} systems on the current first guess's footprints): overshoot / peak right")
    for cand in results:
        lines.append(f"   {cand:8s}: all {np.mean(sy[cand] > sy.obs):.1%} / {np.mean(sy[cand] == sy.obs):.1%}; NE "
                     f"{np.mean(sy[sy.region == 'NE'][cand] > sy[sy.region == 'NE'].obs):.1%}; NE summer "
                     f"{np.mean(sy[(sy.region == 'NE') & sy.month.isin([6, 7, 8])][cand] > sy[(sy.region == 'NE') & sy.month.isin([6, 7, 8])].obs):.1%}")
    sig = sy[sy.obs >= 2]
    lines.append("Peak right on systems observed SLGT+ by region (current / v2.0i / v2.0Li):")
    drops = {"v2.0i": 0.0, "v2.0Li": 0.0}
    for reg, q in sig.groupby("region"):
        pr = {c: np.mean(q[c] == q.obs) for c in results}
        for c in drops:
            drops[c] = max(drops[c], pr["current"] - pr[c])
        lines.append(f"   {reg:7s} n={len(q):3d}: {pr['current']:.0%} / {pr['v2.0i']:.0%} / {pr['v2.0Li']:.0%}")
    ne = sy[sy.region == "NE"]
    verdict = {}
    for c in ("v2.0i", "v2.0Li"):
        c1 = np.mean(ne[c] > ne.obs) < np.mean(ne["current"] > ne.obs)
        c2 = results[c]["score"] >= 0.99 * results["current"]["score"]
        c4 = drops[c] <= 0.05
        verdict[c] = c1 and c2 and ok3[c] and c4
        lines.append(f"{c}: (1) NE overshoot drops {c1}; (2) weighted CSI {results['current']['score']:.4f} -> {results[c]['score']:.4f} "
                     f"{c2}; (3) fair BSS not worse {ok3[c]}; (4) largest regional peak-right drop {drops[c]:.0%} {c4} -> "
                     f"{'PASS' if verdict[c] else 'FAIL'}")
    passing = [c for c in ("v2.0i", "v2.0Li") if verdict[c]]
    if passing:
        best = max(passing, key=lambda c: (results[c]["score"], -("L" in c)))
        lines.append(f"\nVERDICT: adopt {best} as the first-guess base (section 34)")
    else:
        lines.append("\nVERDICT: no candidate passes; first guess unchanged (section 34)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
