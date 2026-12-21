"""Section 198: first guess and impact calibration refit on truths that include the real flash flood reports (VALIDATION.md 198; pre-registered).
    V2A_TAG=2run python -m scripts.s198_flash_refit prep            truths + design matrices per lead day (scratch, data/processed/s198)
    V2A_TAG=2run python -m scripts.s198_flash_refit fit D ARM SEED  out-of-fold stack for lead day D; ARM 0 = labels as live, 1 = corrected
    V2A_TAG=2run python -m scripts.s198_flash_refit chain SEED      both arms through the first-guess chain (maps, gates) + reproduction check
    V2A_TAG=2run python -m scripts.s198_flash_refit cal ARM TRUTH D impact calibration, leave one month out; TRUTH old | clean
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import sys

import numpy as np

from ero import config as C, grid

D = C.PROCESSED / "s198"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def flash_grids():
    """{ERO day: land cells within 40 km of a rain-driven NWS flash flood report}."""
    from scripts.s124_pp import iem_flash
    L = grid.land_mask()
    return {v: g & L for v, g in iem_flash().items()}


def prep():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.early_detect import CACHE
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix
    from scripts.truth_v2w_maps import truth_labels
    D.mkdir(exist_ok=True)
    F = flash_grids()
    for src, dst in (("ufvs_v2_masked", "ufvs_v2c_masked"), ("ufvs_v2w_masked", "ufvs_v2wc_masked")):
        z = np.load(C.PROCESSED / f"{src}.npz")
        o = z["obs"].astype(bool)
        n0 = int(o.sum())
        for i, v in enumerate(z["dates"]):
            if int(v) in F:
                o[i] |= F[int(v)]
        np.savez_compressed(C.PROCESSED / f"{dst}.npz", dates=z["dates"], obs=o.astype(np.uint8))
        print(f"{dst}: {n0} -> {int(o.sum())} cells", flush=True)
    z = np.load(CACHE)
    lab = {n: truth_labels(n, z)[0].astype(np.int8) for n in ("ufvs_v2_masked", "ufvs_v2w_masked", "ufvs_v2c_masked", "ufvs_v2wc_masked")}
    assert np.array_equal(lab["ufvs_v2_masked"], z["label"].astype(np.int8))
    np.savez_compressed(D / "labels.npz", **lab)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    np.save(D / "clim.npy", df.clim.to_numpy(np.float32))
    for d in range(1, 6):
        k = np.flatnonzero((df.day == d).to_numpy())
        q = df.iloc[k].reset_index(drop=True)
        X = np.hstack([Xc[k], addon_matrix(q)[0]])
        if d <= 3:
            V = fit_v20.v20_matrix(q)
            X = np.hstack([X, V, hfa.extra_columns(q), hfa.urban_columns(q.iy.values, q.ix.values, V[:, fit_v20.NAMES.index("r_aifs_pk6")],
                                                                         V[:, fit_v20.NAMES.index("r_ag_pk6")])])
        else:
            X = np.hstack([X, eps_rows(q, True)])
        np.save(D / f"X{d}.npy", X)
        np.savez(D / f"rows{d}.npz", k=k, init=q.init.values, valid=q.valid.values, day=q.day.values)
        print(f"day {d}: {X.shape}", flush=True)


def fit(d, arm, seed):
    import pandas as pd
    from scripts import fit_v12, fit_v20
    from scripts.stack_alternatives import lr_fit
    r = np.load(D / f"rows{d}.npz")
    df = pd.DataFrame({c: r[c] for c in ("init", "valid", "day")})
    y = np.load(D / "labels.npz")["ufvs_v2c_masked" if arm else "ufvs_v2_masked"][r["k"]].astype(float)
    fit_v20.fit = lr_fit(1.0)
    fit_v12.rng = np.random.default_rng(seed)
    p = fit_v20.preds(np.load(D / f"X{d}.npy", mmap_mode="r"), y, df, d, d <= 3)[0]
    np.save(D / f"oof{d}_a{arm}_s{seed}.npy", p.astype(np.float64))
    print(f"day {d} arm {arm} seed {seed}: mean {np.nanmean(p):.4f}, observed {y.mean():.4f}", flush=True)


def chain(seed):
    from scripts.d45_fixes import frame45
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.ne_analogs import frame
    z = np.load(CACHE)
    lab = np.load(D / "labels.npz")
    fr, f45 = frame(), frame45(z)
    sev = z["sev"][fr.k.values]
    refs = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"], np.load(C.PROCESSED / "early_detect_preds_s71d45_current.npz")["p_v12"]
    for arm in (0, 1):
        yo, yw = (lab[n].astype(float) for n in (("ufvs_v2c_masked", "ufvs_v2wc_masked") if arm else ("ufvs_v2_masked", "ufvs_v2w_masked")))
        raw = {d: np.load(D / f"oof{d}_a{arm}_s{seed}.npy") for d in range(1, 6)}
        p20, p45 = z["p_v20"].astype(float).copy(), z["p_v12"].astype(float).copy()
        for d in range(1, 6):
            k = np.load(D / f"rows{d}.npz")["k"]
            t = p20 if d <= 3 else p45
            m = np.isfinite(t[k])
            t[k[m]] = raw[d][m]
        f2 = fr.copy()
        f2["p_v20"], f2["label"] = p20[f2.k.values], yo[f2.k.values]
        pre = deployed(f2, p20, yw)
        conv = gates(f2, pre[f2.k.values], sev)[0]
        a = pre.copy()
        a[f2.k.values[conv]] = np.minimum(pre[f2.k.values[conv]], 0.39)
        q, y5 = p45[f45.k.values].copy(), yw[f45.k.values]
        west = (f45.region == "WEST").to_numpy()
        for d in (4, 5):
            i = np.flatnonzero((f45.day == d).to_numpy() & west & f45.month.isin(COOL).to_numpy() & (q >= .05) & (f45.cape_max.to_numpy() < 500))
            mo, p0, v5 = f45.valid.values[i] // 100, q[i].copy(), f45.valid.values[i]
            for mm in np.unique(mo):
                tr = mo != mm
                q[i[~tr]] = apply_map(p0[~tr], *fit_map(p0[tr], y5[i[tr]], v5[tr]), True)
        rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
        with np.errstate(invalid="ignore"):
            g = (q >= .15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~(west & (grid.LON2D[f45.iy, f45.ix] < -117))
        q[g] = 0.14
        b = p45.copy()
        b[f45.k.values] = q
        if arm == 0 and seed == 0:
            for n, x, ref, sel in (("Days 1-3", a, refs[0], z["day"] <= 3), ("Days 4-5", b, refs[1], z["day"] >= 4)):
                ok = sel & np.isfinite(ref) & np.isfinite(x)
                e = np.abs(x[ok] - ref[ok])
                print(f"reproduction {n}: median |diff| {np.median(e):.1e}, 99th pct {np.percentile(e, 99):.1e}, max {e.max():.1e}", flush=True)
        for n, key, x in ((f"s198_a{arm}_s{seed}", "p_v20", a), (f"s198d45_a{arm}_s{seed}", "p_v12", b)):
            np.savez(C.PROCESSED / f"early_detect_preds_{n}.npz", init=z["init"], day=z["day"], valid=z["valid"], iy=z["iy"], ix=z["ix"], sev=z["sev"],
                     **{key: x.astype(np.float32)})
    print("chain done", flush=True)


def ml_grids(arm, seed=0):
    """s114_scorecard.ml_grids on this section's first guess (arm 0 / 1)."""
    from scripts import s114_scorecard as S
    out = {}
    from scripts.early_detect_smallarea import small_rule
    for path, key, days in ((f"early_detect_preds_s198_a{arm}_s{seed}.npz", "p_v20", (1, 2, 3)), (f"early_detect_preds_s198d45_a{arm}_s{seed}.npz", "p_v12", (4, 5))):
        z = np.load(C.PROCESSED / path)
        p, day, valid, iy, ix = z[key], z["day"], z["valid"], z["iy"], z["ix"]
        i = np.flatnonzero(np.isin(day, days) & np.isfinite(p) & (valid >= S.START) & (valid <= S.END))
        i = i[np.lexsort((day[i], valid[i]))]
        for g in np.split(i, np.flatnonzero(np.diff(valid[i] * 10 + day[i])) + 1):
            a = np.full((grid.NY, grid.NX), np.nan, np.float32)
            a[iy[g], ix[g]] = p[g]
            v, d = int(valid[g[0]]), int(day[g[0]])
            if d <= 3:
                f = np.isfinite(a)
                a = np.where(f, small_rule(np.where(f, a, 0.0)), np.nan)
            out[(v, d)] = a
    return out


def cal(arm, truth, d):
    """Impact calibration (157 C0 and, Days 1-3, C1) for one lead day, leave one month out."""
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import office_counts, rows as srows
    from scripts.s157_imp_intensity import attach_features, cleaned_truth, fit_arm, intensity_cols
    dates, T, _ = S.load_truth()
    if truth == "clean":
        T = cleaned_truth(dates, T)
    ML = {k: g for k, g in ml_grids(arm).items() if k[1] == d}
    CWA = S.offices()
    R = srows(ML, dates, T, S.regions())
    OC, cw = office_counts(dates, T, CWA)
    n = len(set(CWA[S.LAND].tolist()) - {""})
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    wo = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > .5 if ((cwf == i) & land).any() else False for i in range(n)])
    out = {"C0": fit_arm(R, OC, cw, wo, None, False)[0]}
    if d <= 3:
        out["C1"] = fit_arm(R, OC, cw, wo, np.column_stack(intensity_cols(*attach_features(R))), False)[0]
    np.savez(D / f"cal{d}_a{arm}_{truth}.npz", v=R["v"], d=R["d"], cell=R["cell"], y=R["y"], **out)
    print(f"cal day {d} arm {arm} {truth}: {len(R['p'])} rows, impacts {int(R['y'].sum())}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"prep": prep, "fit": lambda: fit(*map(int, a[1:])), "chain": lambda: chain(int(a[1])),
     "cal": lambda: cal(int(a[1]), a[2], int(a[3]))}[a[0]]()
