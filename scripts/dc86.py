"""Section 86 double checks for T1 (Days 2-3 update, ~16:50Z): rules fixed here and committed before any result.

DC1 seeds: current (00Z matrix) and T1 both refit with negative-subsample seeds 1, 2, 3 (section 86 used 0), each
    through the deployed pipeline; T1 must pass all five section 50 criteria vs the same-seed current in every seed.
DC2 forward: the held-back months only (inits 2026-07-01 .. 2026-10-06, scored by the model fitted on the fit period
    and never refit on them; seed 0): T1 must pass all five criteria on those rows (event scoring, office gap and West
    Jun-Sep POD restricted to held-back valid days).
DC3 office gap by half (reported, not judged): cool (Oct-May) / warm (Jun-Sep) valid months, Days 2 and 3, seed 0.
T1 is a clear pass if DC1 and DC2 pass; then a live build is proposed to the forecaster (no live change without OK).
    V2A_TAG=2run python -m scripts.dc86   -> output/dc86.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "dc86.txt"
HOLD = 20260701
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import V20, frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from scripts.update20_test import U20, hfa_rows, x12_rows
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 86 double checks for T1 (scripts/dc86.py; rules in its header).")
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    off = Xc.shape[1] + A.shape[1]

    def full(Xa, V, H):
        X = np.hstack([Xa, A, V, H])
        return np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                                X[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
    sfx0 = fit_v20.SFX
    X0 = full(Xc, fit_v20.v20_matrix(df), hfa.extra_columns(df))
    X12, have = x12_rows(df, Xc, (2, 3))
    fit_v20.SFX = "_u20t1"
    V1 = fit_v20.v20_matrix(df)
    fit_v20.SFX = sfx0
    d1 = C.PROCESSED / "v20_inputs_u20t1"

    def g5(i):
        p = U20 / f"{i}.npz"
        if not p.exists():
            return None
        u = np.load(p)
        return lambda k: u[k].astype(float) if k.endswith("g5_mean24_in") and k in u.files else None
    X1 = full(X12, V1, hfa_rows(df, d1, g5))
    m23 = have & np.isfinite(z["p_v20"])
    oofu = np.load(hfa.OOF_U)["p_v20"].astype(float)
    # T1 frame (update-time regime / gate inputs on Days 2-3)
    f1 = fr.copy()
    sel = np.flatnonzero(f1.day.isin([2, 3]).to_numpy() & m23[f1.k.values])
    for init, j in f1.iloc[sel].groupby("init").indices.items():
        rr = sel[j]
        v, c = np.load(d1 / f"{init}.npz"), np.load(U20 / f"{init}.npz")
        for day, jj in f1.iloc[rr].groupby("day").indices.items():
            r2 = rr[jj]
            iy, ix = f1.iy.values[r2], f1.ix.values[r2]
            for k in V20:
                if f"{int(day)}_{k}" in v.files:
                    f1.iloc[r2, f1.columns.get_loc(k)] = v[f"{int(day)}_{k}"][iy, ix]
            for k in ("cape_max", "pwat_mean"):
                f1.iloc[r2, f1.columns.get_loc(k)] = c[f"{int(day)}_{k}"][iy, ix]

    def build(X, seed, f):
        p = oofu.copy()
        for day in (2, 3):
            fit_v12.rng = np.random.default_rng(seed)
            q, *_ = fit_v20.preds(X, y, df, day, True)
            mm = m23 & (df.day == day).to_numpy()
            p[mm] = q[mm]
        f = f.copy()
        f["p_v20"] = p[f.k.values]
        return with_gconv(f, deployed(f, p, yw), sev)[0]

    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    month = (z["valid"] // 100) % 100

    def gap(a, day, rows):
        zd = {q: (np.where((z["day"] == day) & rows, 4, 0) if q == "day" else z[q]) for q in ("day", "valid", "iy", "ix")}
        return gap45(a, zd, {(v, 4): c for (v, d), c in W.items() if d == day}, cell_cwa, tree, ids)[0]

    def pooled(st, lv):
        s = np.zeros(4)
        for d in (2, 3):
            s += np.array(st.get(("FG", lv, d), [0, 0, 0, 0]), float)
        return s

    def wcsi(st):
        ws = wt = 0.0
        for lv in LEVELS:
            h, n, fa, _ = pooled(st, lv)
            if n >= 10 and lv in WEIGHTS:
                ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod40 = lambda st: pooled(st, 0.40)[0] / max(pooled(st, 0.40)[1], 1)

    def criteria(tag, cur, t1, rows):
        mm = rows & m23 & np.isfinite(cur)
        T0, T1_ = fit_v20.cat_table(cur, imp, df, mm), fit_v20.cat_table(t1, imp, df, mm)
        r1 = bss(T1_) > bss(T0)
        gp = {(k, d): gap(a, d, rows) for k, a in (("cur", cur), ("T1", t1)) for d in (2, 3)}
        r4 = all(gp[("T1", d)] <= gp[("cur", d)] + 0.02 for d in (2, 3))
        paths = {}
        for k, a in (("cur", cur), ("T1", t1)):
            q = z["p_v20"].astype(float).copy()
            q[:] = np.nan
            q[mm] = a[mm]  # Days 2-3 rows in scope only
            paths[k] = C.PROCESSED / f"early_detect_preds_dc86_{tag}_{k}.npz"
            np.savez_compressed(paths[k], **{**{q_: z[q_] for q_ in z.files}, "p_v20": q,
                                             "p_v12": np.where(mm, z["p_v12"], np.nan)})  # no v1.2 fallback outside scope
        res = builds([(f"{tag}_{k}", p) for k, p in paths.items()], "ufvs_v2w_masked")
        s0, s1 = res[f"{tag}_cur"][1], res[f"{tag}_T1"][1]
        c0, c1, q0, q1 = wcsi(s0), wcsi(s1), pod40(s0), pod40(s1)
        zz = {k: z[k] for k in ("day", "valid", "iy", "ix")}
        zz["day"] = np.where(mm, z["day"], 9)
        w0, w1 = west_summer_pod(cur, zz, U)[0], west_summer_pod(t1, zz, U)[0]
        ok = [r1, c1 >= c0, q1 >= 0.97 * q0, r4, w1 >= 0.95 * w0]
        log(f"{tag}: impact BSS {bss(T0):.4f} -> {bss(T1_):.4f} (P(worse) {p_worse(T1_, T0):.0%}); CSI {c0:.4f} -> {c1:.4f}; "
            f"40% POD {q0:.3f} -> {q1:.3f}; gap D2 {gp[('cur', 2)]:.3f} -> {gp[('T1', 2)]:.3f}, D3 {gp[('cur', 3)]:.3f} -> "
            f"{gp[('T1', 3)]:.3f}; West Jun-Sep POD {w0:.3f} -> {w1:.3f} | {ok} -> {'PASS' if all(ok) else 'FAIL'}")
        return all(ok)

    allrows = np.ones(len(df), bool)
    dc1 = []
    for seed in (1, 2, 3):
        cur = build(X0, seed, fr)
        t1 = build(X1, seed, f1)
        dc1.append(criteria(f"DC1 seed {seed}", cur, t1, allrows))
    cur0 = with_gconv(fr, deployed(fr, oofu, yw), sev)[0]
    t10 = build(X1, 0, f1)
    dc2 = criteria("DC2 held-back Jul-Oct 2026", cur0, t10, (z["init"] >= HOLD))
    for nm, rows in (("cool Oct-May", np.isin(month, [10, 11, 12, 1, 2, 3, 4, 5])), ("warm Jun-Sep", np.isin(month, [6, 7, 8, 9]))):
        log(f"DC3 office gap {nm}: " + ", ".join(f"D{d} current {gap(cur0, d, rows):.3f} / T1 {gap(t10, d, rows):.3f}" for d in (2, 3)))
    verdict = all(dc1) and dc2
    log(f"\nDC1 seeds {'PASS' if all(dc1) else 'FAIL'} ({sum(dc1)}/3); DC2 forward {'PASS' if dc2 else 'FAIL'} -> "
        f"{'T1 is a clear pass: propose a live build (forecaster OK required)' if verdict else 'T1 not a clear pass: no live proposal'}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
