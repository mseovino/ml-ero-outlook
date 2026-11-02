"""Section 87: update category step (rules: VALIDATION.md section 87, committed before any result).

Base candidates as section 86 (D1a Day 1, T1 Days 2-3, T45 Days 4-5), refit with seeds 0-3 alongside the current
products; category steps Q (quantile match to the 00Z first guess by day / region / season, out of sample) and S
(Day 1 warm-season fragment step-down); five criteria in every seed (office gap on the seed mean), on all rows and on
the held-back rows alone.
    V2A_TAG=2run python -m scripts.update87_test   -> output/update87_test.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "update87_test.txt"
HOLD, FIT_END = 20260701, 20260630
SEEDS = (0, 1, 2, 3)
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
WARM = (6, 7, 8, 9)
QS = np.linspace(0, 1, 1001)
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def qmap(cand, cur, rows, days, z, grp):
    """Q: candidate probabilities mapped onto the current's distribution per (day, region, season); fit-period rows
    leave-one-valid-month-out, held-back rows from the whole fit period; groups with < 1000 training rows unchanged."""
    out = cand.copy()
    vm = (z["valid"] // 100)
    warm = np.isin(vm % 100, WARM)
    fitp = z["init"] <= FIT_END
    for d in days:
        for reg in REGS:
            for ws in (False, True):
                g = rows & (z["day"] == d) & (grp == reg) & (warm == ws) & np.isfinite(cand) & np.isfinite(cur)
                tests = [(g & fitp & (vm == mo), g & fitp & (vm != mo)) for mo in np.unique(vm[g & fitp])]
                tests.append((g & ~fitp, g & fitp))
                for te, tr in tests:
                    if not te.any() or tr.sum() < 1000:
                        continue
                    xu, x0 = np.quantile(cand[tr], QS), np.quantile(cur[tr], QS)
                    uv, first = np.unique(xu, return_index=True)
                    last = np.r_[first[1:] - 1, len(xu) - 1]
                    lev = np.interp(cand[te], uv, (QS[first] + QS[last]) / 2)  # mid-rank on ties (e.g. the 0.14 caps)
                    out[te] = np.interp(lev, QS, x0)
    return out


def sstep(cand, cur, rows, z):
    """S: warm-season Day 1 objects (>= 40%, then >= 15%) under 10 cells with no current cell at that level within
    100 km -> capped at 0.39 / 0.14."""
    from scripts.early_detect import components, near
    out = cand.copy()
    m = rows & (z["day"] == 1) & np.isin((z["valid"] // 100) % 100, WARM) & np.isfinite(cand)
    idx = np.flatnonzero(m)
    for v in np.unique(z["valid"][idx]):
        r = idx[z["valid"][idx] == v]
        iy, ix = z["iy"][r], z["ix"][r]
        gc, g0 = np.zeros((grid.NY, grid.NX)), np.zeros((grid.NY, grid.NX))
        gc[iy, ix], g0[iy, ix] = cand[r], np.nan_to_num(cur[r])
        for lv in (0.40, 0.15):
            nb = near(g0 >= lv)
            for comp in components(gc >= lv):
                if comp.sum() < 10 and not (comp & nb).any():
                    gc[comp] = np.minimum(gc[comp], lv - 0.01)
        out[r] = gc[iy, ix]
    return out


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_base import wg
    from scripts.d45_fixes import frame45, gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix, bss
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import V20, frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from scripts.update16_06 import matrix_06
    from scripts.update16_test import obs_columns
    from scripts.update20_test import U16A, U20, hfa_rows, x12_rows
    from scripts.update45_test import U45, eps00_rows, x12_rows45
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 87: update category step (scripts/update87_test.py; rules in VALIDATION.md section 87).")
    z = np.load(CACHE)
    zd = {k: z[k] for k in ("init", "day", "valid", "iy", "ix")}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    off = Xc.shape[1] + A.shape[1]
    grp = group_of(grid.LATS[z["iy"]], grid.LONS[z["ix"]])

    def full(Xa, V, H, extra=None):
        X = np.hstack([Xa, A, V, H])
        X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                             X[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
        return X if extra is None else np.hstack([X, extra])
    sfx0 = fit_v20.SFX

    def vmat(sfx):
        fit_v20.SFX = sfx
        try:
            return fit_v20.v20_matrix(df)
        finally:
            fit_v20.SFX = sfx0
    X0 = full(Xc, fit_v20.v20_matrix(df), hfa.extra_columns(df))
    X12, have = x12_rows(df, Xc, (2, 3))

    def g5(cache, pref):
        def get(i):
            p = cache / f"{i}.npz"
            if not p.exists():
                return None
            u = np.load(p)
            return lambda k: u[k].astype(float) if k.startswith(pref) and k.endswith("g5_mean24_in") and k in u.files else None
        return get
    X1 = full(X12, vmat("_u20t1"), hfa_rows(df, C.PROCESSED / "v20_inputs_u20t1", g5(U20, "")))
    XD = full(matrix_06(df, np.hstack([Xc, A]))[:, :Xc.shape[1]], vmat("_u20d1a"),
              hfa_rows(df, C.PROCESSED / "v20_inputs_u20d1a", g5(U16A, "1_")), obs_columns(df))
    m23 = have & np.isfinite(z["p_v20"])
    d1 = z["day"] == 1
    m1 = d1 & np.array([(U16A / f"{i}.npz").exists() for i in z["init"]]) & np.isfinite(z["p_v20"])

    def frame_for(cache, vdir, rows_mask, days):
        f2 = fr.copy()
        sel = np.flatnonzero(f2.day.isin(days).to_numpy() & rows_mask[f2.k.values])
        for init, j in f2.iloc[sel].groupby("init").indices.items():
            rr = sel[j]
            v, c = np.load(vdir / f"{init}.npz"), np.load(cache / f"{init}.npz")
            for day, jj in f2.iloc[rr].groupby("day").indices.items():
                r2 = rr[jj]
                iy, ix = f2.iy.values[r2], f2.ix.values[r2]
                for k in V20:
                    if f"{int(day)}_{k}" in v.files:
                        f2.iloc[r2, f2.columns.get_loc(k)] = v[f"{int(day)}_{k}"][iy, ix]
                for k in ("cape_max", "pwat_mean"):
                    if f"{int(day)}_{k}" in c.files:
                        f2.iloc[r2, f2.columns.get_loc(k)] = c[f"{int(day)}_{k}"][iy, ix]
        return f2
    f1 = frame_for(U20, C.PROCESSED / "v20_inputs_u20t1", m23, (2, 3))
    fD = frame_for(U16A, C.PROCESSED / "v20_inputs_u20d1a", m1, (1,))
    # Days 4-5
    Aon = A
    XE = np.hstack([Xc, Aon, eps_rows(df, True)])
    X45u, have45 = x12_rows45(df, Xc)
    E00 = eps00_rows(df)
    XT = np.hstack([X45u, Aon, E00])
    m45 = (z["day"] >= 4) & np.isfinite(z["p_v12"]) & have45 & (E00[:, 10] == 0)
    fr45 = frame45(z)
    fr45["label"] = yw[fr45.k.values]
    f45T = fr45.copy()
    for init, idx in f45T.groupby("init").indices.items():
        p = U45 / f"{init}.npz"
        if not p.exists():
            continue
        u = np.load(p)
        for day, j in f45T.iloc[idx].groupby("day").indices.items():
            rr = idx[j]
            for k in ("cape_max", "ag_peak6", "gf_peak6"):
                f45T.iloc[rr, f45T.columns.get_loc(k)] = u[f"{int(day)}_{k}"][f45T.iy.values[rr], f45T.ix.values[rr]]
    kk = fr45.k.values
    base12 = z["p_v12"].astype(float)

    def refit(X, days, seed, capped):
        p = np.full(len(df), np.nan)
        for day in days:
            fit_v12.rng = np.random.default_rng(seed)
            q, *_ = fit_v20.preds(X, y, df, day, capped)
            m = (df.day == day).to_numpy()
            p[m] = q[m]
        return p

    def first_guess(raw, f):
        f = f.copy()
        f["p_v20"] = raw[f.k.values]
        return with_gconv(f, deployed(f, raw, yw), sev)[0]

    def final45(r, f):
        a = base12.copy()
        a[kk] = wg(f, np.where(np.isfinite(r[kk]), r[kk], f.p_v12.to_numpy(float)))
        return a
    # truths
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    f_ = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f_["dates"].tolist(), f_["obs"].astype(bool)))
    r_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(r_["dates"].tolist(), r_["obs"].astype(bool)))
    for v, idx in fr45.groupby("valid").indices.items():
        if v in F:
            imp[kk[idx]] = F[v][fr45.iy.values[idx], fr45.ix.values[idx]] | (R[v][fr45.iy.values[idx], fr45.ix.values[idx]] if v in R else False)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    hold = z["init"] >= HOLD
    blocks = {"D1a+S": ((1,), m1), "D1a+Q": ((1,), m1), "D1a+S+Q": ((1,), m1), "T1+Q": ((2, 3), m23), "T45+Q": ((4, 5), m45)}
    res = {}  # (cand, scope, seed) -> dict

    def gap(a, day, rows):
        zz = {q: (np.where((z["day"] == day) & rows, 4, 0) if q == "day" else z[q]) for q in ("day", "valid", "iy", "ix")}
        return gap45(a, zz, {(v, 4): c for (v, d), c in W.items() if d == day}, cell_cwa, tree, ids)[0]

    def pooled(st, lv, days):
        s = np.zeros(4)
        for d in days:
            s += np.array(st.get(("FG", lv, d), [0, 0, 0, 0]), float)
        return s

    def wcsi(st, days):
        ws = wt = 0.0
        for lv in LEVELS:
            h, n, fa, _ = pooled(st, lv, days)
            if n >= 10 and lv in WEIGHTS:
                ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")

    def wpod(a, rows, days):
        zz = dict(zd)
        dd = z["day"] if days[0] <= 3 else np.where(z["day"] == 4, 2, 3)
        zz["day"] = np.where(rows & np.isin(z["day"], days), dd, 9)
        return west_summer_pod(a, zz, U)[0]

    for seed in SEEDS:
        log(f"\n== seed {seed}")
        raw0 = refit(X0, (1, 2, 3), seed, True)
        if seed == 0:
            oofu = np.load(hfa.OOF_U)["p_v20"].astype(float)
            mm0 = (z["day"] <= 3) & np.isfinite(oofu)
            log(f"reproduction: seed 0 Days 1-3 refit vs hfa_u_oof max |diff| {np.nanmax(np.abs(raw0[mm0] - oofu[mm0])):.2e}")
        cur13 = first_guess(raw0, fr)
        rT = raw0.copy(); q = refit(X1, (2, 3), seed, True); rT[m23] = q[m23]
        t1 = cur13.copy(); t1[m23] = first_guess(rT, f1)[m23]
        rD = raw0.copy(); q = refit(XD, (1,), seed, True); rD[m1] = q[m1]
        dd1 = cur13.copy(); dd1[m1] = first_guess(rD, fD)[m1]
        cur45 = final45(refit(XE, (4, 5), seed, False), fr45)
        t45 = cur45.copy(); t45[m45] = final45(refit(XT, (4, 5), seed, False), f45T)[m45]
        cand = {"T1+Q": qmap(t1, cur13, m23, (2, 3), z, grp), "T45+Q": qmap(t45, cur45, m45, (4, 5), z, grp)}
        dS = sstep(dd1, cur13, m1, z)
        cand["D1a+S"], cand["D1a+Q"] = dS, qmap(dd1, cur13, m1, (1,), z, grp)
        cand["D1a+S+Q"] = qmap(dS, cur13, m1, (1,), z, grp)
        curs = {"T1+Q": cur13, "T45+Q": cur45, "D1a+S": cur13, "D1a+Q": cur13, "D1a+S+Q": cur13}
        jobs = []
        for scope, rows in (("all", np.ones(len(y), bool)), ("held", hold)):
            def cache(name, v20, v12):
                p20 = np.where(rows & (z["day"] <= 3), v20, np.nan)
                p12 = np.where(rows & (z["day"] >= 4), v12, np.nan)
                path = C.PROCESSED / f"early_detect_preds_u87_{scope}_{name}.npz"
                np.savez_compressed(path, **{**{k: z[k] for k in z.files}, "p_v20": p20, "p_v12": p12})
                jobs.append((f"{scope}_{name}", path))
            cache("current", cur13, cur45)
            for dv in ("D1a+S", "D1a+Q", "D1a+S+Q"):
                v20 = cur13.copy(); v20[m1] = cand[dv][m1]; v20[m23] = cand["T1+Q"][m23]
                v12 = cur45.copy(); v12[m45] = cand["T45+Q"][m45]
                cache(dv.replace("+", "p"), v20, v12)
        st = {}  # one builds() call per scope: its collision guard compares Day 1 grids across the jobs of a call
        for scope in ("all", "held"):
            st.update(builds([j for j in jobs if j[0].startswith(scope + "_")], "ufvs_v2w_masked"))
        for scope, rows in (("all", np.ones(len(y), bool)), ("held", hold)):
            s0 = st[f"{scope}_current"][1]
            for k, (days, bm) in blocks.items():
                s1 = st[f"{scope}_{(k if k.startswith('D1a') else 'D1a+S').replace('+', 'p')}"][1]
                mm = bm & rows & np.isfinite(curs[k]) & np.isfinite(cand[k])
                T0, T1_ = fit_v20.cat_table(curs[k], imp, df, mm), fit_v20.cat_table(cand[k], imp, df, mm)
                lv = 0.15 if days[0] >= 4 else 0.40
                pod = lambda s_: pooled(s_, lv, days)[0] / max(pooled(s_, lv, days)[1], 1)
                r = dict(b0=bss(T0), b1=bss(T1_), c0=wcsi(s0, days), c1=wcsi(s1, days), q0=pod(s0), q1=pod(s1),
                         w0=wpod(curs[k], bm & rows, days), w1=wpod(cand[k], bm & rows, days),
                         gap={d: (gap(curs[k], d, bm & rows), gap(cand[k], d, bm & rows)) for d in days})
                res[(k, scope, seed)] = r
                log(f"{scope:4s} {k:8s}: impact BSS {r['b0']:.4f} -> {r['b1']:.4f}; CSI {r['c0']:.4f} -> {r['c1']:.4f}; "
                    f"POD{int(lv * 100)} {r['q0']:.3f} -> {r['q1']:.3f}; West {r['w0']:.3f} -> {r['w1']:.3f}; gap "
                    + ", ".join(f"D{d} {a:.3f} -> {b:.3f}" for d, (a, b) in r["gap"].items()))
    log("\n== verdicts")
    verdict = {}
    for k, (days, _) in blocks.items():
        ok_all = True
        for scope in ("all", "held"):
            rr = [res[(k, scope, s)] for s in SEEDS]
            c1 = all(r["b1"] > r["b0"] for r in rr)
            c2 = all(r["c1"] >= r["c0"] for r in rr)
            c3 = all(r["q1"] >= 0.97 * r["q0"] for r in rr)
            gm = {d: float(np.mean([r["gap"][d][1] - r["gap"][d][0] for r in rr])) for d in days}
            c4 = all(v <= 0.02 for v in gm.values())
            c5 = all(r["w1"] >= 0.95 * r["w0"] for r in rr)
            ok = c1 and c2 and c3 and c4 and c5
            ok_all &= ok
            log(f"{k:8s} {scope:4s}: (1) {c1} (2) {c2} (3) {c3} (4) {c4} [seed-mean gap change "
                + ", ".join(f"D{d} {v:+.3f}" for d, v in gm.items()) + f"] (5) {c5} -> {'pass' if ok else 'fail'}")
        verdict[k] = ok_all
    d1p = [k for k in ("D1a+S", "D1a+Q", "D1a+S+Q") if verdict[k]]
    if d1p:
        mb = {k: np.mean([res[(k, "all", s)]["b1"] for s in SEEDS]) for k in d1p}
        top = max(mb.values())
        pick = min([k for k in d1p if top - mb[k] < 0.0005], key=["D1a+S", "D1a+Q", "D1a+S+Q"].index)
        log(f"\nDay 1: {pick} passes (seed-mean impact BSS {mb[pick]:.4f})")
    else:
        log("\nDay 1: no candidate passes")
    log(f"Days 2-3: T1+Q {'PASSES' if verdict['T1+Q'] else 'fails'}; Days 4-5: T45+Q {'PASSES' if verdict['T45+Q'] else 'fails'}")
    log("A pass is a candidate for live categories only with the forecaster's OK.")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
