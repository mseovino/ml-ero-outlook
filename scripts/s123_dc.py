"""Section 123: T0+Q (06Z GEFS + 06Z AI) through the section 87b test - a clone of scripts/dc87.py, paths only, plus the
reported T0-vs-00Z differences and T0-vs-T1 (seed 3, D2b, all rows) of VALIDATION.md section 123.
Original header follows. Section 87b: T1+Q and the doctrine gate.

P1: regime cells Q puts above the doctrine value, tested order (Q after the cap) vs live order (Q before the cap).
P2: T1 -> Q (pre-doctrine) -> doctrine vs current -> doctrine, five section 87 criteria, seeds 0-3, all / held rows,
under the 0.14 cap (section 87 harness) and the D2b ceiling (live).
    V2A_TAG=2run python -m scripts.s123_dc   -> output/s123_dc.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid
from scripts.update87_test import FIT_END, HOLD, SEEDS, qmap

REPORT = C.OUTPUT / "s123_dc.txt"
U06 = C.PROCESSED / "update20_06"
CEIL = 0.39
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.doctrine_gate import HIGH_TAU, gates, west_summer_pod
    from scripts.d45_fixes import gap45
    from scripts.ec_instability import deployed
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import V20, frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from scripts import update20_test as UT
    T1_FILE = C.PROCESSED / "early_detect_preds_dc87_D2b_all_live.npz"
    UT.U20 = U06
    from scripts.update20_test import U20, hfa_rows, x12_rows
    assert U20 == U06
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 123: T0+Q (06Z GEFS) through the section 87b test (scripts/s123_dc.py; rules in VALIDATION.md 123).")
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

    def full(Xa, V, H):  # as section 87
        X = np.hstack([Xa, A, V, H])
        return np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                               X[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
    sfx0 = fit_v20.SFX

    def vmat(sfx):
        fit_v20.SFX = sfx
        try:
            return fit_v20.v20_matrix(df)
        finally:
            fit_v20.SFX = sfx0
    X0 = full(Xc, fit_v20.v20_matrix(df), hfa.extra_columns(df))
    X12, have = x12_rows(df, Xc, (2, 3))

    def g5(i):
        p = U20 / f"{i}.npz"
        if not p.exists():
            return None
        u = np.load(p)
        return lambda k: u[k].astype(float) if k.endswith("g5_mean24_in") and k in u.files else None
    X1 = full(X12, vmat("_u20t1"), hfa_rows(df, C.PROCESSED / "v20_inputs_u20t1", g5))
    m23 = have & np.isfinite(z["p_v20"])

    f1 = fr.copy()  # section 87 frame_for(U20, v20_inputs_u20t1, m23, (2, 3))
    sel = np.flatnonzero(f1.day.isin((2, 3)).to_numpy() & m23[f1.k.values])
    vdir = C.PROCESSED / "v20_inputs_u20t1"
    for init, j in f1.iloc[sel].groupby("init").indices.items():
        rr = sel[j]
        v, c = np.load(vdir / f"{init}.npz"), np.load(U20 / f"{init}.npz")
        for day, jj in f1.iloc[rr].groupby("day").indices.items():
            r2 = rr[jj]
            iy, ix = f1.iy.values[r2], f1.ix.values[r2]
            for k in V20:
                if f"{int(day)}_{k}" in v.files:
                    f1.iloc[r2, f1.columns.get_loc(k)] = v[f"{int(day)}_{k}"][iy, ix]
            for k in ("cape_max", "pwat_mean"):
                if f"{int(day)}_{k}" in c.files:
                    f1.iloc[r2, f1.columns.get_loc(k)] = c[f"{int(day)}_{k}"][iy, ix]

    def refit(X, days, seed):
        p = np.full(len(df), np.nan)
        for day in days:
            fit_v12.rng = np.random.default_rng(seed)
            q, *_ = fit_v20.preds(X, y, df, day, True)
            m = (df.day == day).to_numpy()
            p[m] = q[m]
        return p

    def dep(f, raw):  # as section 87 first_guess, before the doctrine step
        f = f.copy()
        f["p_v20"] = raw[f.k.values]
        return deployed(f, raw, yw)

    def cap(f, base, ceiling):
        """Doctrine on full-length base: G-conv mask from gates(); 0.14 (section 87 harness) or min(p, ceiling) (D2b)."""
        conv, _, _ = gates(f, base[f.k.values], sev)
        out = base.copy()
        k = f.k.values[conv]
        out[k] = 0.14 if ceiling is None else np.minimum(base[k], ceiling)
        return out

    def regime(f, pre):
        """Regime cells whatever their probability (CAPE < 50, low rates, not Pacific), minus HIGH candidates before Q."""
        conv, _, _ = gates(f, np.full(len(f), 0.2), sev)  # b = 0.2: no exemption, >= 15% condition met
        day = f.day.to_numpy()
        ex = np.zeros(len(f), bool)
        for d, t in HIGH_TAU.items():
            ex |= (day == d) & (sev >= t) & (pre[f.k.values] >= 0.40)
        out = np.zeros(len(df), bool)
        out[f.k.values[conv & ~ex]] = True
        return out

    # truths and office scale as section 87
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    hold = z["init"] >= HOLD
    days = (2, 3)

    def gap(a, day, rows):
        zz = {q: (np.where((z["day"] == day) & rows, 4, 0) if q == "day" else z[q]) for q in ("day", "valid", "iy", "ix")}
        return gap45(a, zz, {(v, 4): c for (v, d), c in W.items() if d == day}, cell_cwa, tree, ids)[0]

    def pooled(st, lv):
        s = np.zeros(4)
        for d in days:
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

    def wpod(a, rows):
        zz = dict(zd)
        zz["day"] = np.where(rows & np.isin(z["day"], days), z["day"], 9)
        return west_summer_pod(a, zz, U)[0]

    VERS = {"cap014": None, "D2b": CEIL}
    res = {}
    for seed in SEEDS:
        log(f"\n== seed {seed}")
        raw0 = refit(X0, (1, 2, 3), seed)
        if seed == 0:
            oofu = np.load(hfa.OOF_U)["p_v20"].astype(float)
            mm0 = (z["day"] <= 3) & np.isfinite(oofu)
            log(f"reproduction: seed 0 Days 1-3 refit vs hfa_u_oof max |diff| {np.nanmax(np.abs(raw0[mm0] - oofu[mm0])):.2e}")
        rT = raw0.copy(); q = refit(X1, days, seed); rT[m23] = q[m23]
        dep0 = dep(fr, raw0)
        depT = dep0.copy(); depT[m23] = dep(f1, rT)[m23]
        qpre = depT.copy(); qpre[m23] = qmap(depT, dep0, m23, days, z, grp)[m23]  # live order: Q before doctrine
        reg = regime(f1, depT) & m23
        jobs, arrs = [], {}
        for vn, ceil in VERS.items():
            cur = cap(fr, dep0, ceil)
            t1c = cur.copy(); t1c[m23] = cap(f1, depT, ceil)[m23]
            tested = cur.copy(); tested[m23] = qmap(t1c, cur, m23, days, z, grp)[m23]  # section 87 order: Q after
            live = cur.copy(); live[m23] = cap(f1, qpre, ceil)[m23]
            lim = 0.15 if ceil is None else 0.40
            for scope, rows in (("all", np.ones(len(y), bool)), ("held", hold)):
                rr = reg & rows
                log(f"P1 {vn:6s} {scope:4s}: regime cells {int(rr.sum())}; above doctrine value (>= {lim:.2f}) - tested order "
                    f"{int((rr & (tested >= lim)).sum())} (of which Day 2 {int((rr & (tested >= lim) & (z['day'] == 2)).sum())}), "
                    f"live order {int((rr & (live >= lim)).sum())}")
            arrs[vn] = (cur, live)
            for scope, rows in (("all", np.ones(len(y), bool)), ("held", hold)):
                for nm, a in (("current", cur), ("live", live)):
                    p20 = np.where(rows & (z["day"] <= 3), a, np.nan)
                    path = C.PROCESSED / f"early_detect_preds_s123_{vn}_{scope}_{nm}.npz"
                    np.savez_compressed(path, **{**{k: z[k] for k in z.files}, "p_v20": p20, "p_v12": np.where(rows, z["p_v12"], np.nan)})
                    jobs.append((f"{vn}_{scope}_{nm}", path))
        st = {}  # one builds() call per (version, scope), as section 87
        for vn in VERS:
            for scope in ("all", "held"):
                st.update(builds([j for j in jobs if j[0].startswith(f"{vn}_{scope}_")], "ufvs_v2w_masked"))
        for vn in VERS:
            cur, live = arrs[vn]
            for scope, rows in (("all", np.ones(len(y), bool)), ("held", hold)):
                s0, s1 = st[f"{vn}_{scope}_current"][1], st[f"{vn}_{scope}_live"][1]
                mm = m23 & rows & np.isfinite(cur) & np.isfinite(live)
                T0, T1_ = fit_v20.cat_table(cur, imp, df, mm), fit_v20.cat_table(live, imp, df, mm)
                pod = lambda s_: pooled(s_, 0.40)[0] / max(pooled(s_, 0.40)[1], 1)
                r = dict(b0=bss(T0), b1=bss(T1_), c0=wcsi(s0), c1=wcsi(s1), q0=pod(s0), q1=pod(s1),
                         w0=wpod(cur, m23 & rows), w1=wpod(live, m23 & rows),
                         gap={d: (gap(cur, d, m23 & rows), gap(live, d, m23 & rows)) for d in days})
                res[(vn, scope, seed)] = r
                log(f"P2 {vn:6s} {scope:4s}: impact BSS {r['b0']:.4f} -> {r['b1']:.4f}; CSI {r['c0']:.4f} -> {r['c1']:.4f}; "
                    f"POD40 {r['q0']:.3f} -> {r['q1']:.3f}; West {r['w0']:.3f} -> {r['w1']:.3f}; gap "
                    + ", ".join(f"D{d} {a:.3f} -> {b:.3f}" for d, (a, b) in r["gap"].items()))
        cur, live = arrs["D2b"]
        mm = m23 & np.isfinite(cur) & np.isfinite(live)
        cat = lambda a: np.digitize(a, [0.05, 0.15, 0.40, 0.70])
        for d in days:
            k = mm & (z["day"] == d)
            ch = cat(cur[k]) != cat(live[k])
            act = (cur[k] >= .05) | (live[k] >= .05)
            log(f"reported, T0+Q vs 00Z (D2b, Day {d}): mean |change| {np.mean(np.abs(live[k] - cur[k])):.4f}; category changed on "
                f"{ch.mean():.1%} of rows, {ch[act].mean():.1%} of rows >= 5% in either")
        if seed == SEEDS[-1] and T1_FILE.exists():
            t1 = np.load(T1_FILE)["p_v20"].astype(float)
            mm = m23 & np.isfinite(cur) & np.isfinite(live) & np.isfinite(t1)
            Ta, Tb, Tc = (fit_v20.cat_table(a, imp, df, mm) for a in (cur, live, t1))
            log(f"reported, seed {seed} D2b all rows: impact fair BSS 00Z {bss(Ta):.4f} / T0+Q {bss(Tb):.4f} / T1+Q (dc87 file) {bss(Tc):.4f}")
    log("\n== verdicts (P2)")
    ok_all = True
    for vn in VERS:
        for scope in ("all", "held"):
            rr = [res[(vn, scope, s)] for s in SEEDS]
            c1 = all(r["b1"] > r["b0"] for r in rr)
            c2 = all(r["c1"] >= r["c0"] for r in rr)
            c3 = all(r["q1"] >= 0.97 * r["q0"] for r in rr)
            gm = {d: float(np.mean([r["gap"][d][1] - r["gap"][d][0] for r in rr])) for d in days}
            c4 = all(v <= 0.02 for v in gm.values())
            c5 = all(r["w1"] >= 0.95 * r["w0"] for r in rr)
            ok = c1 and c2 and c3 and c4 and c5
            ok_all &= ok
            log(f"T0+Q live order {vn:6s} {scope:4s}: (1) {c1} (2) {c2} (3) {c3} (4) {c4} [seed-mean gap change "
                + ", ".join(f"D{d} {v:+.3f}" for d, v in gm.items()) + f"] (5) {c5} -> {'pass' if ok else 'fail'}")
    log(f"\nP2: T0+Q with Q before doctrine {'PASSES' if ok_all else 'FAILS'} (both scopes, both cap versions required)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
