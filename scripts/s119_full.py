"""Section 119: noise-free (all negatives, weight 1) v2.0 stack refits U2F and Q1F vs the deployed U2 (seed-0
subsample), and Q1F vs U2F. Rules: VALIDATION.md section 56 (1)-(7) on the section 56 chain, plus the 117.2 live-chain
checks. Cloned from scripts/s117_relqpf.py.
    V2A_TAG=2run python -m scripts.s119_full   -> output/s119_full.txt, data/processed/early_detect_preds_s119_*_D2b.npz
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid, stack

REPORT = C.OUTPUT / "s119_full.txt"


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    import datetime as dt, time
    t0 = time.time()
    lines = [f"Section 119: noise-free stack refits (VALIDATION.md section 119), {dt.datetime.now():%Y-%m-%d %H:%M}"]
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = with_gconv(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)[0]
    df, Xc = fit_v12.load("v10")
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    base = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    from scripts.urban_grid import load as load_urban
    uf, un = load_urban()
    u = uf[df.iy.values, df.ix.values][:, None].astype(np.float32)
    u3 = un[df.iy.values, df.ix.values][:, None].astype(np.float32)
    off = Xc.shape[1] + A.shape[1]
    ra = base[:, off + fit_v20.NAMES.index("r_aifs_pk6")][:, None]
    rg = base[:, off + fit_v20.NAMES.index("r_ag_pk6")][:, None]
    U2 = np.hstack([base, u, u3, u * ra, u * rg])
    from scripts.s116_feats import q2_filled
    q2 = q2_filled()[df.iy.values, df.ix.values].astype(np.float64)
    Fz = np.load(C.PROCESSED / "s116_feats.npz")
    rel = np.full(len(df), np.nan)
    for (i0, d0), idx in df.groupby(["init", "day"]).indices.items():
        g = Fz[f"{i0}_{d0}_rel"] if f"{i0}_{d0}_rel" in Fz.files else None
        if g is not None:
            rel[idx] = g[df.iy.values[idx], df.ix.values[idx]]
    l_aifs = base[:, off + fit_v20.NAMES.index("l_aifs_tot")]
    miss_aifs = base[:, off + fit_v20.NAMES.index("miss_aifs")]
    rel_aifs = np.where(miss_aifs > 0, 0.0, np.clip(np.expm1(l_aifs) * 25.4 / q2, 0, 5))
    c_rel = np.log1p(np.nan_to_num(rel, nan=0.0))[:, None].astype(np.float32)
    c_relm = (~np.isfinite(rel)).astype(np.float32)[:, None]
    c_ra = np.log1p(rel_aifs)[:, None].astype(np.float32)
    lines.append(f"rel (AIGEFS / q2) missing {np.mean(~np.isfinite(rel[(df.day <= 3).to_numpy()])):.1%}; "
                 f"median rel where AIGEFS mean > 1 in: {np.nanmedian(rel[(np.nan_to_num(rel) > 0) & (df.day <= 3).to_numpy()]):.2f}")
    specs = {"U2F": U2, "Q1F": np.hstack([U2, c_rel, c_relm])}
    d13r = (df.day <= 3).to_numpy()
    lines.append(f"urban rows (Days 1-3): u_frac > 0 {np.mean(u[d13r, 0] > 0):.1%}, > 0.25 {np.mean(u[d13r, 0] > .25):.2%}")

    def refit(X, d):
        fit_v12.rng = np.random.default_rng(0)
        return fit_v20.preds(X, y, df, d, True)[0]

    from sklearn.linear_model import LogisticRegression

    def fit_full(X_, y_):  # arm F: every negative, weight 1 (deterministic)
        return LogisticRegression(C=1.0, max_iter=1000).fit(X_, y_)

    def refit_full(X, d):
        sv = fit_v20.fit
        fit_v20.fit = fit_full
        try:
            return fit_v20.preds(X, y, df, d, True)[0]
        finally:
            fit_v20.fit = sv
    worst = 0.0
    ref_u2 = np.load(C.PROCESSED / "early_detect_preds_s56_U2.npz")["p_v20"]
    u2_raw = z["p_v20"].astype(float).copy()
    for d in (1, 2, 3):
        m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
        u2_raw[m] = refit(U2, d)[m]
    f0 = fr.copy(); f0["p_v20"] = u2_raw[f0.k.values]
    cur = with_gconv(f0, deployed(f0, u2_raw, yw), sev)[0]
    d13_ = (df.day <= 3).to_numpy() & np.isfinite(cur)
    worst = float(np.nanmax(np.abs(cur[d13_] - ref_u2[d13_])))
    lines.append(f"reproduction check (U2 refit through the section 56 chain vs early_detect_preds_s56_U2, Days 1-3): max |diff| {worst:.2e}")
    chain, raw_ = {}, {"current": u2_raw}
    for nm, X in specs.items():
        full = z["p_v20"].astype(float).copy()
        for d in (1, 2, 3):
            m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
            full[m] = refit_full(X, d)[m]
            print(f"{nm} day {d} done {time.time() - t0:.0f}s", flush=True)
        raw_[nm] = full
        f2 = fr.copy()
        f2["p_v20"] = full[f2.k.values]
        chain[nm] = with_gconv(f2, deployed(f2, full, yw), sev)[0]
    d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    arrs = {"current": cur, **{k: np.where(d13, chain[k], cur) for k in specs}}
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    z1 = {k: (np.where(z["day"] == 1, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}
    gap = {k: gap45(a, z1, {(v, 4): c for (v, d), c in W.items() if d == 1}, cell_cwa, tree, ids)[0] for k, a in arrs.items()}
    lines.append("Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = {}
    for k, a in arrs.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s119_{k}.npz"
        np.savez_compressed(paths[k], **{**z, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

    def wcsi(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (1, 2, 3):
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")

    def pod40(st):
        return sum(st.get(("FG", 0.40, d), [0, 0])[0] for d in (1, 2, 3)) / max(sum(st.get(("FG", 0.40, d), [0, 0])[1] for d in (1, 2, 3)), 1)
    ev = {k: (wcsi(res[k][1]), pod40(res[k][1])) for k in res}
    lines.append("weighted event CSI / 40% POD (v2w, Days 1-3): " + ", ".join(f"{k} {a:.4f} / {b:.3f}" for k, (a, b) in ev.items()))
    wsp = {k: west_summer_pod(a, z, U)[0] for k, a in arrs.items()}
    lines.append("WEST Jun-Sep 15% event POD: " + ", ".join(f"{k} {v:.3f}" for k, v in wsp.items()))

    def judge(r0, k):
        a0, a = arrs[r0], arrs[k]
        lines.append(f"\n#### {k} vs {r0}")
        prim, pooled = [], None
        for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
            row = []
            for d in (1, 2, 3, "pooled"):
                mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
                T0, T1 = fit_v20.cat_table(a0, yy, df, mm), fit_v20.cat_table(a, yy, df, mm)
                row.append(f"D{d} {bss(T0):.4f}->{bss(T1):.4f} ({p_worse(T1, T0):.0%})")
                if tn == "impact":
                    if d == "pooled":
                        pooled = (bss(T1), p_worse(T1, T0), bss(T0))
                    else:
                        prim.append(bss(T1) > bss(T0))
            lines.append(f"  fair BSS {tn:8s}: " + ", ".join(row))
        cool_ok = True
        for g in sorted(set(grp[d13])):
            for sn, sm in (("warm", warm), ("cool", ~warm)):
                mm = d13 & (grp == g) & sm
                if imp[mm].sum() < 50:
                    continue
                T0, T1 = fit_v20.cat_table(a0, imp, df, mm), fit_v20.cat_table(a, imp, df, mm)
                pw = p_worse(T1, T0)
                if sn == "cool" and g in ("WEST", "PLAINS") and pw >= 0.5:
                    cool_ok = False
                lines.append(f"  {g:8s} {sn}: {bss(T0):+.4f} -> {bss(T1):+.4f} ({pw:.0%})")
        v2w_ok = bss(fit_v20.cat_table(a, yw, df, d13)) >= bss(fit_v20.cat_table(a0, yw, df, d13))
        r = [all(prim) and pooled[1] < 0.20, ev[k][0] >= ev[r0][0], ev[k][1] >= 0.97 * ev[r0][1],
             gap[k] <= gap[r0] + 0.02, wsp[k] >= 0.95 * wsp[r0], cool_ok, v2w_ok]
        lines.append("  rules: " + "; ".join(f"({i + 1}) {v}" for i, v in enumerate(r)) + f" -> {'PASS' if all(r) else 'FAIL'}")
        return all(r)

    # 117.2 live chain (deployed low-rate maps + gates + D2b)
    from scripts.doctrine_gate import gates

    def live_chain(rw):
        f2 = fr.copy(); f2["p_v20"] = rw[f2.k.values]
        pre = deployed(f2, rw, yw)
        conv, _, _ = gates(f2, pre[f2.k.values], sev)
        out = pre.copy()
        out[f2.k.values[conv]] = np.minimum(pre[f2.k.values[conv]], 0.39)
        return out
    LC = {k: live_chain(v) for k, v in raw_.items()}
    ref = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"]
    lines.append(f"\nlive chain reproduction (deployed U2 vs early_detect_preds_s71_D2b): max |diff| {float(np.nanmax(np.abs(LC['current'][d13] - ref[d13]))):.2e}")
    mon = (df.valid // 100).to_numpy()
    hb = d13 & (df.init.values >= fit_v12.HOLD_START)

    def live_checks(r0, k):
        a0, a = LC[r0], LC[k]
        T0, T1 = fit_v20.cat_table(a0, imp, df, d13), fit_v20.cat_table(a, imp, df, d13)
        ok1 = bss(T1) > bss(T0) and p_worse(T1, T0) < 0.20
        H0, H1 = fit_v20.cat_table(a0, imp, df, hb), fit_v20.cat_table(a, imp, df, hb)
        ok2 = p_worse(H1, H0) < 0.50
        bt = []
        for m in np.unique(mon[d13]):
            mm = d13 & (mon == m)
            bt.append(bss(fit_v20.cat_table(a, imp, df, mm)) > bss(fit_v20.cat_table(a0, imp, df, mm)) + 1e-6)
        ok3 = sum(bt) >= len(bt) / 2
        W0, W1 = fit_v20.cat_table(a0, yw, df, d13), fit_v20.cat_table(a, yw, df, d13)
        lines.append(f"  live chain {k} vs {r0}: impact {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%}); v2w {bss(W0):.4f} -> "
                     f"{bss(W1):.4f} ({p_worse(W1, W0):.0%}); held-back {bss(H0):.4f} -> {bss(H1):.4f} ({p_worse(H1, H0):.0%}); months better {sum(bt)}/{len(bt)}"
                     f" -> {'pass' if ok1 and ok2 and ok3 else 'FAIL'}")
        return ok1 and ok2 and ok3

    jA, lA = judge("U2F", "Q1F"), live_checks("U2F", "Q1F")
    jQ, lQ = judge("current", "Q1F"), live_checks("current", "Q1F")
    jU, lU = judge("current", "U2F"), live_checks("current", "U2F")
    A_, BQ, BU = jA and lA, jQ and lQ, jU and lU
    lines.append("reliability (v2w, Days 1-3, live chain): bin | " + " | ".join(LC))
    for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 1.01)):
        r = []
        for a in LC.values():
            kk = d13 & (a >= lo) & (a < hi)
            r.append(f"{a[kk].mean():.3f} / {yw[kk].mean():.3f} ({int(kk.sum())})")
        lines.append(f"  {lo:.2f}-{hi:.2f}: " + " | ".join(r))
    base_pred = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")
    for k in ("U2F", "Q1F"):
        out = {kk: base_pred[kk] for kk in base_pred.files}
        out["p_v20"] = np.where(d13, LC[k], out["p_v20"]).astype(out["p_v20"].dtype)
        np.savez_compressed(C.PROCESSED / f"early_detect_preds_s119_{k}_D2b.npz", **out)
        np.savez_compressed(C.PROCESSED / f"s119_{k}_oof.npz", p_v20=raw_[k])
    if worst > 1e-6:
        lines.append("VERDICT: void - the reproduction check failed")
    else:
        pick = "Q1F" if (A_ and BQ) else "U2F" if BU else None
        lines.append(f"VERDICT (119): A (Q1F vs U2F) {'pass' if A_ else 'FAIL'}; B Q1F vs deployed {'pass' if BQ else 'FAIL'}; "
                     f"B U2F vs deployed {'pass' if BU else 'FAIL'} -> candidate {pick or 'none (no change)'}")
    lines.append(f"runtime {time.time() - t0:.0f}s")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
