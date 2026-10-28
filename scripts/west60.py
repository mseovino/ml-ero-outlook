"""Section 60: cool-season West high end - W1k (36c regime CAPE < 1000), Wr (36c regime by rates only), Gm (WEST Oct-May
MDT prerequisite) against the deployed first guess (HFA + U2). Rules: VALIDATION.md section 60 (section 56 rules (1)-(7)
plus (8) WEST Oct-May >= 40% reliability). Generated from scripts/urban56.py.
    V2A_TAG=2run python -m scripts.west60   -> output/west60.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid, stack

REPORT = C.OUTPUT / "west60.txt"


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
    lines = ["Section 60: cool-season West high end (VALIDATION.md section 60)."]
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = with_gconv(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)[0]
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    from scripts.ec_instability import COOL
    from scripts.lowrate_cal import CANDS as LC, apply_map, corrected, fit_map, regime
    from scripts.doctrine_gate import HIGH_TAU
    pre_r = corrected(fr, len(z["p_v20"]), base=z["p_v20"].astype(float), cands={"R-east": LC["R-east"]})["R-east"]
    q = fr.copy()
    q["label"] = yw[q.k.values]

    def west_map(cape_lim):
        """R-east + the 36c WEST Oct-May map (LOMO on v2w) with the Days 2-3 regime CAPE limit (None = no limit)."""
        out = pre_r.copy()
        for day in (1, 2, 3):
            d = q[(q.day == day) & (q.p_v20 >= 0.05) & (q.region == "WEST") & q.month.isin(COOL)]
            if day == 1:
                m = regime(1, d).to_numpy()
            else:
                m = ((d.r_ag_pk6 < 0.5) & (d.r_aifs_pk6 < 0.5)).to_numpy()
                if cape_lim is not None:
                    m = m & (d.cape_max < cape_lim).to_numpy()  # to_numpy() can be read-only (copy-on-write)
            d = d[m]
            mo = (d.valid // 100).to_numpy()
            for mm in np.unique(mo):
                tr, te = mo != mm, mo == mm
                a, b = fit_map(d.p_v20.values[tr], d.label.values[tr], d.valid.values[tr])
                out[d.k.values[te]] = apply_map(d.p_v20.values[te], a, b, True)
        return out
    pre0 = deployed(fr, z["p_v20"].astype(float), yw)
    worst = float(np.nanmax(np.abs(west_map(500) - pre0)))
    lines.append(f"reproduction check (rebuilt 36c with CAPE < 500 vs deployed chain before G-conv): max |diff| {worst:.2e}")
    chain = {"W1k": with_gconv(fr, west_map(1000), sev)[0], "Wr": with_gconv(fr, west_map(None), sev)[0]}
    # Gm: WEST Oct-May >= 0.40 -> 0.39 unless the doctrine rate signal is reached; Model B HIGH candidates exempt
    gm = cur.copy()
    b_ = cur[fr.k.values]
    ff = fr.ffg6.to_numpy(float)
    with np.errstate(invalid="ignore"):
        pk6 = np.fmax(fr.r_aifs_pk6.to_numpy(float) * ff, fr.r_ag_pk6.to_numpy(float) * ff)
        rate_ok = np.where(fr.day.to_numpy() == 1, fr.hrrr_pk1.to_numpy(float) >= 12.7, pk6 >= 25.4)
        hi = np.zeros(len(fr), bool)
        for d_, t_ in HIGH_TAU.items():
            hi |= (fr.day.to_numpy() == d_) & (sev >= t_) & (b_ >= 0.40)
        capm = (fr.region.to_numpy() == "WEST") & fr.month.isin(COOL).to_numpy() & (b_ >= 0.40) & ~rate_ok & ~hi
    gm[fr.k.values[capm]] = 0.39
    chain["Gm"] = gm
    lines.append(f"Gm caps {int(capm.sum())} rows (WEST Oct-May >= 40% without the rate signal)")
    d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    cands = {k: np.where(d13, chain[k], cur) for k in ("Gm", "W1k", "Wr")}
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    prim, pooled = {}, {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        for d in (1, 2, 3, "pooled"):
            mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
            T0 = fit_v20.cat_table(cur, yy, df, mm)
            row = [f"current {bss(T0):.4f}"]
            for k, a in cands.items():
                T1 = fit_v20.cat_table(a, yy, df, mm)
                row.append(f"{k} {bss(T1):.4f} ({p_worse(T1, T0):.0%})")
                if tn == "impact":
                    if d == "pooled":
                        pooled[k] = (bss(T1), p_worse(T1, T0))
                    else:
                        prim.setdefault(k, []).append(bss(T1) > bss(T0))
            lines.append(f"fair BSS {tn:8s} Day {d}: " + ", ".join(row))
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    cool_ok = {k: True for k in cands}
    lines.append("region x season impact fair BSS (current -> candidates, P(worse)):")
    for g in sorted(set(grp[d13])):
        for sn, sm in (("warm", warm), ("cool", ~warm)):
            mm = d13 & (grp == g) & sm
            if imp[mm].sum() < 50:
                continue
            T0 = fit_v20.cat_table(cur, imp, df, mm)
            row = []
            for k, a in cands.items():
                T1 = fit_v20.cat_table(a, imp, df, mm)
                pw = p_worse(T1, T0)
                row.append(f"{k} {bss(T1):+.4f} ({pw:.0%})")
                if sn == "cool" and g in ("WEST", "PLAINS") and pw >= 0.5:
                    cool_ok[k] = False
            lines.append(f"  {g:8s} {sn}: current {bss(T0):+.4f} | " + ", ".join(row))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    z1 = {k: (np.where(z["day"] == 1, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}
    gap = {k: gap45(a, z1, {(v, 4): c for (v, d), c in W.items() if d == 1}, cell_cwa, tree, ids)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = {}
    for k, a in {"current": cur, **cands}.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s60_{k}.npz"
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
    wsp = {k: west_summer_pod(a, z, U)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("WEST Jun-Sep 15% event POD: " + ", ".join(f"{k} {v:.3f}" for k, v in wsp.items()))
    v2w_ok = {k: bss(fit_v20.cat_table(a, yw, df, d13)) >= bss(fit_v20.cat_table(cur, yw, df, d13)) for k, a in cands.items()}
    wc = d13 & (grp == "WEST") & ~warm

    def rel_bin(a):
        m = wc & (a >= 0.40)
        return (float(a[m].mean()) if m.any() else float("nan"), float(yw[m].mean()) if m.any() else float("nan"), int(m.sum()))
    rb0 = rel_bin(cur)
    lines.append(f"(8) WEST Oct-May >= 40% bin (v2w): current fc {rb0[0]:.3f} obs {rb0[1]:.3f} n={rb0[2]}")

    def rel8(k):
        f_, o_, n_ = rel_bin(cands[k])
        lines.append(f"    {k}: fc {f_:.3f} obs {o_:.3f} n={n_}")
        if n_ == 0:  # bin emptied: passes only if the current bin was not verifying at its level
            return rb0[1] < 0.40
        return abs(f_ - o_) <= abs(rb0[0] - rb0[1])
    verdict = {}
    for k in cands:
        r = [all(prim[k]) and pooled[k][1] < 0.20, ev[k][0] >= ev["current"][0], ev[k][1] >= 0.97 * ev["current"][1],
             gap[k] <= gap["current"] + 0.02, wsp[k] >= 0.95 * wsp["current"], cool_ok[k], v2w_ok[k]]
        r.append(rel8(k))
        verdict[k] = all(r)
        lines.append(f"{k}: " + "; ".join(f"({i + 1}) {v}" for i, v in enumerate(r)) + f" -> {'PASS' if verdict[k] else 'FAIL'}")
    from scripts.coastal_small import CORR
    import pandas as pd
    for k, a in {"current": cur, **cands}.items():  # reported: SE FL corridor, impact days with SLGT+ / non-impact days with SLGT+
        hit = fa = n = 0
        rows13 = np.flatnonzero(d13)
        for _, idx in pd.Series(rows13).groupby([df.valid.values[rows13], df.day.values[rows13]]).indices.items():
            rows = rows13[idx]
            c = CORR[df.iy.values[rows], df.ix.values[rows]]
            if not c.any():
                continue
            y_, p_ = bool(imp[rows][c].any()), bool(a[rows][c].max() >= 0.15)
            n += y_; hit += y_ and p_; fa += (not y_) and p_
        lines.append(f"SE FL corridor SLGT+ {k}: impact days caught {hit}/{n}, non-impact days with SLGT+ {fa}")
    passing = [k for k in cands if verdict[k]]
    if worst > 1e-6:
        lines.append("VERDICT: void - the reproduction check failed")
    elif passing:
        top = max(pooled[k][0] for k in passing)
        best = min([k for k in passing if top - pooled[k][0] < 0.0005], key=["Gm", "W1k", "Wr"].index)
        lines.append(f"VERDICT: {best} passes (section 60); double checks next, then the user's OK")
    else:
        lines.append("VERDICT: no candidate passes (section 60)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
