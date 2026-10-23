"""Section 54: new Stage B inputs - HRRR placement (H), low-end FFG (F), forecast antecedent (A), all (HFA).
Rules: VALIDATION.md section 54 (written before any 54 data was built).
    V2A_TAG=2run python -m scripts.new_inputs54   -> output/new_inputs54.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

SEC55 = os.environ.get("SEC55") == "1"  # section 55: ECMWF instability on top of HFA (same scoring)
REPORT = C.OUTPUT / ("ec_on_hfa55.txt" if SEC55 else "new_inputs54.txt")
TOUCH = {"F-ec": (1, 2, 3), "F-ens": (1, 2, 3)} if SEC55 else {"H": (1,), "F": (1, 2, 3), "A": (2, 3), "HFA": (1, 2, 3)}


def extra_columns(df):
    """{"H": (n, 3), "F": (n, 4), "A": (n, 3)} float32, rows aligned with df."""
    from scripts import fit_v20
    n = len(df)
    E = {"H": np.zeros((n, 3), np.float32), "F": np.zeros((n, 4), np.float32), "A": np.zeros((n, 3), np.float32)}
    l1 = lambda mm: np.log1p(np.maximum(np.nan_to_num(mm), 0) / 25.4)
    for init, idx in df.groupby("init").indices.items():
        pv = C.PROCESSED / f"v20_inputs{fit_v20.SFX}" / f"{init}.npz"
        ps, pq = C.PROCESSED / "sev5_inputs" / f"{init}.npz", C.PROCESSED / "ffg_q05" / f"ffg_{init}.npz"
        v = np.load(pv) if pv.exists() else None
        s = np.load(ps) if ps.exists() else None
        q = np.load(pq) if pq.exists() else None
        get = lambda f, k: f[k].astype(float) if f is not None and k in f.files else None
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows, day = idx[j], int(day)
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            if day == 1:
                ht, gm = get(v, "1_hrrr_tot"), get(s, "1_g5_mean24_in")
                if ht is not None:
                    lh = l1(ht)
                    E["H"][rows, 0] = ndi.maximum_filter(lh, size=3)[iy, ix]
                    if gm is not None:
                        dd = lh - np.log1p(np.maximum(np.nan_to_num(gm), 0))
                        E["H"][rows, 1] = dd[iy, ix]
                        E["H"][rows, 2] = ndi.maximum_filter(dd, size=3)[iy, ix]
            f1, f3, f6 = get(q, "ffg1_q05"), get(q, "ffg3_q05"), get(q, "ffg6_q05")
            if f1 is not None:
                E["F"][rows, 0] = l1(f1)[iy, ix]
                E["F"][rows, 1] = l1(f3)[iy, ix]
                pk6 = get(v, f"{day}_aifs_pk6")
                if pk6 is not None:
                    E["F"][rows, 2] = np.clip(np.nan_to_num(pk6 / np.where(f6 > 0, f6, np.nan)), 0, 5)[iy, ix]
                if day == 1:
                    pk1 = get(v, "1_hrrr_pk1")
                    if pk1 is not None:
                        E["F"][rows, 3] = np.clip(np.nan_to_num(pk1 / np.where(f1 > 0, f1, np.nan)), 0, 5)[iy, ix]
            if day in (2, 3):
                gp, ap = get(s, f"{day - 1}_g5_mean24_in"), get(v, f"{day - 1}_aifs_tot")
                if gp is not None:
                    lg = np.log1p(np.maximum(np.nan_to_num(gp), 0))
                    E["A"][rows, 0] = lg[iy, ix]
                    E["A"][rows, 1] = ndi.maximum_filter(lg, size=3)[iy, ix]
                if ap is not None:
                    E["A"][rows, 2] = l1(ap)[iy, ix]
    return E


def main():
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 55: ECMWF instability on top of HFA (VALIDATION.md section 55)." if SEC55 else
             "Section 54: new Stage B inputs (VALIDATION.md section 54)."]
    z = np.load(CACHE)
    if SEC55:  # the cached v2.0 is replaced by the deployed HFA v2.0 (out of sample)
        z = {**{k: z[k] for k in z.files}, "p_v20": np.load(C.PROCESSED / "hfa_oof.npz")["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    if SEC55:
        fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = with_gconv(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)[0]
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    fit_v20.fit = lr_fit(1.0)
    V2 = fit_v20.v20_matrix(df)
    if SEC55:
        from scripts import hfa
        from scripts.ec_instability import ec_columns
        from scripts.fit_v20ec import extra
        V2 = np.hstack([V2, hfa.extra_columns(df)])
        gf = np.full(len(df), np.nan, np.float32)
        gf[fr.k.values] = fr.cape_max.to_numpy(np.float32)
        keys = df[["init", "day", "iy", "ix"]]
        cols = {**ec_columns(keys, "ec"), **ec_columns(keys, "ens")}
        E = {"F-ec": extra("ec", cols.get, gf), "F-ens": extra("ens", cols.get, gf)}
    else:
        E = extra_columns(df)
    for k, e in E.items():
        nz = (e != 0).any(1)
        lines.append(f"inputs {k}: rows with any non-zero value by day " + ", ".join(
            f"D{d} {nz[(df.day == d).to_numpy()].mean():.2f}" for d in (1, 2, 3)))

    def refit(X, day):
        fit_v12.rng = np.random.default_rng(0)
        p, *_ = fit_v20.preds(X, y, df, day, True)
        return p
    base = np.hstack([X12, V2])
    worst = 0.0
    for d in (1, 2, 3):
        m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
        worst = max(worst, float(np.nanmax(np.abs(refit(base, d)[m] - z["p_v20"][m]))))
    lines.append(f"reproduction check (v2.0 refit vs cached, Days 1-3): max |diff| {worst:.2e}")
    specs = {k: np.hstack([base, e]) for k, e in E.items()} if SEC55 else         {"H": np.hstack([base, E["H"]]), "F": np.hstack([base, E["F"]]), "A": np.hstack([base, E["A"]]),
         "HFA": np.hstack([base, E["H"], E["F"], E["A"]])}
    cands = {}
    for nm, X in specs.items():
        full = z["p_v20"].astype(float).copy()
        for d in TOUCH[nm]:
            m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
            full[m] = refit(X, d)[m]
        f2 = fr.copy()
        f2["p_v20"] = full[f2.k.values]
        cand = with_gconv(f2, deployed(f2, full, yw), sev)[0]
        a = cur.copy()
        for d in TOUCH[nm]:
            m = (df.day == d).to_numpy() & np.isfinite(cur)
            a[m] = cand[m]
        cands[nm] = a
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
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
                    elif d in TOUCH[k]:
                        prim.setdefault(k, []).append(bss(T1) > bss(T0))
            lines.append(f"fair BSS {tn:8s} Day {d}: " + ", ".join(row))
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
    paths = {"current": C.PROCESSED / "early_detect_preds_s49_current.npz"}
    if SEC55:
        paths["current"] = C.PROCESSED / "early_detect_preds_s55_current.npz"
        np.savez_compressed(paths["current"], **{**{q: z[q] for q in z}, "p_v20": cur})
    for k, a in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s{'55' if SEC55 else '54'}_{k}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z}, "p_v20": a})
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
        h = sum(st.get(("FG", 0.40, d), [0, 0])[0] for d in (1, 2, 3))
        n = sum(st.get(("FG", 0.40, d), [0, 0])[1] for d in (1, 2, 3))
        return h / max(n, 1)
    ev = {k: (wcsi(res[k][1]), pod40(res[k][1])) for k in res}
    lines.append("weighted event CSI / 40% POD (v2w, Days 1-3): " + ", ".join(f"{k} {a:.4f} / {b:.3f}" for k, (a, b) in ev.items()))
    wsp = {k: west_summer_pod(a, z, U)[0] for k, a in {"current": cur, **cands}.items()}
    lines.append("WEST Jun-Sep 15% event POD: " + ", ".join(f"{k} {v:.3f}" for k, v in wsp.items()))
    verdict = {}
    for k in cands:
        r1 = all(prim.get(k, [False])) and pooled[k][1] < 0.20
        r2 = ev[k][0] >= ev["current"][0]
        r3 = ev[k][1] >= 0.97 * ev["current"][1]
        r4 = gap[k] <= gap["current"] + 0.02
        r5 = wsp[k] >= 0.95 * wsp["current"]
        verdict[k] = r1 and r2 and r3 and r4 and r5
        lines.append(f"{k}: (1) {r1}; (2) {r2}; (3) {r3}; (4) {r4}; (5) {r5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if worst > 1e-6:
        lines.append("\nVERDICT: void - the reproduction check failed")
    elif passing:
        top = max(pooled[k][0] for k in passing)
        best = min([k for k in passing if top - pooled[k][0] < 0.0005], key=list(cands).index)
        sec = "55" if SEC55 else "54"
        lines.append(f"\nVERDICT: {best} passes (section {sec}); live change only with the user's OK")
    else:
        lines.append(f"\nVERDICT: no candidate passes (section {'55' if SEC55 else '54'})")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
