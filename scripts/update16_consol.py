"""Section 49c: consolidating the 16Z update's areas (rules: VALIDATION.md section 49c, written before any result).
Base = section 49 candidate U (data/processed/early_detect_preds_s49_U.npz, Day 1 rows); current = the 00Z Day 1 first
guess (..._s49_current.npz). Candidates A1 / A2 (Gaussian smoothing sigma 1.0 / 1.5 cells, land-normalised), B (minimum
areas), A1+B; diagnostic: B on the 00Z first guess.
    V2A_TAG=2run python -m scripts.update16_consol   -> output/update16_consol.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "update16_consol.txt"
L = grid.land_mask()
NORM = {s: ndi.gaussian_filter(L.astype(float), s) for s in (1.0, 1.5)}


def smooth(g, s):
    return np.where(L, ndi.gaussian_filter(np.where(L, g, 0.0), s) / np.maximum(NORM[s], 1e-6), 0.0)


def min_areas(g):
    g = g.copy()
    lab, n = ndi.label((g >= 0.15) & L, structure=np.ones((3, 3)))
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 6 and g[m].max() < 0.40:
            g[m] = np.minimum(g[m], 0.14)
    lab, n = ndi.label((g >= 0.40) & L, structure=np.ones((3, 3)))
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 4:
            g[m] = np.minimum(g[m], 0.39)
    return g


def apply_day1(arr, z, fn):
    out = arr.copy()
    d1 = np.flatnonzero(z["day"] == 1)
    for init, j in pd.Series(d1).groupby(z["init"][d1]).indices.items():
        rows = d1[j]
        g = np.zeros((grid.NY, grid.NX))
        g[z["iy"][rows], z["ix"][rows]] = np.nan_to_num(arr[rows])
        out[rows] = fn(g)[z["iy"][rows], z["ix"][rows]]
    return out


def main():
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 49c: consolidating the 16Z update's areas (VALIDATION.md section 49c)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    cur = np.load(C.PROCESSED / "early_detect_preds_s49_current.npz")["p_v20"].astype(float)
    base = np.load(C.PROCESSED / "early_detect_preds_s49_U.npz")["p_v20"].astype(float)
    cands = {"A1": apply_day1(base, z, lambda g: smooth(g, 1.0)), "A2": apply_day1(base, z, lambda g: smooth(g, 1.5)),
             "B": apply_day1(base, z, min_areas), "A1+B": apply_day1(base, z, lambda g: min_areas(smooth(g, 1.0)))}
    diag = {"U (no consolidation)": base, "00Z + B (diagnostic)": apply_day1(cur, z, min_areas)}
    allc = {**cands, **diag}
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    mm = (df.day == 1).to_numpy() & np.isfinite(cur)
    prim = {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, yy, df, mm)
        for k, a in allc.items():
            T1 = fit_v20.cat_table(a, yy, df, mm)
            lines.append(f"Day 1 fair BSS {tn:8s}: 00Z {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
            if tn == "impact":
                prim[k] = bss(T1) > bss(T0)
    for k, a in {"00Z": cur, **allc}.items():
        lines.append(f"cells >= 15% / >= 40% Day 1: {k} {int((a[mm] >= .15).sum())} / {int((a[mm] >= .4).sum())}")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~L] = ""
    z1 = {k: (np.where(z["day"] == 1, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}
    W1 = {(v, 4): c for (v, d), c in W.items() if d == 1}
    gap = {k: gap45(a, z1, W1, cell_cwa, tree, ids)[0] for k, a in {"current": cur, **allc}.items()}
    lines.append("Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    paths = [("current", C.PROCESSED / "early_detect_preds_s49_current.npz")]
    for k, a in allc.items():
        p = C.PROCESSED / f"early_detect_preds_s49c_{k.replace('+', 'p').replace(' ', '_').replace('(', '').replace(')', '')}.npz"
        np.savez_compressed(p, **{**{q: z[q] for q in z.files}, "p_v20": a})
        paths.append((k, p))
    res = builds(paths, "ufvs_v2w_masked")

    def wcsi1(st):
        ws = wt = 0.0
        for lv in LEVELS:
            h, n, fa, nf = st.get(("FG", lv, 1), [0, 0, 0, 0])
            if n >= 10 and lv in WEIGHTS:
                ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod1 = lambda st: st[("FG", 0.40, 1)][0] / max(st[("FG", 0.40, 1)][1], 1)
    lines.append("Day 1 (v2w): weighted CSI " + ", ".join(f"{k} {wcsi1(res[k][1]):.4f}" for k in res) + "; 40% POD " +
                 ", ".join(f"{k} {pod1(res[k][1]):.3f}" for k in res))
    for lv in (0.15, 0.40):
        lines.append(f"   {int(lv * 100)}% objects (forecast / false alarms): " + ", ".join(
            f"{k} {res[k][1][('FG', lv, 1)][3]}/{res[k][1][('FG', lv, 1)][2]}" for k in res))
    wsp = {k: west_summer_pod(a, z, U) for k, a in {"current": cur, **allc}.items()}
    lines.append("WEST Jun-Sep 15% POD (Days 1-3, only Day 1 differs): " + ", ".join(f"{k} {p_:.3f}" for k, (p_, n) in wsp.items()))
    verdict = {}
    for k in cands:
        r2 = wcsi1(res[k][1]) >= 1.00 * wcsi1(res["current"][1])
        r3 = pod1(res[k][1]) >= 0.97 * pod1(res["current"][1])
        r4 = gap[k] <= gap["current"] + 0.02
        r5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = prim[k] and r2 and r3 and r4 and r5
        lines.append(f"{k}: (1) impact BSS {prim[k]}; (2) CSI {r2}; (3) 40% POD {r3}; (4) office gap {r4}; (5) West summer {r5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if passing:
        Ti = {k: bss(fit_v20.cat_table(cands[k], imp, df, mm)) for k in passing}
        top = max(Ti.values())
        best = min([k for k in passing if top - Ti[k] < 0.0005], key=["B", "A1", "A2", "A1+B"].index)
        lines.append(f"\nVERDICT: U + {best} passes (section 49c); live change only with the user's OK")
    else:
        lines.append("\nVERDICT: no candidate passes (section 49c); the informal update stays")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
