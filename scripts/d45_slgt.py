"""Section 46: Days 4-5 SLGT object rule (rules: VALIDATION.md section 46 + the standing standard).

Per Day 4-5 map, after W+G: land objects of >= 15% cells (8-neighbour); a removed object's cells -> 0.14 (MRGL).
    S  : remove objects with < 10 cells and peak < 0.25
    P  : remove objects with peak < 0.20
    SP : keep only if peak >= 0.20 and (>= 10 cells or peak >= 0.25)
Compared with the deployed Days 4-5 (v1.2 + W + G).  slgt_rule() is the live function.
    V2A_TAG=2run python -m scripts.d45_slgt   -> output/d45_slgt.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "d45_slgt.txt"
RULES = ("S", "P", "SP")


def keep(kind, n, peak):
    if kind == "S":
        return n >= 10 or peak >= 0.25
    if kind == "P":
        return peak >= 0.20
    if kind == "SP":
        return peak >= 0.20 and (n >= 10 or peak >= 0.25)
    raise ValueError(kind)


def slgt_rule(p, kind):
    """Section 46 rule on a (NY, NX) Day 4-5 probability map -> (map, objects removed, cells removed)."""
    out = p.copy()
    lab, n = ndi.label((np.nan_to_num(p) >= 0.15) & grid.land_mask(), structure=np.ones((3, 3)))
    no = nc = 0
    for k in range(1, n + 1):
        m = lab == k
        if not keep(kind, int(m.sum()), float(p[m].max())):
            out[m] = 0.14
            no += 1
            nc += int(m.sum())
    return out.astype(p.dtype), no, nc


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20
    from scripts.d45_base import wg
    from scripts.d45_fixes import frame45, gap45, west_summer_pod45
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 46: Days 4-5 SLGT object rule (VALIDATION.md section 46)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    df, _ = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all()
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    q = wg(fr, fr.p_v12.to_numpy(float))
    base = z["p_v12"].astype(float)
    cur = base.copy(); cur[fr.k.values] = q
    arrays = {"current": cur}
    L = grid.land_mask()
    for kind in RULES:
        r = q.copy()
        no = nc = nmap = nsl = 0
        for _, idx in fr.groupby(["valid", "day"]).indices.items():
            g = np.full((grid.NY, grid.NX), np.nan)
            g[fr.iy.values[idx], fr.ix.values[idx]] = q[idx]
            g2, a, b = slgt_rule(g, kind)
            r[idx] = g2[fr.iy.values[idx], fr.ix.values[idx]]
            no += a; nc += b; nmap += 1
            nsl += bool(((np.nan_to_num(g2) >= 0.15) & L).any())
        a_ = base.copy(); a_[fr.k.values] = r
        arrays[kind] = a_
        lines.append(f"{kind}: removed {no} objects / {nc} cells; maps with SLGT+ {nsl}/{nmap} ({nsl / nmap:.0%})")
    land = L[fr.iy.values, fr.ix.values]
    nsl0 = sum(bool(((np.nan_to_num(q[idx]) >= 0.15) & land[idx]).any()) for _, idx in fr.groupby(["valid", "day"]).indices.items())
    lines.append(f"current: maps with SLGT+ {nsl0}")
    print("\n".join(lines), flush=True)
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base)
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    rr = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr["dates"].tolist(), rr["obs"].astype(bool)))
    imp = np.zeros(len(yo))
    for v, idx in fr.groupby("valid").indices.items():
        if v in F:
            imp[fr.k.values[idx]] = F[v][fr.iy.values[idx], fr.ix.values[idx]] | (R[v][fr.iy.values[idx], fr.ix.values[idx]] if v in R else False)
    sc = {}
    for tn, y in (("impact", imp), ("v2w", yw), ("official", yo)):
        T0 = fit_v20.cat_table(cur, y, df, m45)
        for k in RULES:
            T1 = fit_v20.cat_table(arrays[k], y, df, m45)
            pw = p_worse(T1, T0)
            sc[(tn, k)] = (bss(T0), bss(T1), pw)
            lines.append(f"fair BSS Days 4-5 {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {pw:.0%})")
    print("BSS done", flush=True)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    Wd = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~L] = ""
    gaps = {}
    for k, a in arrays.items():
        gaps[k], rate, cnt = gap45(a, z, Wd, cell_cwa, tree, ids)
        lines.append(f"office-scale Days 4-5 {k:8s}: gap {gaps[k]:.3f}; our CWA LSR rate MRGL/SLGT/MDT " +
                     " / ".join(f"{rate[('ours', c)]:.0%} (n={cnt[('ours', c)][0]})" for c in (1, 2, 3)) +
                     "; WPC " + " / ".join(f"{rate[('wpc', c)]:.0%} (n={cnt[('wpc', c)][0]})" for c in (1, 2, 3)))
    print("office scale done", flush=True)
    paths = {}
    for k, a in arrays.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s46_{k}.npz"
        np.savez_compressed(paths[k], **{**{q_: z[q_] for q_ in z.files}, "p_v12": a})
    res = builds([(k, pth) for k, pth in paths.items()], "ufvs_v2w_masked")

    def wcsi45(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (4, 5):
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod15 = lambda st: sum(st[("FG", 0.15, d)][0] for d in (4, 5)) / max(sum(st[("FG", 0.15, d)][1] for d in (4, 5)), 1)
    for k in res:
        lines.append(f"Days 4-5 (v2w): {k:8s} weighted CSI {wcsi45(res[k][1]):.4f}; 15% POD {pod15(res[k][1]):.3f}")
    wsp = {k: west_summer_pod45(a, z, U) for k, a in arrays.items()}
    lines.append("WEST Jun-Sep 15% event POD Days 4-5: " + ", ".join(f"{k} {p_:.3f} (n={n})" for k, (p_, n) in wsp.items()))
    verdict = {}
    for k in RULES:
        prim = sc[("impact", k)][1] >= sc[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res[k][1]) >= 0.97 * pod15(res["current"][1])
        g2 = wcsi45(res[k][1]) >= 0.97 * wcsi45(res["current"][1]) and sc[("official", k)][1] >= sc[("official", k)][0] - 0.005
        g3 = not (sc[("impact", k)][1] < sc[("impact", k)][0] - 0.001 and sc[("impact", k)][2] >= 0.8)
        g5 = wsp[k][0] >= 0.95 * wsp["current"][0]
        verdict[k] = prim and g1 and g2 and g3 and g5
        lines.append(f"{k}: primary {prim}; G1 {g1}; G2 {g2}; G3 {g3}; G4 n/a; G5 {g5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in RULES if verdict[k]]
    if passing:
        best = min(passing, key=lambda k: gaps[k])
        best = min([k for k in passing if gaps[k] - gaps[best] < 0.01], key=RULES.index)
        lines.append(f"\nVERDICT: adopt {best} for Days 4-5 (section 46)")
    else:
        lines.append("\nVERDICT: not adopted; nothing changes (section 46)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
