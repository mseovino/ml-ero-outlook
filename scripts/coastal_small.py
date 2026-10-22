"""Section 51: coastal-strip exemption from the small-area rule (rules: VALIDATION.md section 51, written before any
result). Candidates C-half / C-all vs the current rule on the deployed Day 1-3 first guess (section 49 "current").
    V2A_TAG=2run python -m scripts.coastal_small   -> output/coastal_small.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "coastal_small.txt"
L = grid.land_mask()
CORR = L & (grid.LAT2D >= 25.25) & (grid.LAT2D <= 26.95) & (grid.LON2D >= -80.55) & (grid.LON2D <= -79.95)


def coastal_mask():
    """CONUS land cells whose 0.5-deg box is >= 10% ocean, or with an 8-neighbour box >= 50% ocean (Natural Earth 50 m
    land; Great Lakes count as land), sampled on a 0.05-deg subgrid."""
    import cartopy.io.shapereader as shpreader
    from shapely import contains_xy
    from shapely.ops import unary_union
    land = unary_union(list(shpreader.Reader(shpreader.natural_earth("50m", "physical", "land")).geometries()))
    off = np.arange(-0.225, 0.2251, 0.05)
    oy, ox = np.meshgrid(off, off, indexing="ij")
    frac = np.zeros(L.shape)
    for j in range(grid.NY):
        lat = grid.LAT2D[j, 0] + oy.ravel()
        for i in range(grid.NX):
            lon = grid.LON2D[j, i] + ox.ravel()
            frac[j, i] = 1.0 - contains_xy(land, lon, lat).mean()
    nb = ndi.maximum_filter(frac, size=3)
    return L & ((frac >= 0.10) | (nb >= 0.50)), frac


COAST = None


def make_rule(mode, log=None):
    from scripts.early_detect_smallarea import BUF, MAX_PEAK, MIN_CELLS

    def rule(p):
        m = (p >= 0.05) & L
        if not m.any():
            return p
        buf = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=BUF) & L
        lab, n = ndi.label(buf, structure=np.ones((3, 3)))
        out = p.copy()
        for k in range(1, n + 1):
            g = (lab == k) & m
            if g.sum() < MIN_CELLS and p[g].max() < MAX_PEAK:
                share = (g & COAST).sum() / g.sum()
                keep = (mode == "C-half" and share >= 0.5) or (mode == "C-all" and share == 1.0)
                if keep:
                    if log is not None:
                        log.append(g.copy())
                    continue
                out[g] = np.minimum(out[g], 0.049)
        return out
    return rule


def main():
    global COAST
    import scripts.early_detect_smallarea as SA
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import gap45
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    COAST, frac = coastal_mask()
    np.save(SA.COASTAL_FILE, COAST)
    os.environ["SMALL_RULE_COASTAL"] = "C-half"  # hook and the logging rule here must agree
    g_ = np.where(COAST & (np.arange(L.size).reshape(L.shape) % 7 == 0), 0.10, 0.0)
    assert np.array_equal(SA.small_rule(g_), make_rule("C-half")(g_))
    os.environ.pop("SMALL_RULE_COASTAL")
    lines = ["Section 51: coastal-strip exemption from the small-area rule (VALIDATION.md section 51).",
             f"coastal cells: {int(COAST.sum())} of {int(L.sum())} land cells; SE FL corridor cells coastal: {int((COAST & CORR).sum())}/{int(CORR.sum())}"]
    z = np.load(CACHE)
    cur = np.load(C.PROCESSED / "early_detect_preds_s49_current.npz")["p_v20"].astype(float)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    sel = np.flatnonzero((z["day"] <= 3) & np.isfinite(cur))
    groups = pd.Series(sel).groupby([z["valid"][sel], z["day"][sel]]).indices
    rules = {"current": SA.small_rule}
    logs = {"C-half": [], "C-all": []}
    for k in logs:
        rules[k] = make_rule(k)
    post = {k: np.full(len(cur), np.nan) for k in rules}
    exempt = {k: [] for k in logs}  # (valid, day, cells, impact share, official share, region)
    for (v, d), j in groups.items():
        rows = sel[j]
        g = np.zeros(L.shape)
        g[z["iy"][rows], z["ix"][rows]] = cur[rows]
        base = SA.small_rule(g)
        post["current"][rows] = base[z["iy"][rows], z["ix"][rows]]
        yi = np.zeros(L.shape, bool); yi[z["iy"][rows], z["ix"][rows]] = imp[rows] > 0
        yo = np.zeros(L.shape, bool); yo[z["iy"][rows], z["ix"][rows]] = z["label"][rows] > 0
        for k in logs:
            lg = []
            out = make_rule(k, lg)(g)
            post[k][rows] = out[z["iy"][rows], z["ix"][rows]]
            for m_ in lg:
                lon, lat = grid.LON2D[m_].mean(), grid.LAT2D[m_].mean()
                reg = "Pacific" if lon < -114 else ("Gulf" if lat < 31.0 and lon < -81.0 else "Atlantic")
                exempt[k].append((int(v), int(d), int(m_.sum()), float(yi[m_].mean()), float(yo[m_].mean()), reg, bool((m_ & CORR).any())))
    for k, e in exempt.items():
        E = pd.DataFrame(e, columns=["valid", "day", "cells", "imp", "off", "reg", "corr"])
        if not len(E):
            lines.append(f"{k}: no groups exempted"); continue
        lines.append(f"{k}: {len(E)} groups exempted ({E.cells.sum()} cells); cell verification impact {np.average(E.imp, weights=E.cells):.2f}, "
                     f"official {np.average(E.off, weights=E.cells):.2f}; by region " +
                     ", ".join(f"{r} {int((E.reg == r).sum())} ({np.average(E[E.reg == r].imp, weights=E[E.reg == r].cells):.2f} impact)" for r in ("Atlantic", "Gulf", "Pacific") if (E.reg == r).any()) +
                     f"; touching SE FL corridor {int(E['corr'].sum())}")
    # (1) MRGL-level cell CSI on impact truth
    prim, res1 = {}, {}
    for d in (1, 2, 3, "all"):
        msk = np.zeros(len(cur), bool); msk[sel] = True
        if d != "all":
            msk &= z["day"] == d
        row = []
        for k, a in post.items():
            f_, o_ = a[msk] >= 0.05, imp[msk] > 0
            h, mi, fa = int((f_ & o_).sum()), int((~f_ & o_).sum()), int((f_ & ~o_).sum())
            res1[(d, k)] = h / (h + mi + fa)
            row.append(f"{k} {res1[(d, k)]:.4f} (h {h}, miss {mi}, fa {fa})")
        lines.append(f"(1) MRGL cell CSI impact, Day {d}: " + "; ".join(row))
    # (3) fair BSS
    bss_ok = {k: True for k in logs}
    for tn, yy in (("impact", imp), ("v2w", yw)):
        for d in (1, 2, 3):
            mm = (df.day == d).to_numpy() & np.isfinite(post["current"])
            T0 = fit_v20.cat_table(post["current"], yy, df, mm)
            row = [f"current {bss(T0):.4f}"]
            for k in logs:
                T1 = fit_v20.cat_table(post[k], yy, df, mm)
                row.append(f"{k} {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
                bss_ok[k] &= bss(T1) >= bss(T0) - 0.0005
            lines.append(f"(3) fair BSS {tn} Day {d}: " + ", ".join(row))
    # (4) office gap, Day 1
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([gg for _, gg in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~L] = ""
    z1 = {k: (np.where(z["day"] == 1, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}
    W1 = {(v, 4): c for (v, d), c in W.items() if d == 1}
    gap = {k: gap45(a, z1, W1, cell_cwa, tree, ids)[0] for k, a in post.items()}
    lines.append("(4) Day 1 office-scale gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gap.items()))
    # (2) weighted event CSI: the scorer applies the small-area rule itself -> patch it per candidate
    def wcsi(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (1, 2, 3):
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    ev, mrgl_ev = {}, {}
    p0 = C.PROCESSED / "early_detect_preds_s49_current.npz"
    for k in rules:  # the workers read the switch from the environment (scripts/early_detect_smallarea.small_rule)
        if k == "current":
            os.environ.pop("SMALL_RULE_COASTAL", None)
        else:
            os.environ["SMALL_RULE_COASTAL"] = k
        try:
            st = builds([(k, p0)], "ufvs_v2w_masked")[k][1]
        finally:
            os.environ.pop("SMALL_RULE_COASTAL", None)
        ev[k] = wcsi(st)
        mrgl_ev[k] = [st.get(("FG", 0.05, d), [0, 0, 0, 0]) for d in (1, 2, 3)]
    lines.append("(2) weighted event CSI (v2w, Days 1-3): " + ", ".join(f"{k} {v:.4f}" for k, v in ev.items()))
    lines.append("    5% events (hits / observed / false alarms / forecast objects) Days 1-3: " +
                 "; ".join(f"{k} " + " ".join(f"{a[0]}/{a[1]}/{a[2]}/{a[3]}" for a in v) for k, v in mrgl_ev.items()))
    # SE FL corridor report
    for k, a in post.items():
        row = []
        for d in (1, 2, 3):
            ii = sel[z["day"][sel] == d]
            Dd = pd.DataFrame({"v": z["valid"][ii], "c": CORR[z["iy"][ii], z["ix"][ii]], "p": a[ii], "y": imp[ii] > 0})
            Dd = Dd[Dd.c].groupby("v").agg(p=("p", "max"), y=("y", "any"))
            row.append(f"Day {d} impact days {int((Dd.y & (Dd.p >= .05)).sum())}/{int(Dd.y.sum())}, non-impact MRGL days {int((~Dd.y & (Dd.p >= .05)).sum())}")
        lines.append(f"SE FL corridor {k}: " + "; ".join(row))
    verdict = {}
    for k in logs:
        r1 = res1[("all", k)] > res1[("all", "current")]
        r2 = ev[k] >= 0.995 * ev["current"]
        r4 = gap[k] <= gap["current"] + 0.02
        verdict[k] = r1 and r2 and bss_ok[k] and r4
        lines.append(f"{k}: (1) {r1}; (2) {r2}; (3) {bss_ok[k]}; (4) {r4} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in logs if verdict[k]]
    if passing:
        top = max(res1[("all", k)] for k in passing)
        best = "C-all" if "C-all" in passing and top - res1[("all", "C-all")] <= 0.002 else max(passing, key=lambda k: res1[("all", k)])
        lines.append(f"\nVERDICT: {best} passes (section 51); live change only with the user's OK")
    else:
        lines.append("\nVERDICT: no candidate passes (section 51); the small-area rule stays as is")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
