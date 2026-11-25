"""VALIDATION.md section 115b: C + SLGT small-area rule S(N) + lower MRGL line M(t).
    python -m scripts.s115b_rules   -> output/s115b_rules.txt
"""
import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids

OUTF = C.OUTPUT / "s115b_rules.txt"
L = grid.land_mask()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def slgt_small(p, n_min, buf=60.0, peak=0.40):
    fin = np.isfinite(p)
    q = np.where(fin, p, 0.0)
    m = (q >= 0.15) & L
    if not m.any():
        return p
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=buf) & L
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    out = p.copy()
    for k in range(1, n + 1):
        g = (lab == k) & m
        if g.sum() < n_min and q[g].max() < peak:
            out[g] = np.minimum(out[g], 0.149)
    return out


def mrgl_line(p, t):
    return np.where(np.isfinite(p) & (p >= t) & (p < 0.05), 0.05, p)


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    z = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["p"], ML)
    variants = {"C": GC}
    for n_min in (8, 15):
        Sg = {k: slgt_small(a, n_min) for k, a in GC.items()}
        for t in (0.04, 0.03):
            variants[f"S{n_min}+M{t}"] = {k: mrgl_line(a, t) for k, a in Sg.items()}
    log(f"Section 115b, {dt.datetime.now():%Y-%m-%d %H:%M}")
    res_all = {}
    for name, G in variants.items():
        log(f"\n######## {name}")
        res = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(G, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
            ok = {kk: v for kk, v in S.verdict(R_).items() if kk[1] != "P3 lv1"}
            res[tr] = (R_, ok)
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items()))
        okI = res["I"][1]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0")
               if any(res[tr][1][kk] != okI[kk] for kk in okI if kk[1].startswith(("P2", "P4")))]
        bss = res["I"][0]["Days 1-3"]["bss_ML"]
        res_all[name] = (all(okI.values()), rev, bss)
        log(f"  => {name}: rule on I {'PASS' if all(okI.values()) else 'FAIL'}; reversals {rev or 'none'}; Days 1-3 BSS {bss:.4f}")
    order = ["S8+M0.04", "S15+M0.04", "S8+M0.03", "S15+M0.03"]
    passers = [k for k in order if res_all[k][0] and not res_all[k][1]]
    if passers:
        best = max(res_all[k][2] for k in passers)
        pick = next(k for k in order if k in passers and res_all[k][2] >= best - 0.002)
        log(f"\nSELECTION (115b.3): passers {passers}; selected {pick}")
        for sd in (1, 2):
            R_ = S.score(variants[pick], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok = {kk: v for kk, v in S.verdict(R_).items() if kk[1] != "P3 lv1"}
            log(f"  seed {sd}: rule on I {'PASS' if all(ok.values()) else 'FAIL'} "
                + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    else:
        log("\nSELECTION (115b.3): no variant passes; none selected")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
