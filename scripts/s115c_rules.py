"""VALIDATION.md section 115c: C + S(15) + MDT small-area rule D(N) + M(t), with the amended P3.
    python -m scripts.s115c_rules   -> output/s115c_rules.txt
"""
import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s115b_rules import slgt_small, mrgl_line

OUTF = C.OUTPUT / "s115c_rules.txt"
L = grid.land_mask()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def mdt_small(p, n_min, buf=60.0):
    fin = np.isfinite(p)
    q = np.where(fin, p, 0.0)
    m = (q >= 0.40) & L
    if not m.any():
        return p
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=buf) & L
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    out = p.copy()
    for k in range(1, n + 1):
        g = (lab == k) & m
        if g.sum() < n_min and q[g].max() < 0.70:
            out[g] = np.minimum(out[g], 0.399)
    return out


def verdict_c(R_):
    ok = {kk: v for kk, v in S.verdict(R_).items() if not kk[1].startswith("P3")}
    Lt = R_["lead"][2]
    g = Lt[:, 0] - Lt[:, 1]
    ok[("Days 1-5", "P3 lv2 (amended)")] = bool(np.mean(g >= 1) >= 2 * np.mean(g <= -1) and g.mean() >= 0.5)
    return ok, (g.mean(), np.mean(g >= 1), np.mean(g <= -1))


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    z = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["p"], ML)
    S15 = {k: slgt_small(a, 15) for k, a in GC.items()}
    variants = {"S15+M0.03 (ref)": {k: mrgl_line(a, 0.03) for k, a in S15.items()}}
    for n_min in (5, 10):
        Dg = {k: mdt_small(a, n_min) for k, a in S15.items()}
        for t in (0.03, 0.025):
            variants[f"S15+D{n_min}+M{t}"] = {k: mrgl_line(a, t) for k, a in Dg.items()}
    log(f"Section 115c, {dt.datetime.now():%Y-%m-%d %H:%M}")
    res_all = {}
    for name, G in variants.items():
        log(f"\n######## {name}")
        res = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(G, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
            ok, lead = verdict_c(R_)
            res[tr] = (R_, ok)
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items())
                + f" | SLGT+ lead mean {lead[0]:+.2f}, earlier {lead[1]:.0%}, later {lead[2]:.0%}")
        okI = res["I"][1]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0")
               if any(res[tr][1][kk] != okI[kk] for kk in okI if kk[1].startswith(("P2", "P4")))]
        bss = res["I"][0]["Days 1-3"]["bss_ML"]
        res_all[name] = (all(okI.values()), rev, bss)
        log(f"  => {name}: rule on I {'PASS' if all(okI.values()) else 'FAIL'}; reversals {rev or 'none'}; Days 1-3 BSS {bss:.4f}")
    order = ["S15+D5+M0.03", "S15+D10+M0.03", "S15+D5+M0.025", "S15+D10+M0.025"]
    passers = [k for k in order if res_all[k][0] and not res_all[k][1]]
    if passers:
        best = max(res_all[k][2] for k in passers)
        pick = next(k for k in order if k in passers and res_all[k][2] >= best - 0.002)
        log(f"\nSELECTION (115c.3): passers {passers}; selected {pick}")
        for sd in (1, 2):
            R_ = S.score(variants[pick], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: rule on I {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    else:
        log("\nSELECTION (115c.3): no variant passes; none selected")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
