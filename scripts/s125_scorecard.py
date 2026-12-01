"""Section 125: step 2 scorecard, WPC / first guess / shadow vs the locked PP-IS (v5 since 2026-12-01, VALIDATION 128; PP_VERSION=v4 for 124.11, 125).
    python -m scripts.s125_scorecard SITE_DIR       -> output/s125_scorecard.txt (backtest + out of sample)
    python -m scripts.s125_scorecard oos SITE_DIR   -> output/s125_oos_<last day>.txt (out of sample only; rolling)
SITE_DIR = published map data (inits.json + <init>.json): the public site's gh-pages branch, map/ folder.
Before a rolling run, refresh damage tags (scripts.s124_tags) and IEM reports (scripts.s124_lsr pull + build; delete the
current month's raw file first so it is pulled again). Descriptive; no pass/fail; PP v4, metrics and seeds as section 125.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s124_pp import L, NAMES, PPV, catgrid, pp_backtest, pp_oos, ppv, products_backtest, products_oos, reports, tags, tags_v5

OUTF = C.OUTPUT / ("s125_scorecard.txt" if PPV == "v4" else f"s125_scorecard_{PPV}.txt")
PRODS = ("WPC", "first_guess", "shadow")
TH = (1, 2, 3, 4)
K3 = np.ones((3, 3), bool)
lines = []


def log(s=""):
    s = ppv(s)
    print(s, flush=True)
    lines.append(s)


def counts(c, pp):
    """Per threshold: hits, misses, false alarms; tolerant hits (product cell near PP), tolerant detections; day flags."""
    out = np.zeros((len(TH), 9))
    for j, t in enumerate(TH):
        f, o = (c >= t) & L, (pp >= t) & L
        fo = ndi.binary_dilation(o, structure=K3) & L
        ff = ndi.binary_dilation(f, structure=K3) & L
        out[j] = ((f & o).sum(), (~f & o).sum(), (f & ~o).sum(),
                  (f & fo).sum(), f.sum(), (o & ff).sum(), o.sum(), o.any() and f.any(), f.any() and not o.any())
    return out


def csi(a):                       # a: [..., 9] summed
    return a[..., 0] / np.maximum(a[..., 0] + a[..., 1] + a[..., 2], 1)


def csi_tol(a):                   # tolerant: hits = mean of (forecast cells near obs, obs cells near forecast)
    fa = a[..., 4] - a[..., 3]
    mi = a[..., 6] - a[..., 5]
    h = 0.5 * (a[..., 3] + a[..., 5])
    return h / np.maximum(h + fa + mi, 1)


def run(label, dates, Y_of, P, TG, RP, REG, backtest=False):
    log(f"\n=================== {label} ===================")
    z0 = np.zeros_like(L)
    PP, rows = (pp_backtest(dates) if backtest else {}), {}
    for v in ([] if backtest else dates):
        y = Y_of(v)
        if y is None or v not in TG:
            continue
        con, cat = TG[v]
        rep, s2 = RP.get(v, (z0, z0))
        PP[v] = pp_oos(y.astype(bool) & L, con, cat, rep, s2)[1]
    for d in (1, 2, 3):
        rows[d] = [v for v in PP if all((v, d) in P[n] for n in PRODS)]
    log(f"PP v4 days {len(PP)} ({min(PP)}..{max(PP)}); common rows Day 1/2/3: " + " / ".join(str(len(rows[d])) for d in (1, 2, 3)))
    hasH = {n: any(catgrid(a).max() >= 4 for a in P[n].values()) for n in PRODS}
    A = {}                        # (product, day) -> array [ndays, TH, 9]
    for n in PRODS:
        for d in (1, 2, 3):
            A[(n, d)] = np.array([counts(catgrid(P[n][(v, d)]), PP[v]) for v in rows[d]])
    for d in (1, 2, 3):
        log(f"\n-- Day {d} (n {len(rows[d])} days) --")
        log(f"  {'product':12s} {'thr':5s} {'CSI':>6s} {'CSItol':>6s} {'POD':>5s} {'FAR':>5s} {'bias':>5s}  {'dayhit':>6s} {'dayFA':>6s}  CSI - WPC [95% CI]  (seed 2 CI)")
        for j, t in enumerate(TH):
            if t == 4 and not any(hasH.values()):
                continue
            nd = len(rows[d])
            for n in PRODS:
                if t == 4 and not hasH[n]:
                    continue
                a = A[(n, d)][:, j].sum(0)
                pod = a[0] / max(a[0] + a[1], 1)
                far = a[2] / max(a[0] + a[2], 1)
                bias = a[4] / max(a[6], 1)
                ppd = A[(n, d)][:, j, 7].sum()                                   # days PP has it and product too
                ppdays = max((A[(n, d)][:, j, 6] > 0).sum(), 1)
                s = f"  {n:12s} {NAMES[t]:5s} {csi(a):6.3f} {csi_tol(a):6.3f} {pod:5.2f} {far:5.2f} {bias:5.2f}  " \
                    f"{ppd / ppdays:6.0%} {A[(n, d)][:, j, 8].sum() / max(nd - ppdays, 1):6.0%}"
                if n != "WPC" and (t < 4 or hasH["WPC"]):
                    W = A[("WPC", d)][:, j]
                    X = A[(n, d)][:, j]
                    diff = csi(X.sum(0)) - csi(W.sum(0))
                    ci = []
                    for seed in (125, 2):
                        rng = np.random.default_rng(seed)
                        bs = []
                        for _ in range(1000):
                            k = rng.integers(0, nd, nd)
                            bs.append(csi(X[k].sum(0)) - csi(W[k].sum(0)))
                        ci.append(np.percentile(bs, [2.5, 97.5]))
                    s += f"  {diff:+.3f} [{ci[0][0]:+.3f}, {ci[0][1]:+.3f}]  ({ci[1][0]:+.3f}, {ci[1][1]:+.3f})"
                log(s)
    log("\nDay 1 exact-category contingency: product category (rows) vs PP v4 (columns none..HIGH), share of each row")
    for n in PRODS:
        M = np.zeros((5, 5))
        for v in rows[1]:
            np.add.at(M, (catgrid(P[n][(v, 1)])[L], PP[v][L]), 1)
        log(f"  {n}:")
        for j in range(5):
            if M[j].sum():
                log(f"    {NAMES[j]:5s} (n {int(M[j].sum()):7d}): " + " ".join(f"{x / M[j].sum():.3f}" for x in M[j]))
        log(f"    PP column totals: " + " ".join(f"{NAMES[j]} {int(M[:, j].sum())}" for j in range(5)))
    log("\nMDT+ cell CSI by region, Day 1 (product cells n in parentheses)")
    for r in sorted(np.unique(REG[L])):
        R = (REG == r) & L
        out = []
        for n in PRODS:
            h = m = f = 0
            for v in rows[1]:
                c, o = (catgrid(P[n][(v, 1)]) >= 3) & R, (PP[v] >= 3) & R
                h += (c & o).sum(); m += (~c & o).sum(); f += (c & ~o).sum()
            out.append(f"{n} {h / max(h + m + f, 1):.3f} ({h + f})")
        ppn = sum(int(((PP[v] >= 3) & R).sum()) for v in rows[1])
        log(f"  {str(r):12s} PP MDT+ cells {ppn:6d}: " + "; ".join(out))


def main():
    oos = sys.argv[1] == "oos"
    site = Path(sys.argv[2] if oos else sys.argv[1])
    TG, RP, REG = tags(), reports(), S.regions()
    log("Section 125 step 2 scorecard vs PP-IS v4 (locked, 124.11). Descriptive.")
    log("CSI/POD/FAR/bias: cells vs PP v4 >= threshold. CSItol: 1-cell (~50 km) tolerance. dayhit: share of days with PP >= thr")
    log("where the product also has >= thr; dayFA: share of days without PP >= thr where the product has it.")
    log("Caveat: PP is built from the impact truth the ML model trains on; WPC forecasts are not. Comparison favours impact-coverage products.")
    if not oos:
        d, Y, P = products_backtest()
        run("BACKTEST 2025-07-02..2026-10-04", d, Y, P, TG, RP, REG, backtest=True)
    d, Y, P = products_oos(site)
    if PPV == "v5":                       # damage tags on the same majority timing (filled by products_oos)
        TG = tags_v5()
    late = [v for v in d if v not in TG or v > max(RP)]
    if late:
        log(f"note: {len(late)} final-truth days lack damage tags or IEM reports and are left out ({late[0]}..{late[-1]}); "
            "refresh with scripts.s124_tags and scripts.s124_lsr pull/build first")
    d = [v for v in d if v not in late]
    run("OUT OF SAMPLE 2026-10-14.. (published grids, final truth)", d, Y, P, TG, RP, REG)
    out = C.OUTPUT / f"s125_oos_{max(d)}{'' if PPV == 'v4' else '_' + PPV}.txt" if oos else OUTF
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
