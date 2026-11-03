"""Section 89 Step 1: D2b audit on sample A (VALIDATION.md section 89, frozen c5423c1). Descriptive / discovery only -
these are section 83's rows, so nothing here is confirmation. Coverage (FFG, v2w) and impact (FFW or reports) kept
apart; storm systems are the units of uncertainty.
    V2A_TAG=2run python -m scripts.audit89      -> output/audit89.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
from scipy.ndimage import label

from ero import config as C, grid
from scripts.edge82 import SAMPLE

REPORT = C.OUTPUT / "audit89.txt"
STRATA = ((0.15, 0.25), (0.25, 0.40), (0.40, 1.01))
NBOOT, SEED = 5000, 89
_lines = []


def log(s=""):
    print(s, flush=True)
    _lines.append(s)


def todate(x):
    x = int(x)
    return dt.date(x // 10000, x // 100 % 100, x % 100)


def storms(v, iy, ix, window=None, cross_day=True):
    """System id per row: 3-D connected components over (calendar day, iy, ix), full 3x3x3 connectivity
    (cross_day=False: same-day 8-connectivity only); window = N splits the calendar into N-day blocks first."""
    d0 = min(todate(x) for x in np.unique(v))
    t = np.array([(todate(x) - d0).days for x in v])
    st = np.ones((3, 3, 3), bool)
    if not cross_day:
        st[0] = st[2] = False
    ids = np.full(len(v), -1, np.int64)
    n = 0
    blocks = [np.arange(len(v))] if window is None else [np.flatnonzero(t // window == b) for b in np.unique(t // window)]
    for rows in blocks:
        tt = t[rows] - t[rows].min()
        A = np.zeros((tt.max() + 1, grid.NY, grid.NX), bool)
        A[tt, iy[rows], ix[rows]] = True
        lab, m = label(A, structure=st)
        ids[rows] = lab[tt, iy[rows], ix[rows]] - 1 + n
        n += m
    return ids, n


def oe_table(p, y, g, sid, nst, mask, tag, boot=True):
    """O/E of the score in G and N, and their ratio, per stratum; storm-block bootstrap 90% interval for the ratio."""
    rng = np.random.default_rng(SEED)
    out = []
    for lo, hi in STRATA:
        m = mask & (p >= lo) & (p < hi)
        cols = []
        for grp in (True, False):
            mm = m & (g == grp)
            cols += [np.bincount(sid[mm], weights=y[mm], minlength=nst), np.bincount(sid[mm], weights=p[mm], minlength=nst)]
        M = np.column_stack(cols)  # per storm: yG, pG, yN, pN
        tot = M.sum(0)
        oeG, oeN = tot[0] / tot[1] if tot[1] else np.nan, tot[2] / tot[3] if tot[3] else np.nan
        ratio = oeG / oeN if oeN else np.nan
        nG = int((M[:, 1] > 0).sum())
        nGe = int(((M[:, 1] > 0) & (M[:, 0] > 0)).sum())
        ci = (np.nan, np.nan)
        if boot and nG >= 5:
            act = np.flatnonzero(M[:, 1] + M[:, 3] > 0)
            Ma = M[act]
            r = []
            for _ in range(NBOOT):
                c = np.bincount(rng.integers(0, len(act), len(act)), minlength=len(act))
                s = c @ Ma
                r.append((s[0] / s[1]) / (s[2] / s[3]) if s[1] > 0 and s[2] > 0 and s[3] > 0 else np.nan)
            ci = tuple(np.nanpercentile(r, [5, 95]))
        mg, mn = m & g, m & ~g
        out.append(f"  {tag} score {lo:.2f}-{min(hi, 1):.2f}: G O/E {oeG:.2f} (rows {int(mg.sum())}, events {int(y[mg].sum())}, "
                   f"mean p {p[mg].mean() if mg.any() else np.nan:.3f}, storms {nG}, storms with event {nGe}) | N O/E {oeN:.2f} "
                   f"(rows {int(mn.sum())}, events {int(y[mn].sum())}, mean p {p[mn].mean() if mn.any() else np.nan:.3f}) | "
                   f"ratio G/N {ratio:.2f} [90% {ci[0]:.2f}, {ci[1]:.2f}]")
    return out


def main():
    import pandas as pd
    from scripts.doctrine_gate import HIGH_TAU, gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import hfa
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 89 Step 1: D2b audit, sample A (VALIDATION.md section 89, frozen c5423c1). Descriptive / discovery only: "
        "section 83's rows, not confirmation. Storm systems are the units of uncertainty.")
    c = np.load(C.PROCESSED / "ufvs_layers79.npz")
    dates = c["dates"].tolist(); Z = c["Z"].astype(bool)
    di = {d: i for i, d in enumerate(dates)}
    z0 = np.load(CACHE)
    zz = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", zz)
    load("v10")
    fr = frame()
    fr["p_v20"] = zz["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, zz["p_v20"].astype(float), yw)[k]
    sev = z0["sev"][k]
    conv, _, _ = gates(fr, pre, sev)
    day = fr.day.to_numpy(); vd = fr.valid.to_numpy(); region = fr.region.to_numpy()
    cape = fr.cape_max.to_numpy(float); ffg6 = fr.ffg6.to_numpy(float); pk1 = fr.hrrr_pk1.to_numpy(float)
    pk6 = np.fmax(fr.r_aifs_pk6.to_numpy(float) * ffg6, fr.r_ag_pk6.to_numpy(float) * ffg6)
    with np.errstate(invalid="ignore"):
        rate_low = np.where(day == 1, pk1 < 12.7, pk6 < 25.4)
        rate_known = np.where(day == 1, np.isfinite(pk1), np.isfinite(pk6))
        exempt = np.zeros(len(fr), bool)
        for d, t in HIGH_TAU.items():
            exempt |= (day == d) & (sev >= t) & (pre >= 0.40)
        pac = (region == "WEST") & (grid.LON2D[fr.iy, fr.ix] < -117)
        base = (day <= 3) & (pre >= 0.15) & np.isfinite(cape) & rate_known & ~pac & ~exempt
    insamp = (vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & np.isin(vd, dates)
    G_all = base & rate_low & (cape < 50)
    rep = insamp & (day <= 3)
    same = np.array_equal(G_all[rep], conv[rep])  # same check as section 83
    log(f"Sample A: valid {SAMPLE[0]}..{SAMPLE[1]}; G mask == doctrine_gate.gates conv mask on the base filter: {same}")
    if not same:
        log("STOP: population check failed")
        REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        return
    rows = np.flatnonzero(insamp & base)
    v, dd, rg, ca, p = vd[rows], day[rows], region[rows], cape[rows], pre[rows]
    iy, ix = fr.iy.values[rows], fr.ix.values[rows]
    g = G_all[rows]
    nlow = (rate_low[rows] & (ca >= 50))
    if os.environ.get("AUDIT89_DIAG"):  # storm-definition diagnostic: sizes only, no truth read
        for nm, kw in (("frozen: 3-D, whole period", {}), ("7-day blocks", {"window": 7}), ("3-day blocks", {"window": 3}),
                       ("same-day only", {"cross_day": False})):
            s, n = storms(v, iy, ix, **kw)
            sz = np.bincount(s)
            gs = np.unique(s[g])
            gsz = np.bincount(s[g])
            dur = [len(np.unique(v[s == i])) for i in np.argsort(sz)[-3:]]
            log(f"{nm:28s}: systems {n}, with G {len(gs)}; rows per system median {np.median(sz):.0f}, max {sz.max()} "
                f"({sz.max() / len(v):.1%} of rows); largest system's share of G rows {gsz.max() / g.sum():.1%}; "
                f"valid days in the 3 largest {dur}")
        return
    ti = np.array([di[x] for x in v])
    yF = Z[ti, 0, iy, ix].astype(float)
    yV = yw[k][rows].astype(float)
    imp, _, _ = impact_labels(pd.DataFrame({"valid": v, "iy": iy, "ix": ix}))
    Y = {"coverage FFG": yF, "coverage v2w": yV, "impact (FFW or reports)": imp.astype(float)}
    sid, nst = storms(v, iy, ix, window=7)  # amendment S1: 7-day blocks primary
    gs = np.unique(sid[g])
    log(f"Rows {len(rows)} (G {int(g.sum())}, N {int((~g).sum())}, N_low {int(nlow.sum())}); valid days {len(np.unique(v))}; "
        f"storm systems {nst}, with any G row {len(gs)}")
    sz = np.bincount(sid)
    log(f"Storm systems (amendment S1: 7-day blocks): rows per system median {np.median(sz):.0f}, p90 {np.percentile(sz, 90):.0f}, "
        f"max {sz.max()} ({sz.max() / len(rows):.1%} of rows); largest system's share of G rows {np.bincount(sid[g]).max() / g.sum():.1%}")
    for tn, y in Y.items():
        log(f"\n== {tn} ==")
        for line in oe_table(p, y, g, sid, nst, np.ones(len(p), bool), "all regions, Days 1-3"):
            log(line)
        # secondary contrast: G vs N_low (CAPE isolated within low-rate rows)
        keep = g | nlow
        for line in oe_table(p, y, g, sid, nst, keep, "G vs N_low (low rate, CAPE >= 50)"):
            log(line)
    log("\n== Sensitivity of the pooled G vs N ratio to the storm definition (reported only; never selected by result) ==")
    for nm, kw in (("3-day blocks", {"window": 3}), ("same-day only", {"cross_day": False})):
        s2, n2 = storms(v, iy, ix, **kw)
        for tn, y in Y.items():
            for line in oe_table(p, y, g, s2, n2, np.ones(len(p), bool), f"{nm}, {tn}"):
                log(line)
    log("\n== Breakdowns, impact truth (point estimates; bootstrap only for the pooled tables above) ==")
    yI = Y["impact (FFW or reports)"]
    warm = np.isin(np.array([todate(x).month for x in v]), [5, 6, 7, 8, 9])
    for nm, m in [(f"region {r}", rg == r) for r in ("NE", "SE", "MDWST", "PLAINS", "WEST")] + \
                 [("warm May-Sep", warm), ("cool Oct-Apr", ~warm)] + [(f"Day {d}", dd == d) for d in (1, 2, 3)]:
        for line in oe_table(p, yI, g, sid, nst, m, nm, boot=False):
            log(line)
    log("\n== Same breakdowns, coverage FFG ==")
    for nm, m in [(f"region {r}", rg == r) for r in ("NE", "SE", "MDWST", "PLAINS", "WEST")] + \
                 [("warm May-Sep", warm), ("cool Oct-Apr", ~warm)]:
        for line in oe_table(p, Y["coverage FFG"], g, sid, nst, m, nm, boot=False):
            log(line)
    REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    log(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
