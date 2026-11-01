"""Section 83: does CAPE add calibration information beyond the Layer 1 score in low-rate cells? (VALIDATION.md section 83;
feasibility only, no live use). Out-of-sample logistic recalibration M0 (score + lead) vs M1 (+ natural cubic spline in
log(1 + CAPE)), on FFG and flash-flood impact truth.
    V2A_TAG=2run python -m scripts.capecal83   -> output/capecal83.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts.edge82 import SAMPLE, ci

REPORT = C.OUTPUT / "capecal83.txt"
KNOTS = np.log1p([25.0, 50.0, 100.0, 200.0])
EMBARGO = 10
NBOOT = 2000
_lines = []


def log(s):
    print(s, flush=True)
    _lines.append(s)


def ncs(x):
    """Natural cubic spline basis in x with KNOTS (ESL 5.2.1): x and K-2 truncated-power terms."""
    K = KNOTS
    d = lambda k: (np.clip(x - K[k], 0, None) ** 3 - np.clip(x - K[-1], 0, None) ** 3) / (K[-1] - K[k])
    return np.column_stack([x] + [d(k) - d(len(K) - 2) for k in range(len(K) - 2)])


def design(p, day, cape, with_cape):
    lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    cols = [lp, (day == 2).astype(float), (day == 3).astype(float)]
    X = np.column_stack(cols)
    if with_cape:
        X = np.column_stack([X, ncs(np.log1p(np.clip(cape, 0, None)))])
    return X


def todate(x):
    return dt.date(x // 10000, x // 100 % 100, x % 100)


def oos(p, day, cape, y, v):
    """Leave-one-month-out (+-EMBARGO days) predictions for M0 and M1; also the M1 CAPE effect per fold."""
    dts = np.array([todate(x) for x in v])
    mon = v // 100
    q0, q1 = np.full(len(y), np.nan), np.full(len(y), np.nan)
    grid_c = np.array([0, 10, 25, 50, 75, 100, 150, 200, 400, 1000.0])
    effects = []
    X0, X1 = design(p, day, cape, False), design(p, day, cape, True)
    mu, sd = X1.mean(0), X1.std(0) + 1e-9
    for m in np.unique(mon):
        te = mon == m
        lo, hi = dts[te].min() - dt.timedelta(days=EMBARGO), dts[te].max() + dt.timedelta(days=EMBARGO)
        tr = ~((dts >= lo) & (dts <= hi))
        if y[tr].sum() < 20:
            continue
        f0 = LogisticRegression(C=1e6, max_iter=2000).fit((X0[tr] - mu[:3]) / sd[:3], y[tr])
        f1 = LogisticRegression(C=1e6, max_iter=2000).fit((X1[tr] - mu) / sd, y[tr])
        q0[te] = f0.predict_proba((X0[te] - mu[:3]) / sd[:3])[:, 1]
        q1[te] = f1.predict_proba((X1[te] - mu) / sd)[:, 1]
        B = ncs(np.log1p(grid_c))
        w = f1.coef_[0][3:] / sd[3:]
        eff = B @ w
        effects.append(eff - eff[-1])  # log-odds shift relative to CAPE 1000
    return q0, q1, grid_c, np.array(effects)


def bboot(a, b, y, v, seed=83):
    blk = np.array([(todate(x) - dt.date(2025, 7, 2)).days // 7 for x in v])
    ub, inv = np.unique(blk, return_inverse=True)
    da = np.bincount(inv, weights=(a - y) ** 2 - (b - y) ** 2)
    nn = np.bincount(inv).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(ub), (NBOOT, len(ub)))
    return da[pick].sum(1) / nn[pick].sum(1)  # Brier(a) - Brier(b) per resample


def brier(q, y):
    return float(np.mean((q - y) ** 2))


def logloss(q, y):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def oe(q, y, m):
    return float(y[m].sum() / q[m].sum()) if q[m].sum() > 0 else np.nan


def analyse(tag, p, day, cape, Y, v, rg, mon, decide):
    res = {}
    log(f"\n===== {tag}: rows {len(p)}, valid days {len(np.unique(v))} =====")
    for tn, y in Y.items():
        q0, q1, gc, eff = oos(p, day, cape, y, v)
        ok = np.isfinite(q0) & np.isfinite(q1)
        log(f"\n-- {tn}: rows scored {int(ok.sum())}, events {int(y[ok].sum())}")
        b_raw, b0, b1 = brier(p[ok], y[ok]), brier(q0[ok], y[ok]), brier(q1[ok], y[ok])
        d = bboot(q1[ok], q0[ok], y[ok], v[ok])
        pb = float(np.mean(d < 0))
        log(f"Brier: unadjusted score {b_raw:.5f}; M0 {b0:.5f}; M1 {b1:.5f}; M1-M0 {b1 - b0:+.6f} "
            f"[{np.percentile(d, 5):+.6f}, {np.percentile(d, 95):+.6f}]; P(M1 better) {pb:.1%}")
        log(f"Log loss: unadjusted {logloss(p[ok], y[ok]):.5f}; M0 {logloss(q0[ok], y[ok]):.5f}; M1 {logloss(q1[ok], y[ok]):.5f}")
        c1 = b1 < b0 and pb >= 0.95
        rel = []
        c2 = True
        for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 1e9)):
            m = ok & (cape >= lo) & (cape < hi)
            r = (oe(p, y, m), oe(q0, y, m), oe(q1, y, m))
            rel.append(f"CAPE {lo:.0f}-{hi if hi < 1e8 else 'inf'}: n {int(m.sum())} O/E raw {r[0]:.2f} M0 {r[1]:.2f} M1 {r[2]:.2f}")
            if hi <= 100:
                c2 &= abs(r[2] - 1) < abs(r[1] - 1)
        log("Reliability: " + "; ".join(rel))
        subs = {"Days 2-3": day >= 2, "warm (May-Sep)": np.isin(mon % 100, [5, 6, 7, 8, 9]),
                "cool (Oct-Apr)": ~np.isin(mon % 100, [5, 6, 7, 8, 9]), "PLAINS+MDWST": np.isin(rg, ["PLAINS", "MDWST"]),
                "NE+SE": np.isin(rg, ["NE", "SE"]), "Day 1 (not required)": day == 1}
        c3 = True
        out = []
        for sn, sm in subs.items():
            m = ok & sm
            if m.sum() == 0:
                out.append(f"{sn}: -")
                continue
            dd = brier(q1[m], y[m]) - brier(q0[m], y[m])
            out.append(f"{sn}: {dd:+.6f} (n {int(m.sum())}, ev {int(y[m].sum())})")
            if "not required" not in sn and "WEST" not in tag:
                c3 &= dd <= 0
        log("Consistency M1-M0 Brier: " + "; ".join(out))
        if len(eff):
            med, lo5, hi95 = np.median(eff, 0), np.percentile(eff, 5, 0), np.percentile(eff, 95, 0)
            log("M1 CAPE effect (log-odds vs CAPE 1000; median [5-95% over folds]): " +
                "; ".join(f"{g:.0f}: {a:+.2f} [{b:+.2f},{c:+.2f}]" for g, a, b, c in zip(gc, med, lo5, hi95)))
        log(f"Criteria: (1) Brier {c1}; (2) reliability CAPE < 100 {c2}; (3) consistency {c3}")
        res[tn] = (c1, c2, c3)
    if decide:
        inc = {t: all(r) for t, r in res.items()}
        part = {t: r[0] and not all(r) for t, r in res.items()}
        if inc["FFG"] and inc["impact"]:
            v_ = "INCREMENTAL ON BOTH"
        elif inc["impact"] and not part["FFG"]:
            v_ = "INCREMENTAL ON IMPACT ONLY"
        elif inc["FFG"] and not part["impact"]:
            v_ = "INCREMENTAL ON FFG ONLY"
        elif any(part.values()):
            v_ = "INCONSISTENT"
        else:
            v_ = "NOT INCREMENTAL"
        log(f"\nVERDICT: {v_}")


def strata(p, cape, Y, tag):
    log(f"\n=== Descriptive: O/E of the unadjusted score by CAPE band within score strata ({tag}) ===")
    for tn, y in Y.items():
        for slo, shi in ((0.15, 0.25), (0.25, 0.40), (0.40, 1.01)):
            out = []
            for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 1e9)):
                m = (p >= slo) & (p < shi) & (cape >= lo) & (cape < hi)
                out.append(f"{lo:.0f}-{hi if hi < 1e8 else 'inf'}: {oe(p, y, m):.2f} (n {int(m.sum())}, ev {int(y[m].sum())}, mean p {p[m].mean() if m.any() else np.nan:.3f})")
            log(f"  {tn} score {slo:.2f}-{min(shi, 1):.2f}: " + "; ".join(out))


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
    log("Section 83: does CAPE add calibration information beyond the Layer 1 score in low-rate cells (VALIDATION.md section 83). "
        "Feasibility only; no live use.")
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
        elig = (day <= 3) & (pre >= 0.15) & np.isfinite(cape) & rate_known & rate_low & ~pac & ~exempt
    insamp = (vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & np.isin(vd, dates)
    rep = insamp & (day <= 3)
    same = np.array_equal(elig[rep] & (cape[rep] < 50), conv[rep])
    log(f"Population check (CAPE < 50 part == doctrine_gate.gates conv mask, as section 82): {same}")
    if not same:
        log("STOP")
        REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        return
    rows = np.flatnonzero(insamp & elig)
    v, dd, rg, ca, p = vd[rows], day[rows], region[rows], cape[rows], pre[rows]
    iy, ix = fr.iy.values[rows], fr.ix.values[rows]
    ti = np.array([di[x] for x in v])
    yF = Z[ti, 0, iy, ix].astype(float)
    imp, _, _ = impact_labels(pd.DataFrame({"valid": v, "iy": iy, "ix": ix}))
    Y = {"FFG": yF, "impact": imp.astype(float)}
    mon = v // 100
    for tag, m, decide in (("PRIMARY: non-West low-rate cells, score >= 0.15", rg != "WEST", True),
                           ("WEST east of 117W (descriptive)", rg == "WEST", False)):
        analyse(tag, p[m], dd[m], ca[m], {t: y[m] for t, y in Y.items()}, v[m], rg[m], mon[m], decide)
        strata(p[m], ca[m], {t: y[m] for t, y in Y.items()}, tag.split(":")[0] if decide else "WEST")
    REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    log(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
