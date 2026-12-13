"""Section 157b: season-split impact calibration (VALIDATION.md 157b; pre-registered before any number).
    python -m scripts.s157b_season_cal   -> output/s157b_season_cal.txt (+ data/processed/s157b_preds.npz)
C0 deployed Candidate C (MIN30); C4 separate cool / warm logistic + isotonic; C5 shared logistic, isotonic per season.
Days 1-3 changed, Days 4-5 incumbent; LOMO by month; scored through the deployed impact chain vs PP v5.3.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import iso_fit, office_counts, rows as srows, to_grids
from scripts.s148_office_factor import candidate_c, factor

OUTF = C.OUTPUT / "s157b_season_cal.txt"
PRED = C.PROCESSED / "s157b_preds.npz"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
ARMS = ("C0", "C4", "C5")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def fit_arm(R, OC, cw, west_off, mode):
    """mode None -> candidate C exactly; 'C4' season-only logistic + isotonic; 'C5' shared logistic, season isotonic.
    Season split applies on Days 1-3 only."""
    n = len(R["p"])
    out = np.full(n, np.nan, np.float32)
    months = np.unique(R["month"])
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    lp = np.log(np.clip(R["p"], 1e-3, 0.999) / (1 - np.clip(R["p"], 1e-3, 0.999)))
    oh = (strata[:, None] == ust[None, :]).astype(np.float32)
    for d in range(1, 6):
        md = R["d"] == d
        split = mode is not None and d <= 3
        for mth in months:
            te = md & (R["month"] == mth)
            if not te.any():
                continue
            tr = md & (R["month"] != mth)
            ss = tr & (R["season"] == R["season"][te][0])
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = factor("MIN30", tot, west_off, g)
            cf = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))

            def X(sel):
                return np.column_stack([lp[sel], R["u"][sel], R["d30"][sel], cf[R["cell"][sel]], oh[sel]])

            ltr = ss if (split and mode == "C4") else tr
            itr = ss if split else tr
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(X(ltr), R["y"][ltr])
            rc = iso_fit(lr.predict_proba(X(itr))[:, 1], R["y"][itr])
            out[te] = rc.predict(lr.predict_proba(X(te))[:, 1])
    return out


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import FLASH_SRC, L, PPV, pp_backtest
    from scripts.s133_d45 import shadow
    assert PPV == "v5" and FLASH_SRC == "iem", "PP v5.3 expected"
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, REG, CWA = S.ml_grids(), S.regions(), S.offices()
    R = srows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    P = {"C0": fit_arm(R, OC, cw, west_off, None)}
    mx = float(np.nanmax(np.abs(P["C0"] - candidate_c(R, OC, cw, "MIN30", west_off))))
    log(f"Section 157b: {len(R['p']):,} rows; reproduction C0 vs s148 MIN30 max |diff| {mx:.2e}")
    if not mx < 1e-6:
        log("STOP: reproduction check failed (pre-registered)")
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    P["C4"] = fit_arm(R, OC, cw, west_off, "C4")
    P["C5"] = fit_arm(R, OC, cw, west_off, "C5")
    np.savez_compressed(PRED, **P, v=R["v"], d=R["d"], cell=R["cell"])
    for nm in ARMS:
        m = (R["d"] <= 3) & (R["season"] == "cool")
        log(f"  {nm}: cool-season Days 1-3 calibrated max {np.nanmax(P[nm][m]):.3f}, rows >= .70 {int((P[nm][m] >= .70).sum())}")

    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    A = {}
    for nm in ARMS:
        GC = to_grids(R, P[nm], ML)
        A[nm] = {}
        for k in keys:
            if k not in GC:
                continue
            f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0)
            pp = np.asarray(PP[k[0]])
            row = []
            for thr, lv in ((0.15, 2), (0.40, 3), (0.70, 4)):
                fm, om = (f >= thr) & L, (pp >= lv) & L
                row += [(fm & om).sum(), fm.sum(), om.sum()]
            row += [((f >= 0.40) & L & (pp < 2)).sum(), ((f >= 0.70) & L & (pp < 3)).sum()]
            A[nm][k] = row
        log(f"  scored {nm}")
    common = sorted(set.intersection(*(set(A[nm]) for nm in ARMS)))
    csi = lambda s, j: s[j] / max(s[j + 1] + s[j + 2] - s[j], 1)
    mon = lambda k: (k[0] // 100) % 100
    subsets = {"full": lambda k: True, "cool (Oct-May)": lambda k: mon(k) in COOL, "Dec-Feb": lambda k: mon(k) in (12, 1, 2),
               "warm (Jun-Sep)": lambda k: mon(k) not in COOL, "held Jul-Sep 2026": lambda k: k[0] >= 20260701}
    tab = {}
    for sn, fsel in subsets.items():
        log(f"\n=== {sn} ===  SLGT+ / MDT+ CSI; HIGH hits/cells; false MDT+ (PP < SLGT); false HIGH (PP < MDT)")
        for d in (1, 2, 3):
            K = [k for k in common if k[1] == d and fsel(k)]
            parts = []
            for nm in ARMS:
                s = np.array([A[nm][k] for k in K], float).sum(0)
                tab[(sn, nm, d)] = s
                parts.append(f"{nm} {csi(s, 0):.3f}/{csi(s, 3):.3f} H {int(s[6])}/{int(s[7])} fM {int(s[9])} fH {int(s[10])}")
            log(f"  Day {d} ({len(K)} d): " + " | ".join(parts))

    log("\n=== Pre-registered rule (each candidate vs C0) ===")
    t = lambda sn, nm, d, j: csi(tab[(sn, nm, d)], j)
    cs = "cool (Oct-May)"
    passed, score = [], {}
    for nm in ("C4", "C5"):
        c1 = all(t("full", nm, d, 0) >= t("full", "C0", d, 0) - 0.005 and t("full", nm, d, 3) >= t("full", "C0", d, 3) - 0.01
                 for d in (1, 2, 3))
        c2 = (all(t(cs, nm, d, 0) >= t(cs, "C0", d, 0) - 0.005 for d in (1, 2, 3))
              and sum(t(cs, nm, d, 3) for d in (1, 2, 3)) >= sum(t(cs, "C0", d, 3) for d in (1, 2, 3)) - 0.005)
        fh = [sum(tab[(cs, a, d)][10] for d in (1, 2, 3)) for a in (nm, "C0")]
        fm = [sum(tab[(cs, a, d)][9] for d in (1, 2, 3)) for a in (nm, "C0")]
        c3 = fh[0] <= 0.5 * fh[1] and fm[0] <= fm[1]
        ok = True
        for d in (1, 2, 3):
            K = [k for k in common if k[1] == d]
            vday = np.array([k[0] for k in K])
            days = np.unique(vday)
            idx = [np.where(vday == u)[0] for u in days]
            X = np.array([A[nm][k] for k in K], float)
            Y = np.array([A["C0"][k] for k in K], float)
            for j, nmj in ((0, "SLGT+"), (3, "MDT+")):
                for seed in (150, 2):
                    rng = np.random.default_rng(seed)
                    bs = []
                    for _ in range(1000):
                        sel = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                        bs.append(csi(X[sel].sum(0), j) - csi(Y[sel].sum(0), j))
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    ok &= lo >= -0.01
                    log(f"  {nm} Day {d} {nmj} diff {csi(X.sum(0), j) - csi(Y.sum(0), j):+.3f}, seed {seed} CI {lo:+.3f}..{hi:+.3f}")
        score[nm] = sum(t("full", nm, d, j) for d in (1, 2, 3) for j in (0, 3))
        log(f"  {nm}: (1) {'pass' if c1 else 'FAIL'}; (2) {'pass' if c2 else 'FAIL'}; (3) cool false HIGH {int(fh[0])} vs "
            f"{int(fh[1])}, cool false MDT+ {int(fm[0])} vs {int(fm[1])} {'pass' if c3 else 'FAIL'}; (4) bootstrap "
            f"{'pass' if ok else 'FAIL'}; summed CSI {score[nm]:.3f} (C0 {sum(t('full', 'C0', d, j) for d in (1, 2, 3) for j in (0, 3)):.3f})")
        if c1 and c2 and c3 and ok:
            passed.append(nm)
    if not passed:
        log("=> NONE PASS: recorded, no live change")
    else:
        best = max(score[n] for n in passed)
        near = [n for n in passed if score[n] >= best - 0.005]
        log(f"=> PASS: {passed}; selected {'C5' if 'C5' in near else near[0]}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
