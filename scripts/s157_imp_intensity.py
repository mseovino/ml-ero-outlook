"""Section 157: intensity terms in the impact calibration (VALIDATION.md 157; pre-registered before any number).
    python -m scripts.s157_imp_intensity   -> output/s157_imp_intensity.txt (+ data/processed/s157_preds.npz)
Arms C0 (deployed Candidate C, MIN30), C1 (+ log peak-6h/FFG and CAPE), C2 (C1 + office x intensity), C3 (C2 on the
cleaned impact truth: UFVS LSRFLASH = gauge copy replaced by IEM flash LSRs). Days 1-3 changed; Days 4-5 incumbent.
Each through the deployed impact chain (s133_d45.shadow) vs PP v5.3; pre-registered pass / selection rule.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import init_map, iso_fit, office_counts, rows as srows, to_grids
from scripts.s148_office_factor import candidate_c, factor

OUTF = C.OUTPUT / "s157_imp_intensity.txt"
PRED = C.PROCESSED / "s157_preds.npz"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
ARMS = ("C0", "C1", "C2", "C3")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def intensity_cols(r, cape):
    """Live-reproducible intensity columns: log(clip(r, .05, 3)), min(CAPE, 3000) / 1000, missing indicators (value 0)."""
    r, cape = np.asarray(r, float), np.asarray(cape, float)
    mr, mc = ~np.isfinite(r), ~np.isfinite(cape)
    lr = np.where(mr, 0.0, np.log(np.clip(np.nan_to_num(r, nan=1.0), 0.05, 3.0)))
    cc = np.where(mc, 0.0, np.minimum(np.nan_to_num(cape), 3000.0) / 1000.0)
    return lr, cc, mr.astype(float), mc.astype(float)


def attach_features(R):
    """r = max(AIFS, AIGEFS) peak 6-h / 6-h FFG and GEFS max CAPE per row (Days 1-3; NaN for Days 4-5)."""
    IM = init_map()
    n = len(R["p"])
    r, cape = np.full(n, np.nan), np.full(n, np.nan)
    keys = R["v"] * 10 + R["d"]
    order = np.argsort(keys, kind="stable")
    cuts = np.flatnonzero(np.diff(keys[order])) + 1
    cache = {}
    for g in np.split(order, cuts):
        v, d = int(R["v"][g[0]]), int(R["d"][g[0]])
        if d > 3:
            continue
        init = IM.get((v, d))
        if init not in cache:
            pv, pi = C.PROCESSED / "v20_inputs_2run" / f"{init}.npz", C.PROCESSED / "ingr_inputs" / f"{init}.npz"
            cache = {init: (np.load(pv) if pv.exists() else None, np.load(pi) if pi.exists() else None)}
        fv, fi = cache[init]
        cell = R["cell"][g]
        if fv is not None and f"{d}_r_aifs_pk6" in fv.files:
            a = fv[f"{d}_r_aifs_pk6"].ravel()[cell].astype(float)
            b = fv[f"{d}_r_ag_pk6"].ravel()[cell].astype(float) if f"{d}_r_ag_pk6" in fv.files else np.full(len(g), np.nan)
            with np.errstate(invalid="ignore"):
                r[g] = np.fmax(a, b)
        if fi is not None and f"{d}_cape_max" in fi.files:
            cape[g] = fi[f"{d}_cape_max"].ravel()[cell].astype(float)
    return r, cape


def fit_arm(R, OC, cw, west_off, extra, inter):
    """Candidate C (s148, MIN30) with extra columns for Days 1-3; LOMO by month. extra None -> exactly candidate C."""
    n = len(R["p"])
    out = np.full(n, np.nan, np.float32)
    months = np.unique(R["month"])
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    lp = np.log(np.clip(R["p"], 1e-3, 0.999) / (1 - np.clip(R["p"], 1e-3, 0.999)))
    oh = (strata[:, None] == ust[None, :]).astype(np.float32)
    coefs = {}
    for d in range(1, 6):
        md = R["d"] == d
        use = extra is not None and d <= 3
        for mth in months:
            te, tr = md & (R["month"] == mth), md & (R["month"] != mth)
            if not te.any():
                continue
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = factor("MIN30", tot, west_off, g)
            cf = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))

            def X(sel):
                cols = [lp[sel], R["u"][sel], R["d30"][sel], cf[R["cell"][sel]], oh[sel]]
                if use:
                    cols.append(extra[sel])
                    if inter:
                        cols.append((cf[R["cell"][sel]] * extra[sel][:, 0])[:, None])
                return np.column_stack(cols)

            lr = LogisticRegression(C=1.0, max_iter=1000)
            xtr = X(tr)
            lr.fit(xtr, R["y"][tr])
            rc = iso_fit(lr.predict_proba(xtr)[:, 1], R["y"][tr])
            out[te] = rc.predict(lr.predict_proba(X(te))[:, 1])
            coefs.setdefault(d, []).append(lr.coef_[0])
    return out, {d: np.mean(c, 0) for d, c in coefs.items()}


def cleaned_truth(dates, T):
    from scripts.s124_pp import iem_flash, v53_inputs
    FL_, F = iem_flash(), np.load(C.PROCESSED / "ffw_truth.npz")
    fi = {int(v): i for i, v in enumerate(F["dates"])}
    I = np.zeros_like(T["I"])
    for i, v in enumerate(dates):
        ffw = F["obs"][fi[v]].astype(bool) if v in fi else np.zeros(I.shape[1:], bool)
        I[i] = v53_inputs(v, T["I"][i].astype(bool), T["I-strict"][i].astype(bool), ffw, FL_)[0]
    return {**T, "I": I}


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
    r, cape = attach_features(R)
    d13 = R["d"] <= 3
    log(f"Section 157: {len(R['p']):,} rows ({int(d13.sum()):,} Days 1-3); r missing {np.mean(~np.isfinite(r[d13])):.2%}, "
        f"CAPE missing {np.mean(~np.isfinite(cape[d13])):.2%} of Days 1-3 rows")
    EX = np.column_stack(intensity_cols(r, cape))

    P, CO = {}, {}
    P["C0"], CO["C0"] = fit_arm(R, OC, cw, west_off, None, False)
    ref = candidate_c(R, OC, cw, "MIN30", west_off)
    mx = float(np.nanmax(np.abs(P["C0"] - ref)))
    log(f"  reproduction: C0 vs s148 candidate_c MIN30 max |diff| {mx:.2e}")
    if not mx < 1e-6:
        log("STOP: reproduction check failed (pre-registered)")
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    P["C1"], CO["C1"] = fit_arm(R, OC, cw, west_off, EX, False)
    P["C2"], CO["C2"] = fit_arm(R, OC, cw, west_off, EX, True)
    T3 = cleaned_truth(dates, T)
    R3 = srows(ML, dates, T3, REG)
    assert (R3["v"] == R["v"]).all() and (R3["cell"] == R["cell"]).all()
    log(f"  cleaned truth: impact rows {int(R['y'].sum()):,} -> {int(R3['y'].sum()):,}")
    OC3, _ = office_counts(dates, T3, CWA)
    P["C3"], CO["C3"] = fit_arm(R3, OC3, cw, west_off, EX, True)
    np.savez_compressed(PRED, **P, v=R["v"], d=R["d"], cell=R["cell"], r=r, cape=cape)
    names = ["logit p", "urban", "d30", "office", "strata..."]
    for a in ("C1", "C2", "C3"):
        for d in (1, 2, 3):
            c = CO[a][d]
            k = 4 + len(np.unique([f"{x}|{y}" for x, y in zip(R["reg"], R["season"])]))
            log(f"  {a} Day {d} mean coef: logit p {c[0]:+.2f}, office {c[3]:+.2f}, log r {c[k]:+.2f}, CAPE {c[k+1]:+.2f}"
                + (f", office x log r {c[k+4]:+.2f}" if len(c) > k + 4 else ""))

    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    RG = to_grids(R, r.astype(np.float32), ML)
    A = {}
    for nm in ARMS:
        GC = to_grids(R, P[nm], ML)
        A[nm] = {}
        for k in keys:
            if k not in GC:
                continue
            f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0)
            pp = np.asarray(PP[k[0]])
            lowi = np.nan_to_num(RG.get(k, np.full(f.shape, np.nan)), nan=9.0) < 0.5
            row = []
            for thr, lv in ((0.15, 2), (0.40, 3), (0.70, 4)):
                fm, om = (f >= thr) & L, (pp >= lv) & L
                row += [(fm & om).sum(), fm.sum(), om.sum()]
            row += [((f >= 0.40) & L & (pp < 2) & lowi).sum(), ((f >= 0.70) & L & (pp < 3)).sum(), ((f >= 0.70) & L).any()]
            A[nm][k] = row
        log(f"  scored {nm}")
    common = sorted(set.intersection(*(set(A[nm]) for nm in ARMS)))
    csi = lambda s, j: s[j] / max(s[j + 1] + s[j + 2] - s[j], 1)
    mon = lambda k: (k[0] // 100) % 100
    subsets = {"full": lambda k: True, "cool (Oct-May)": lambda k: mon(k) in COOL, "Dec-Feb": lambda k: mon(k) in (12, 1, 2),
               "held Jul-Sep 2026": lambda k: k[0] >= 20260701}
    tab = {}
    for sn, fsel in subsets.items():
        log(f"\n=== {sn} ===  SLGT+ / MDT+ CSI; HIGH hits/cells; low-intensity false MDT+; false HIGH; HIGH days")
        for d in (1, 2, 3):
            K = [k for k in common if k[1] == d and fsel(k)]
            parts = []
            for nm in ARMS:
                s = np.array([A[nm][k] for k in K], float).sum(0)
                tab[(sn, nm, d)] = s
                parts.append(f"{nm} {csi(s, 0):.3f}/{csi(s, 3):.3f} H {int(s[6])}/{int(s[7])} lf {int(s[9])} fH {int(s[10])} Hd {int(s[11])}")
            log(f"  Day {d} ({len(K)} d): " + " | ".join(parts) + f" | PP HIGH cells {int(s[8])}")

    log("\n=== Pre-registered rule (each candidate vs C0) ===")
    t = lambda sn, nm, d, j: csi(tab[(sn, nm, d)], j)
    cs = "cool (Oct-May)"
    passed, score = [], {}
    for nm in ("C1", "C2", "C3"):
        c1 = all(t("full", nm, d, 0) >= t("full", "C0", d, 0) - 0.005 and t("full", nm, d, 3) >= t("full", "C0", d, 3) - 0.01
                 for d in (1, 2, 3))
        c2 = (all(t(cs, nm, d, 0) >= t(cs, "C0", d, 0) - 0.005 for d in (1, 2, 3))
              and sum(t(cs, nm, d, 3) for d in (1, 2, 3)) >= sum(t(cs, "C0", d, 3) for d in (1, 2, 3)) - 0.005)
        lf = [sum(tab[("full", a, d)][9] for d in (1, 2, 3)) for a in (nm, "C0")]
        fh = [sum(tab[("full", a, d)][10] for d in (1, 2, 3)) for a in (nm, "C0")]
        c3 = lf[0] <= 0.8 * lf[1] and fh[0] <= fh[1]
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
        log(f"  {nm}: (1) {'pass' if c1 else 'FAIL'}; (2) {'pass' if c2 else 'FAIL'}; (3) low-intensity false MDT+ {int(lf[0])} vs "
            f"{int(lf[1])} ({lf[0] / max(lf[1], 1) - 1:+.0%}), false HIGH {int(fh[0])} vs {int(fh[1])} {'pass' if c3 else 'FAIL'}; "
            f"(4) bootstrap {'pass' if ok else 'FAIL'}; summed CSI {score[nm]:.3f} (C0 "
            f"{sum(t('full', 'C0', d, j) for d in (1, 2, 3) for j in (0, 3)):.3f})")
        if c1 and c2 and c3 and ok:
            passed.append(nm)
    if not passed:
        log("=> NONE PASS: recorded, no live change")
    else:
        best = max(score[n] for n in passed)
        near = [n for n in passed if score[n] >= best - 0.005]
        pick = "C3" if "C3" in near else min(near)
        log(f"=> PASS: {passed}; selected {pick}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
