"""VALIDATION.md section 115d: interaction overlay C2, one-level guard G, strong-signal gate P6, case gate P7.
    python -m scripts.s115d_fix   -> output/s115d_fix.txt (LOMO grids data/processed/s115d_C2.npz)
"""
import datetime as dt
import json

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows, office_counts, to_grids
from scripts.s115c_rules import verdict_c
from scripts.impact_overlay import rules as rules_sdm, calibrate, _logit

OUTF = C.OUTPUT / "s115d_fix.txt"
lines = []
BOT = np.array([0.0, 0.05, 0.15, 0.40, 0.70])
RULES = {"rules": {"S_n": 15, "D_n": 10, "M_t": 0.025, "buf_km": 60.0}}


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def feats2(p, u, d30, fac, strata, ust):
    p, u, d30 = (np.asarray(a, np.float32) for a in (p, u, d30))
    lp = _logit(p)
    oh = (strata[:, None] == np.asarray(ust, object)[None, :]).astype(np.float64)
    base = np.column_stack([u, d30, fac, oh])
    return np.column_stack([lp, base, base * lp[:, None]])


def fit_one(X, y):
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    z = lr.predict_proba(X)[:, 1]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(z, y)
    return lr, iso


def guard(c, raw):
    rc = np.searchsorted(S.THR, np.nan_to_num(raw, nan=0.0), side="right")
    fc = np.searchsorted(S.THR, np.nan_to_num(c, nan=0.0), side="right")
    floor = np.maximum(rc - 1, 0)
    return np.where(np.isfinite(c) & (fc < floor), BOT[floor], c)


def at_rows(G, R):
    out = np.full(len(R["p"]), np.nan, np.float32)
    keys = R["v"] * 10 + R["d"]
    for k in np.unique(keys):
        sel = keys == k
        g = G.get((int(k // 10), int(k % 10)))
        if g is not None:
            out[sel] = g.ravel()[R["cell"][sel]]
    return out


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["d"] == R["d"]).all() and (zc["cell"] == R["cell"]).all(), "row order differs from 115"
    OC, cw = office_counts(dates, T, CWA)
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = sorted(np.unique(strata).tolist())
    c2 = np.full(len(R["p"]), np.nan, np.float32)
    for d in range(1, 6):
        md = R["d"] == d
        for mth in np.unique(R["month"]):
            te, tr = md & (R["month"] == mth), md & (R["month"] != mth)
            if not te.any():
                continue
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5))
            cf = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))
            X = lambda s: feats2(R["p"][s], R["u"][s], R["d30"][s], cf[R["cell"][s]], strata[s], ust)
            lr, iso = fit_one(X(tr), R["y"][tr])
            c2[te] = iso.predict(lr.predict_proba(X(te))[:, 1])
        print(f"C2 day {d} fitted", flush=True)
    np.savez_compressed(C.PROCESSED / "s115d_C2.npz", v=R["v"], d=R["d"], cell=R["cell"], p=c2)
    GC = to_grids(R, zc["p"], ML)
    GC2 = to_grids(R, c2, ML)
    V = {"C (115, reference)": {k: rules_sdm(a, RULES) for k, a in GC.items()}}
    V["CG"] = {k: guard(a, ML[k]) for k, a in V["C (115, reference)"].items()}
    V["C2"] = {k: rules_sdm(a, RULES) for k, a in GC2.items()}
    V["C2G"] = {k: guard(a, ML[k]) for k, a in V["C2"].items()}
    # P7 inputs: live 00Z 11/24 Day 2 + full-sample fits
    live_p = np.load(C.OUTPUT / "s115d_case" / "day2_modelb20.npz")["prob"].astype(np.float32)
    d30_case = np.load(C.PROCESSED / "dryness" / "20261124.npz")["d30"]
    model_c = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    case = {"C (115, reference)": rules_sdm(calibrate(live_p, 2, 20261125, d30_case, model_c), RULES)}
    case["CG"] = guard(case["C (115, reference)"], live_p)
    # C2 full fit, Day 2 only (for P7)
    md = R["d"] == 2
    tot = sum(OC.values()); g = tot[:, 0].sum() / tot[:, 1].sum()
    fac = np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5))
    cf = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))
    lr, iso = fit_one(feats2(R["p"][md], R["u"][md], R["d30"][md], cf[R["cell"][md]], strata[md], ust), R["y"][md])
    m = np.isfinite(live_p) & S.LAND
    st = np.where(REG != "", np.char.add(REG.astype(str), "|cool"), "").astype(object)
    U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
    cc = np.full(live_p.shape, np.nan)
    cc[m] = iso.predict(lr.predict_proba(feats2(live_p[m], U[m], np.nan_to_num(d30_case[m]), cf.reshape(live_p.shape)[m], st[m], ust))[:, 1])
    case["C2"] = rules_sdm(cc, RULES)
    case["C2G"] = guard(case["C2"], live_p)
    box = (grid.LAT2D >= 34) & (grid.LAT2D <= 36.6) & (grid.LON2D >= -78.5) & (grid.LON2D <= -75.3) & (np.nan_to_num(live_p) >= 0.33)
    # P6 subsets (raw p >= .25, Days 1-3)
    fac_all = np.array(model_c["cell_factor"])[R["cell"]]
    strong = (R["p"] >= 0.25) & (R["d"] <= 3)
    dry_cut = np.quantile(R["d30"][strong], 0.10)
    off_cut = np.quantile(fac_all[strong], 0.25)
    subsets = {"all": strong, "driest decile": strong & (R["d30"] <= dry_cut),
               "office bottom quartile": strong & (fac_all <= off_cut), "cool season": strong & (R["season"] == "cool")}
    log(f"Section 115d, {dt.datetime.now():%Y-%m-%d %H:%M}; P6 subsets: d30 <= {dry_cut:.2f}, office factor <= {off_cut:.2f}")
    res_all = {}
    for name, G in V.items():
        log(f"\n######## {name}")
        res = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(G, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
            ok, lead = verdict_c(R_)
            res[tr] = ok
            if tr == "I":
                bssI = R_["Days 1-3"]["bss_ML"]
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items())
                + f" | SLGT+ lead mean {lead[0]:+.2f}, earlier {lead[1]:.0%}, later {lead[2]:.0%}")
        vals = at_rows(G, R)
        p6 = True
        for sn, sm in subsets.items():
            dem = sm & (np.nan_to_num(vals, nan=0) < 0.15)
            f = R["y"][dem].mean() if dem.any() else float("nan")
            gated = dem.sum() >= 200
            okk = (not gated) or f < 0.15
            p6 &= okk
            log(f"  P6 {sn}: strong cells {int(sm.sum()):,}, demoted below SLGT {int(dem.sum()):,} ({dem.sum() / max(sm.sum(), 1):.0%}), "
                f"their impact frequency {f:.3f} -> {'pass' if okk else 'FAIL'}{'' if gated else ' (n < 200, reported)'}")
        cg = case[name]
        p7 = bool(((cg >= 0.15) & box).any())
        log(f"  P7 case 11/24 Day 2 Carolina box: SLGT+ cells {int(((cg >= 0.15) & box).sum())} of {int(box.sum())}, max {np.nanmax(np.where(box, cg, np.nan)):.2f} -> {'pass' if p7 else 'FAIL'}")
        okI = res["I"]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(res[tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
        allok = all(okI.values()) and p6 and p7 and not rev
        res_all[name] = (allok, bssI)
        log(f"  => {name}: 114.4 {'pass' if all(okI.values()) else 'FAIL'}; P6 {'pass' if p6 else 'FAIL'}; P7 {'pass' if p7 else 'FAIL'}; reversals {rev or 'none'} -> {'PASS' if allok else 'FAIL'}; Days 1-3 BSS {bssI:.4f}")
    order = ["CG", "C2", "C2G"]
    passers = [k for k in order if res_all[k][0]]
    if passers:
        best = max(res_all[k][1] for k in passers)
        pick = next(k for k in order if k in passers and res_all[k][1] >= best - 0.002)
        log(f"\nSELECTION (115d.3): passers {passers}; selected {pick}")
    else:
        log("\nSELECTION (115d.3): no variant passes; none selected; shadow stays paused")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
