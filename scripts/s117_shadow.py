"""Section 117: refit the impact-scale shadow (calibration C, 115 protocol) on the Q1 first guess, apply the v3.3 rules,
and score it against the deployed v3.3 (on the U2 first guess): 114.4 on four truths, reversals, P6, P7' (approximate:
the Carolina case first guess is the live U2 one), seeds, and the 116 high-end classes. Then fit the candidate shadow
model on all months -> models/impact_overlay_q1.json (not deployed by this script).
    python -m scripts.s117_shadow   -> output/s117_shadow.txt
"""
import datetime as dt
import json
import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S

OUTF = C.OUTPUT / "s117_shadow.txt"
CAND = C.MODELS / "impact_overlay_q1.json"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def logit(p):
    p = np.clip(p, 1e-3, 0.999)
    return np.log(p / (1 - p))


def calib_oof(R, OC, cw):
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    out = np.full(len(R["p"]), np.nan, np.float32)
    for d in range(1, 6):
        md = R["d"] == d
        for mth in np.unique(R["month"]):
            te, tr = md & (R["month"] == mth), md & (R["month"] != mth)
            if not te.any():
                continue
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5))
            cell_fac = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))

            def X(sel):
                oh = (strata[sel][:, None] == ust[None, :]).astype(np.float32)
                return np.column_stack([logit(R["p"][sel]), R["u"][sel], R["d30"][sel], cell_fac[R["cell"][sel]], oh])
            lr = LogisticRegression(C=1.0, max_iter=500).fit(X(tr), R["y"][tr])
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(lr.predict_proba(X(tr))[:, 1], R["y"][tr])
            out[te] = iso.predict(lr.predict_proba(X(te))[:, 1])
    return out


def main():
    from scripts.s115_overlay import office_counts, rows, to_grids
    from scripts.s115c_rules import verdict_c
    from scripts.s115d_fix import at_rows
    from scripts.s115g_rules import aifs_grids, case_aifs
    from scripts.s115i_sev import sev_grids
    from scripts.s115l_rules import chain
    from scripts.s116_highend import events, lead, sig_truth
    from scripts.impact_overlay import calibrate, rules
    dates, T, meta = S.load_truth()
    W = S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    ML0 = S.ml_grids()
    os.environ["S114_D13_PREDS"] = "early_detect_preds_s117_Q1_D2b.npz"
    ML1 = S.ml_grids()
    os.environ.pop("S114_D13_PREDS")
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    AI, SV = aifs_grids(list(ML0)), sev_grids()
    R0 = rows(ML0, dates, T, REG)
    G0 = to_grids(R0, np.load(C.PROCESSED / "s115_C.npz")["p"], ML0)
    R1 = rows(ML1, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    p1 = calib_oof(R1, OC, cw)
    G1 = to_grids(R1, p1, ML1)
    d13 = R1["d"] <= 3
    log(f"Section 117 shadow refit, {dt.datetime.now():%Y-%m-%d %H:%M}; Q1 vs U2 first guess on Days 1-3 rows: mean "
        f"{R1['p'][d13].mean():.4f} vs {R0['p'][d13].mean():.4f}; Days 4-5 identical "
        f"{bool(np.allclose(R1['p'][~d13], R0['p'][~d13]))}")
    S0 = {k: chain(a, ML0[k], AI.get(k), SV.get(k), k[1], model, "K2", False) for k, a in G0.items()}
    S1 = {k: chain(a, ML1[k], AI.get(k), SV.get(k), k[1], model, "K2", False) for k, a in G1.items()}
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    SIG = sig_truth()
    di = {v: i for i, v in enumerate(dates)}
    res = {}
    for name, G, R in (("v3.3 (U2 first guess)", S0, R0), ("v3.3 on Q1 first guess", S1, R1)):
        log(f"\n######## {name}")
        ok_tr = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(G, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
                b = {lv: (sum(R_["busts"][(lv, d)]["ML only"] for d in (1, 2, 3)), sum(R_["busts"][(lv, d)]["WPC only"] for d in (1, 2, 3))) for lv in (2, 3)}
                log(f"  Days 1-3 BSS {R_['Days 1-3']['bss_ML']:.4f}; Day 1/2/3 {R_['Day 1']['bss_ML']:.4f} / {R_['Day 2']['bss_ML']:.4f} / "
                    f"{R_['Day 3']['bss_ML']:.4f}; busts SLGT+ {b[2]}, MDT+ {b[3]}")
            ok, ld = verdict_c(R_)
            ok_tr[tr] = ok
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items())
                + f" | SLGT+ lead {ld[0]:+.2f}")
        okI = ok_tr["I"]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(ok_tr[tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
        vals = at_rows(G, R)
        strong = (R["p"] >= 0.25) & (R["d"] <= 3)
        fac_rows = np.array(model["cell_factor"])[R["cell"]]
        dry_cut, off_cut = np.quantile(R["d30"][strong], 0.10), np.quantile(fac_rows[strong], 0.25)
        p6 = True
        for sm in (strong, strong & (R["d30"] <= dry_cut), strong & (fac_rows <= off_cut), strong & (R["season"] == "cool")):
            dem = sm & (np.nan_to_num(vals, nan=0) < 0.15)
            p6 &= bool(dem.sum() < 200 or R["y"][dem].mean() < 0.15)
        ev = pd.DataFrame(events(lambda v: T["I"][di[v]], dates, {"shadow": G, "WPC": W}, REG, "bt", A14, SIG))
        hi = ev[(ev.sig >= 1) | (ev.ext >= 1)]
        a, b = lead(hi, "shadow", "s"), lead(hi, "WPC", "s")
        h1 = ev[ev.n >= 36]
        a1 = lead(h1, "shadow", "s")
        res[name] = dict(ok=all(okI.values()) and not rev and p6, lead=a.mean(), miss=int(((a == 0) & (b > 0)).sum()),
                         mlead=lead(hi, "shadow", "m").mean(), G=G)
        log(f"  reversals {rev or 'none'}; P6 {'pass' if p6 else 'FAIL'}")
        log(f"  high-end H2|H3 ({len(hi)}): SLGT lead {a.mean():.2f} d (WPC {b.mean():.2f}), earlier {np.mean(a > b):.0%}, later {np.mean(a < b):.0%}, "
            f"shadow-only misses {res[name]['miss']}; MDT lead {res[name]['mlead']:.2f}; H1 ({len(h1)}) SLGT lead {a1.mean():.2f}")
    # final fit of the candidate shadow model (as impact_overlay.fit, on the Q1 first guess) -> impact_overlay_q1.json
    from scripts import impact_overlay as IO
    saved = IO.MODEL
    os.environ["S114_D13_PREDS"] = "early_detect_preds_s117_Q1_D2b.npz"
    IO.MODEL = CAND
    try:
        IO.fit()
    finally:
        IO.MODEL = saved
        os.environ.pop("S114_D13_PREDS")
    cand = json.loads(CAND.read_text())
    cand["rules"] = model["rules"]  # the v3.3 rules unchanged
    cand["source"] = model["source"] + "; refit on the section 117 Q1 first guess (relative QPF)"
    CAND.write_text(json.dumps(cand), encoding="utf-8")
    # P7' approximate: Carolina case with the candidate calibration on the live (U2) case first guess
    live_p = np.load(C.OUTPUT / "s115d_case" / "day2_modelb20.npz")["prob"].astype(np.float32)
    d30_case = np.load(C.PROCESSED / "dryness" / "20261124.npz")["d30"]
    box = (grid.LAT2D >= 34) & (grid.LAT2D <= 36.6) & (grid.LON2D >= -78.5) & (grid.LON2D <= -75.3) & (np.nan_to_num(live_p) >= 0.33)
    cg = rules(calibrate(live_p, 2, 20261125, d30_case, cand), cand, live_p, case_aifs())
    share = float(((cg >= 0.15) & box).sum() / max(box.sum(), 1))
    log(f"\nP7' (approximate) Carolina SLGT+ with the candidate calibration: {share:.0%} -> {'pass' if share >= 0.75 else 'FAIL'}")
    r0, r1 = res["v3.3 (U2 first guess)"], res["v3.3 on Q1 first guess"]
    ok = r1["ok"] and share >= 0.75 and r1["lead"] >= r0["lead"] and r1["miss"] <= r0["miss"]
    log(f"VERDICT (117 shadow): scorecard {'pass' if r1['ok'] else 'FAIL'}; high-end lead {r1['lead']:.2f} vs {r0['lead']:.2f}; "
        f"misses {r1['miss']} vs {r0['miss']} -> {'PASS' if ok else 'FAIL'} (out of sample next)")
    if ok:
        from scripts.s115c_rules import verdict_c
        for sd in (1, 2):
            R_ = S.score(r1["G"], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            okk, _ = verdict_c(R_)
            log(f"  seed {sd}: {'PASS' if all(okk.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in okk.items() if not v))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
