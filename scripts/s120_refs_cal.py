"""Section 120.1: REFS adjustment of the impact-scale shadow, Days 1-2 (model R, pre-registered in VALIDATION.md 120.1).
Fit on the backtest (115 C grids through the deployed v3.3 rules + V', valid 2026-08-13..10-04), apply unchanged to the
published hindcast / corrected shadows valid 10/14..11/24, score against the shadow on truth I.
    python -m scripts.s120_refs_cal SITE_DIR   -> output/s120_refs_cal.txt, models/impact_refs_r.json (candidate only)
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts.s120_refs_look import refs_feats

L = grid.land_mask()
OUTF = C.OUTPUT / "s120_refs_cal.txt"
CAND = C.MODELS / "impact_refs_r.json"
FEATS = ["r6_10", "r6_2", "r24_10", "ffg3"]
THR = np.array([0.05, 0.15, 0.40, 0.70])
rng = np.random.default_rng(0)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def design(sh, rf, day):
    return np.column_stack([logit(sh)] + [np.nan_to_num(rf[f], nan=0.0) for f in FEATS] + [np.full(sh.shape, float(day == 2))])


def apply_r(m, sh, rf, day):
    """Model R on a shadow grid; cells without REFS (or outside land / finite shadow) keep the shadow."""
    out = sh.copy()
    if rf is None or any(f not in rf for f in FEATS):
        return out
    ok = L & np.isfinite(sh)
    X = design(sh[ok], {f: rf[f][ok] for f in FEATS}, day)
    z = m["intercept"] + X @ np.array(m["coef"])
    out[ok] = 1 / (1 + np.exp(-z))
    return out


def fair_tab(p, y, v):
    cat = np.searchsorted(THR, p, side="right")
    cm = pd.Series(y).groupby(cat).transform("mean").to_numpy()
    yb = y.mean()
    return pd.DataFrame({"e": (cm - y) ** 2, "ec": (yb - y) ** 2, "valid": v}).groupby("valid")[["e", "ec"]].sum()


def p_worse(tn, to):
    j = tn.join(to, lsuffix="_n", rsuffix="_o")
    days = j.index.to_numpy()
    res = []
    for _ in range(1000):
        s = j.loc[rng.choice(days, len(days))]
        res.append(s.e_n.sum() / s.ec_n.sum() > s.e_o.sum() / s.ec_o.sum())
    return float(np.mean(res))


def bss(t):
    return 1 - t.e.sum() / t.ec.sum()


def main():
    from scripts import s114_scorecard as S
    from scripts.impact_overlay import rules
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s115j_sev import rule_v
    from scripts.s115l_truth import truth as truth_oos
    from scripts.s116_highend import events, sig_truth
    from scripts.s117_oos import busts
    site = Path(sys.argv[1])
    dates, T, _ = S.load_truth()
    ML = S.ml_grids()
    REG = S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = {k: a for k, a in to_grids(R, zc["p"], ML).items() if k[1] <= 2 and k[0] >= 20260813}
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.MODELS / "impact_overlay.json").read_text())
    di = {v: i for i, v in enumerate(dates)}
    log(f"Section 120.1 REFS adjustment (model R), {dt.datetime.now():%Y-%m-%d %H:%M}")
    BT = {}  # (v, d) -> (shadow, refs, truth)
    for (v, d), a in GC.items():
        if v not in di:
            continue
        init = dt.date(v // 10000, v // 100 % 100, v % 100) - dt.timedelta(days=d - 1)
        rf = refs_feats(init, d)
        if rf is None or any(f not in rf for f in FEATS):
            continue
        fin = rule_v(rules(a, model, ML[(v, d)], AI.get((v, d))), a, SV.get((v, d)), d)
        BT[(v, d)] = (fin, rf, T["I"][di[v]])
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    OS, WO = {}, {}
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        rec = json.loads((site / f"{s}.json").read_text())
        for d_, dd in rec["days"].items():
            d = int(d_)
            v = dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1)
            vi = int(f"{v:%Y%m%d}")
            w = dd.get("wpc", {}).get("08Z")
            if w:
                WO[(vi, d)] = dec(w["grid"]).astype(np.uint8)
            if d > 2 or "fg_imp" not in dd["fields"] or v > dt.date(2026, 11, 24) or v < dt.date(2026, 10, 14):
                continue
            y, tag = truth_oos(v)
            rf = refs_feats(dt.date(int(s[:4]), int(s[4:6]), int(s[6:])), d)
            if y is None or not tag.startswith("final") or rf is None or any(f not in rf for f in FEATS):
                continue
            OS[(vi, d)] = (prob(dd["fields"]["fg_imp"]), rf, y)
    log(f"grids with REFS: backtest {len(BT)}, out of sample {len(OS)}")

    def stack(D):
        X, Y, V, SH = [], [], [], []
        for (v, d), (sh, rf, y) in D.items():
            ok = L & np.isfinite(sh)
            X.append(design(sh[ok], {f: rf[f][ok] for f in FEATS}, d)); Y.append(y[ok].astype(float))
            V.append(np.full(ok.sum(), v * 10 + d)); SH.append(sh[ok])
        return np.vstack(X), np.concatenate(Y), np.concatenate(V), np.concatenate(SH)
    Xb, yb, vb, shb = stack(BT)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xb, yb)
    m = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], "feats": ["logit_shadow"] + FEATS + ["day2"],
         "fit": "backtest valid 2026-08-13..10-04, Days 1-2 (section 120.1)"}
    log("model R: " + ", ".join(f"{n} {c:+.3f}" for n, c in zip(["intercept"] + m["feats"], [m["intercept"]] + m["coef"])))
    # week-blocked CV on the backtest (reported)
    wk = (pd.to_datetime(pd.Series((vb // 10).astype(str)), format="%Y%m%d").dt.isocalendar().week.to_numpy())
    pcv = np.zeros(len(yb))
    for w in np.unique(wk):
        te = wk == w
        pcv[te] = LogisticRegression(C=1.0, max_iter=2000).fit(Xb[~te], yb[~te]).predict_proba(Xb[te])[:, 1]
    t0, t1 = fair_tab(shb, yb, vb), fair_tab(pcv, yb, vb)
    log(f"backtest week-blocked CV: fair BSS shadow {bss(t0):.4f} -> R {bss(t1):.4f} (P(worse) {p_worse(t1, t0):.0%})")
    Xo, yo, vo, sho = stack(OS)
    po = 1 / (1 + np.exp(-(m["intercept"] + Xo @ np.array(m["coef"]))))
    t0, t1 = fair_tab(sho, yo, vo), fair_tab(po, yo, vo)
    pw = p_worse(t1, t0)
    ok1 = bss(t1) > bss(t0) and pw < 0.20
    log(f"(i) out of sample fair BSS Days 1-2: shadow {bss(t0):.4f} -> R {bss(t1):.4f} (P(worse) {pw:.0%}) -> {'pass' if ok1 else 'FAIL'}")
    for d in (1, 2):
        k = (vo % 10) == d
        a0, a1 = fair_tab(sho[k], yo[k], vo[k]), fair_tab(po[k], yo[k], vo[k])
        log(f"    Day {d}: {bss(a0):.4f} -> {bss(a1):.4f} (P(worse) {p_worse(a1, a0):.0%})")
    # grids for busts / events
    SH = {k: a[0] for k, a in OS.items()}
    RG = {k: apply_r(m, a[0], a[1], k[1]) for k, a in OS.items()}
    truth_c = {k[0]: a[2] for k, a in OS.items()}
    yof = lambda v: truth_c.get(v)
    b = {nm: (busts(G, WO, yof, REG, 2), busts(G, WO, yof, REG, 3)) for nm, G in (("shadow", SH), ("R", RG))}
    ok2 = b["R"][1][0] <= b["shadow"][1][0] and b["R"][0][0] <= 1.05 * b["shadow"][0][0]
    log(f"(ii) busts ML-only/WPC-only SLGT+ / MDT+: shadow {b['shadow'][0]} / {b['shadow'][1]}; R {b['R'][0]} / {b['R'][1]} -> {'pass' if ok2 else 'FAIL'}")
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    od = sorted(truth_c)
    ev = pd.DataFrame(events(yof, od, {"shadow": SH, "R": RG}, REG, "oos", A14, sig_truth()))
    hi = ev[(ev.sig >= 1) | (ev.ext >= 1)]
    det = {nm: sum(int((hi[f"{nm}_s{d}"] >= 0.25).sum()) for d in (1, 2)) for nm in ("shadow", "R")}
    mdt = {nm: sum(int((hi[f"{nm}_m{d}"] >= 1).sum()) for d in (1, 2)) for nm in ("shadow", "R")}
    ok3 = det["R"] >= det["shadow"]
    log(f"(iii) high-end events {len(hi)}: Day 1-2 SLGT+ detections shadow {det['shadow']} / R {det['R']}; MDT+ touches "
        f"{mdt['shadow']} / {mdt['R']} -> {'pass' if ok3 else 'FAIL'}")
    ok4 = True
    rel = []
    for lo, hi_ in ((0.05, 0.15), (0.15, 0.40), (0.40, 0.70), (0.70, 1.01)):
        r_ = []
        gaps = []
        for p in (sho, po):
            k = (p >= lo) & (p < hi_)
            r_.append(f"{p[k].mean():.3f}/{yo[k].mean():.3f} (n {int(k.sum())})" if k.any() else "-")
            gaps.append((abs(p[k].mean() - yo[k].mean()), int(k.sum())) if k.any() else (0.0, 0))
        if gaps[1][1] >= 200 and gaps[1][0] > max(gaps[0][0], 0.02):
            ok4 = False
        rel.append(f"  {lo:.2f}-{hi_:.2f}: shadow {r_[0]} | R {r_[1]}")
    log(f"(iv) reliability (forecast/observed) -> {'pass' if ok4 else 'FAIL'}")
    lines.extend(rel)
    for k in sorted(OS):
        if 20261118 <= k[0] <= 20261120:
            sh, rf, y = OS[k]
            box = (grid.LAT2D >= 26) & (grid.LAT2D <= 30.5) & (grid.LON2D >= -82) & (grid.LON2D <= -79.5) & L
            rg = RG[k]
            log(f"  FL {k}: impacts {int((y & box).sum())}; shadow max {np.nanmax(sh[box]):.2f} MDT cells {int((sh[box] >= .4).sum())}; "
                f"R max {np.nanmax(rg[box]):.2f} MDT cells {int((rg[box] >= .4).sum())}; SLGT+ on impacts shadow "
                f"{np.mean(sh[y & box] >= .15) if (y & box).any() else float('nan'):.0%} R {np.mean(rg[y & box] >= .15) if (y & box).any() else float('nan'):.0%}")
    allok = ok1 and ok2 and ok3 and ok4
    log(f"VERDICT (120.1): {'PASS' if allok else 'FAIL'} ((i) {ok1}, (ii) {ok2}, (iii) {ok3}, (iv) {ok4})")
    CAND.write_text(json.dumps(m, indent=1), encoding="utf-8")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
