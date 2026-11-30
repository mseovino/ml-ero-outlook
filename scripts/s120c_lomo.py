"""Section 120.3: calibration-preserving REFS adjustment of the impact-scale shadow (model RC), Days 1-2, leave-one-month-out
over Aug-Nov 2026 (VALIDATION.md 120.3).
    python -m scripts.s120c_lomo SITE_DIR   -> output/s120c_lomo.txt
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ero import config as C, grid
from scripts.s120_refs_cal import THR, bss, fair_tab, logit, p_worse
from scripts.s120_refs_look import refs_feats

L = grid.land_mask()
OUTF = C.OUTPUT / "s120c_lomo.txt"
FEATS = ["r6_10", "r6_2", "r24_10", "ffg3"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def grids(site):
    from scripts import s114_scorecard as S
    from scripts.impact_overlay import rules
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s115j_sev import rule_v
    from scripts.s115l_truth import truth as truth_oos
    dates, T, _ = S.load_truth()
    ML = S.ml_grids()
    REG = S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = {k: a for k, a in to_grids(R, zc["p"], ML).items() if k[1] <= 2 and k[0] >= 20260813}
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.MODELS / "impact_overlay.json").read_text())
    di = {v: i for i, v in enumerate(dates)}
    G = {}
    for (v, d), a in GC.items():
        if v not in di:
            continue
        rf = refs_feats(dt.date(v // 10000, v // 100 % 100, v % 100) - dt.timedelta(days=d - 1), d)
        if rf is None or any(f not in rf for f in FEATS):
            continue
        G[(v, d)] = (rule_v(rules(a, model, ML[(v, d)], AI.get((v, d))), a, SV.get((v, d)), d), rf, T["I"][di[v]])
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    WO = {}
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        rec = json.loads((site / f"{s}.json").read_text())
        for d_, dd in rec["days"].items():
            d = int(d_)
            v = dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1)
            vi = int(f"{v:%Y%m%d}")
            w = dd.get("wpc", {}).get("08Z")
            if w:
                WO[(vi, d)] = dec(w["grid"]).astype(np.uint8)
            if d > 2 or "fg_imp" not in dd["fields"] or not (dt.date(2026, 10, 14) <= v <= dt.date(2026, 11, 24)):
                continue
            y, tag = truth_oos(v)
            rf = refs_feats(dt.date(int(s[:4]), int(s[4:6]), int(s[6:])), d)
            if y is None or not tag.startswith("final") or rf is None or any(f not in rf for f in FEATS):
                continue
            G[(vi, d)] = (prob(dd["fields"]["fg_imp"]), rf, y)
    return G, WO, REG


def main():
    from scripts.s116_highend import events, sig_truth
    from scripts.s117_oos import busts
    G, WO, REG = grids(Path(sys.argv[1]))
    rows = []
    for (v, d), (sh, rf, y) in G.items():
        ok = L & np.isfinite(sh)
        iy, ix = np.where(ok)
        rows.append(pd.DataFrame({"v": v, "d": d, "iy": iy, "ix": ix, "sh": sh[ok], "y": y[ok].astype(float),
                                  **{f: np.nan_to_num(rf[f][ok], nan=0.0) for f in FEATS}}))
    df = pd.concat(rows, ignore_index=True)
    df["mon"] = df.v // 100 % 100
    df["cat"] = np.searchsorted(THR, df.sh.to_numpy(), side="right")
    log(f"Section 120.3 RC month-blocked, {dt.datetime.now():%Y-%m-%d %H:%M}: grids {len(G)}; cells {len(df)}; months "
        + ", ".join(f"{m}: {int((df.mon == m).sum())} cells, impact {df.y[df.mon == m].mean():.3f}" for m in sorted(df.mon.unique())))
    pr = np.full(len(df), np.nan)
    for m in sorted(df.mon.unique()):
        tr, te = (df.mon != m).to_numpy(), (df.mon == m).to_numpy()
        mu = df[tr].groupby("cat")[FEATS].mean()
        cen = lambda x: x[FEATS].to_numpy() - mu.reindex(x["cat"]).fillna(0).to_numpy()
        fit = sm.GLM(df.y[tr].to_numpy(), cen(df[tr]), family=sm.families.Binomial(), offset=logit(df.sh[tr].to_numpy())).fit()
        z = logit(df.sh[te].to_numpy()) + cen(df[te]) @ fit.params
        pr[te] = 1 / (1 + np.exp(-z))
        log(f"  fit without month {m}: " + ", ".join(f"{f} {b:+.2f}" for f, b in zip(FEATS, fit.params)))
    df["pr"] = pr
    vv = (df.v * 10 + df.d).to_numpy()
    t0, t1 = fair_tab(df.sh.to_numpy(), df.y.to_numpy(), vv), fair_tab(pr, df.y.to_numpy(), vv)
    pw = p_worse(t1, t0)
    ok1 = bss(t1) > bss(t0) and pw < 0.20
    log(f"(i) pooled fair BSS shadow {bss(t0):.4f} -> RC {bss(t1):.4f} (P(worse) {pw:.0%}) -> {'pass' if ok1 else 'FAIL'}")
    ok2 = True
    for m in sorted(df.mon.unique()):
        k = (df.mon == m).to_numpy()
        a0, a1 = fair_tab(df.sh.to_numpy()[k], df.y.to_numpy()[k], vv[k]), fair_tab(pr[k], df.y.to_numpy()[k], vv[k])
        better = bss(a1) > bss(a0)
        if m in (10, 11) and not better:
            ok2 = False
        log(f"    month {m}: {bss(a0):.4f} -> {bss(a1):.4f} (P(worse) {p_worse(a1, a0):.0%})")
    log(f"(ii) Oct and Nov each better -> {'pass' if ok2 else 'FAIL'}")
    cool = df[df.mon >= 10]
    SH, RC, TR = {}, {}, {}
    for (v, d), g in cool.groupby(["v", "d"]):
        sh = G[(v, d)][0]
        a = sh.copy()
        a[g.iy.to_numpy(), g.ix.to_numpy()] = g.pr.to_numpy()
        SH[(v, d)], RC[(v, d)], TR[v] = sh, a, G[(v, d)][2]
    yof = lambda v: TR.get(v)
    b = {nm: (busts(X, WO, yof, REG, 2), busts(X, WO, yof, REG, 3)) for nm, X in (("shadow", SH), ("RC", RC))}
    ok3 = b["RC"][1][0] <= b["shadow"][1][0] and b["RC"][0][0] <= 1.05 * b["shadow"][0][0]
    log(f"(iii) Oct-Nov busts ML-only/WPC-only SLGT+ / MDT+: shadow {tuple(map(int, b['shadow'][0]))} / {tuple(map(int, b['shadow'][1]))}; "
        f"RC {tuple(map(int, b['RC'][0]))} / {tuple(map(int, b['RC'][1]))} -> {'pass' if ok3 else 'FAIL'}")
    ok4 = True
    for lo, hi in ((0.05, 0.15), (0.15, 0.40), (0.40, 0.70), (0.70, 1.01)):
        r_, g_ = [], []
        for p in (df.sh.to_numpy(), pr):
            k = (p >= lo) & (p < hi)
            r_.append(f"{p[k].mean():.3f}/{df.y.to_numpy()[k].mean():.3f} (n {int(k.sum())})" if k.any() else "-")
            g_.append((abs(p[k].mean() - df.y.to_numpy()[k].mean()), int(k.sum())) if k.any() else (0.0, 0))
        if g_[1][1] >= 200 and g_[1][0] > max(g_[0][0], 0.02):
            ok4 = False
        log(f"    {lo:.2f}-{hi:.2f}: shadow {r_[0]} | RC {r_[1]}")
    log(f"(iv) reliability -> {'pass' if ok4 else 'FAIL'}")
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    ev = pd.DataFrame(events(yof, sorted(TR), {"shadow": SH, "RC": RC}, REG, "oos", A14, sig_truth()))
    hi_ = ev[(ev.sig >= 1) | (ev.ext >= 1)]
    det = {nm: sum(int((hi_[f"{nm}_s{d}"] >= 0.25).sum()) for d in (1, 2)) for nm in ("shadow", "RC")}
    mdt = {nm: sum(int((hi_[f"{nm}_m{d}"] >= 1).sum()) for d in (1, 2)) for nm in ("shadow", "RC")}
    ok5 = det["RC"] >= det["shadow"]
    log(f"(v) Oct-Nov high-end events {len(hi_)}: Day 1-2 SLGT+ detections shadow {det['shadow']} / RC {det['RC']}; "
        f"MDT+ touches {mdt['shadow']} / {mdt['RC']} -> {'pass' if ok5 else 'FAIL'}")
    box = (grid.LAT2D >= 26) & (grid.LAT2D <= 30.5) & (grid.LON2D >= -82) & (grid.LON2D <= -79.5) & L
    for k in sorted(RC):
        if 20261118 <= k[0] <= 20261120:
            log(f"  FL {k}: shadow max {np.nanmax(SH[k][box]):.2f} MDT {int((SH[k][box] >= .4).sum())}; RC max "
                f"{np.nanmax(RC[k][box]):.2f} MDT {int((RC[k][box] >= .4).sum())}")
    allok = ok1 and ok2 and ok3 and ok4 and ok5
    log(f"VERDICT (120.3): {'PASS -> prospective log-only candidate' if allok else 'FAIL'} ((i) {ok1}, (ii) {ok2}, (iii) {ok3}, (iv) {ok4}, (v) {ok5})")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
