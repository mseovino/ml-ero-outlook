"""VALIDATION.md section 116.1-116.2: refit the shadow calibration C with climatology-relative QPF (X1, X2), apply
the v3.3 rules, and score: 114.4 + P6 + P7' + reversals + seeds, the 116 high-end scorecard (backtest and out of
sample), and out-of-sample MDT+ busts.
    python -m scripts.s116_fit SITE_DIR   -> output/s116_fit.txt
"""
import base64
import os
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.impact_overlay import MODEL, _strata_grid, calibrate, rules, sev_override
from scripts.s115_overlay import init_map, office_counts, rows, to_grids
from scripts.s115c_rules import verdict_c
from scripts.s115d_fix import at_rows
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s116_highend import events, lead, sig_truth

OUTF = C.OUTPUT / f"s116_fit{os.environ.get('S116_TAG', '')}.txt"
L = grid.land_mask()
TAU = {1: 0.4050632911392405, 2: 0.4, 3: 0.13307984790874525}
import os
VARIANTS = tuple(os.environ.get("S116_VARIANTS", "X1,X2").split(","))
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def logit(p):
    p = np.clip(p, 1e-3, 0.999)
    return np.log(p / (1 - p))


def extra(rel, e25, variant, r3=None):
    """Extra design columns for a variant from per-row rel / e25 / r3 (NaN = missing)."""
    cols = []
    if variant in ("X1", "X2", "X4"):
        cols += [np.log1p(np.nan_to_num(rel, nan=0.0)), (~np.isfinite(rel)).astype(float)]
    if variant == "X2":
        cols += [logit(np.nan_to_num(e25, nan=0.0)), (~np.isfinite(e25)).astype(float)]
    if variant in ("X3", "X4"):
        cols += [np.log1p(np.nan_to_num(r3, nan=0.0)), (~np.isfinite(r3)).astype(float)]
    return np.column_stack(cols) if cols else np.zeros((len(rel), 0))


def row_feats(R, F, IM, RC):
    rel = np.full(len(R["p"]), np.nan); e25 = np.full(len(R["p"]), np.nan); r3 = np.full(len(R["p"]), np.nan)
    keys = R["v"] * 10 + R["d"]
    for k in np.unique(keys):
        sel = keys == k
        v, d = int(k // 10), int(k % 10)
        init = IM.get((v, d))
        for name, arr in (("rel", rel), ("e25", e25)):
            g = F.get(f"{init}_{d}_{name}")
            if g is not None:
                arr[sel] = g.ravel()[R["cell"][sel]]
        g = RC.get(f"{init}_r3")
        if g is not None:
            r3[sel] = g.ravel()[R["cell"][sel]]
    return rel, e25, r3


def chain(c, raw, aifs, sev, day, model):
    out = rules(c, model, raw, aifs)
    return sev_override(out, c, sev, TAU[day]) if (sev is not None and day in TAU) else out


def main():
    site = Path(sys.argv[1])
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    IM = init_map()
    Fz = np.load(C.PROCESSED / "s116_feats.npz")
    F = {k: Fz[k] for k in Fz.files}
    Rz = np.load(C.PROCESSED / "s116_recent.npz")
    RC = {k: Rz[k] for k in Rz.files}
    rel, e25, r3 = row_feats(R, F, IM, RC)
    log(f"Section 116 fit, {dt.datetime.now():%Y-%m-%d %H:%M}; rows {len(R['p']):,}; rel missing {np.mean(~np.isfinite(rel)):.1%}, "
        f"e25 missing {np.mean(~np.isfinite(e25)):.1%}")
    OC, cw = office_counts(dates, T, CWA)
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    months = np.unique(R["month"])
    oof = {k: np.full(len(R["p"]), np.nan, np.float32) for k in ("C",) + VARIANTS}
    for d in range(1, 6):
        md = R["d"] == d
        for mth in months:
            te, tr = md & (R["month"] == mth), md & (R["month"] != mth)
            if not te.any():
                continue
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5))
            cell_fac = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))
            for var in oof:
                def X(sel):
                    oh = (strata[sel][:, None] == ust[None, :]).astype(np.float32)
                    base = np.column_stack([logit(R["p"][sel]), R["u"][sel], R["d30"][sel], cell_fac[R["cell"][sel]], oh])
                    return np.column_stack([base, extra(rel[sel], e25[sel], var, r3[sel])])
                lr = LogisticRegression(C=1.0, max_iter=500).fit(X(tr), R["y"][tr])
                iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(lr.predict_proba(X(tr))[:, 1], R["y"][tr])
                oof[var][te] = iso.predict(lr.predict_proba(X(te))[:, 1])
        print(f"day {d} done", flush=True)
    ref = np.load(C.PROCESSED / "s115_C.npz")["p"]
    log(f"protocol check: refitted C vs s115_C.npz max |diff| {np.nanmax(np.abs(oof['C'] - ref)):.2e}")
    # final fits (all months) for the out-of-sample application
    model = json.loads(MODEL.read_text())
    cell_fac_all = np.array(model["cell_factor"])
    ust_all = model["strata"]
    final = {}
    for var in VARIANTS:
        final[var] = {}
        for d in range(1, 6):
            m = R["d"] == d
            oh = (strata[m][:, None] == np.asarray(ust_all, object)[None, :]).astype(np.float64)
            X = np.column_stack([logit(R["p"][m].astype(np.float32)), R["u"][m].astype(np.float32), R["d30"][m].astype(np.float32),
                                 cell_fac_all[R["cell"][m]], oh, extra(rel[m], e25[m], var, r3[m])])
            lr = LogisticRegression(C=1.0, max_iter=500).fit(X, R["y"][m])
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(lr.predict_proba(X)[:, 1], R["y"][m])
            final[var][d] = (lr, iso)
        k_ = extra(np.zeros(1), np.zeros(1), var, np.zeros(1)).shape[1]
        coefs = {d: np.round(final[var][d][0].coef_[0][-k_:], 3).tolist() for d in range(1, 6)}
        log(f"final fit {var}: new-input coefficients by day {coefs}")

    def apply_final(var, p, d, valid, d30, init):
        U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
        regs = np.array(model["cell_region"], object).reshape(grid.NY, grid.NX)
        st = _strata_grid(valid, regs)
        fac = cell_fac_all.reshape(grid.NY, grid.NX)
        m = np.isfinite(p) & L
        oh = (st[m][:, None] == np.asarray(ust_all, object)[None, :]).astype(np.float64)
        rg, eg = F.get(f"{init}_{d}_rel"), F.get(f"{init}_{d}_e25")
        rr = rg[m] if rg is not None else np.full(m.sum(), np.nan)
        ee = eg[m] if eg is not None else np.full(m.sum(), np.nan)
        r3g = RC.get(f"{init}_r3")
        r3r = r3g[m] if r3g is not None else np.full(m.sum(), np.nan)
        X = np.column_stack([logit(p[m].astype(np.float32)), U[m].astype(np.float32), np.nan_to_num(d30[m]).astype(np.float32), fac[m], oh,
                             extra(rr, ee, var, r3r)])
        lr, iso = final[var][d]
        out = np.full(p.shape, np.nan)
        out[m] = iso.predict(lr.predict_proba(X)[:, 1])
        return out

    # ---------------- backtest: chains, scorecard, P6, P7'
    AI, SV = aifs_grids(list(ML)), sev_grids()
    G = {}
    for var in ("C",) + VARIANTS:
        GC = to_grids(R, oof[var], ML)
        G[var] = {k: chain(a, ML[k], AI.get(k), SV.get(k), k[1], model) for k, a in GC.items()}
    strong = (R["p"] >= 0.25) & (R["d"] <= 3)
    fac_rows = cell_fac_all[R["cell"]]
    dry_cut, off_cut = np.quantile(R["d30"][strong], 0.10), np.quantile(fac_rows[strong], 0.25)
    subsets = {"all": strong, "driest decile": strong & (R["d30"] <= dry_cut),
               "office bottom quartile": strong & (fac_rows <= off_cut), "cool season": strong & (R["season"] == "cool")}
    live_p = np.load(C.OUTPUT / "s115d_case" / "day2_modelb20.npz")["prob"].astype(np.float32)
    d30_case = np.load(C.PROCESSED / "dryness" / "20261124.npz")["d30"]
    from scripts.s115g_rules import case_aifs
    q_case = case_aifs()
    box = (grid.LAT2D >= 34) & (grid.LAT2D <= 36.6) & (grid.LON2D >= -78.5) & (grid.LON2D <= -75.3) & (np.nan_to_num(live_p) >= 0.33)
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    SIG = sig_truth()
    di = {v: i for i, v in enumerate(dates)}
    res = {}
    for var in ("C",) + VARIANTS:
        g = G[var]
        log(f"\n######## {'v3.3 (C)' if var == 'C' else var}")
        ok_tr = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(g, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
                b3 = sum(R_["busts"][(3, d)]["ML only"] for d in (1, 2, 3)), sum(R_["busts"][(3, d)]["WPC only"] for d in (1, 2, 3))
                log(f"  Days 1-3 BSS {R_['Days 1-3']['bss_ML']:.4f}; MDT+ busts ML-only/WPC-only {b3}")
            ok, ld = verdict_c(R_)
            ok_tr[tr] = ok
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items()))
        okI = ok_tr["I"]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(ok_tr[tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
        vals = at_rows(g, R)
        p6 = True
        for sn, sm in subsets.items():
            dem = sm & (np.nan_to_num(vals, nan=0) < 0.15)
            f = R["y"][dem].mean() if dem.any() else float("nan")
            p6 &= bool(dem.sum() < 200 or f < 0.15)
        if var == "C":
            cal_case = calibrate(live_p, 2, 20261125, d30_case, model)
        else:
            cal_case = apply_final(var, live_p, 2, 20261125, d30_case, 20261124)
        cg = rules(cal_case, model, live_p, q_case)
        share = float(((cg >= 0.15) & box).sum() / max(box.sum(), 1))
        p7 = share >= 0.75
        ev = pd.DataFrame(events(lambda v: T["I"][di[v]], dates, {"shadow": g, "WPC": W}, REG, "bt", A14, SIG))
        hi = ev[(ev.sig >= 1) | (ev.ext >= 1)]
        a, b = lead(hi, "shadow", "s"), lead(hi, "WPC", "s")
        res[var] = dict(ok=all(okI.values()) and not rev and p6 and p7, lead=a.mean(), miss=int(((a == 0) & (b > 0)).sum()),
                        mdt_lead=lead(hi, "shadow", "m").mean())
        log(f"  P6 {'pass' if p6 else 'FAIL'}; P7' Carolina SLGT+ {share:.0%} {'pass' if p7 else 'FAIL'}; reversals {rev or 'none'}")
        log(f"  high-end (H2|H3, {len(hi)} events): shadow SLGT lead {a.mean():.2f} d (WPC {b.mean():.2f}); shadow-only misses "
            f"{res[var]['miss']}; MDT lead {res[var]['mdt_lead']:.2f} d")
    # ---------------- out of sample
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    inp = np.load(C.PROCESSED / "shadow_hindcast_inputs.npz")
    from scripts.s115l_truth import truth as truth_oos
    P = {v: {} for v in ("C",) + VARIANTS}
    WO = {}
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        if s > "20261124":
            continue
        rec = json.loads((site / f"{s}.json").read_text())
        d30 = inp[f"{s}_d30"]
        for dd_, dd in rec["days"].items():
            d = int(dd_)
            if not isinstance(dd.get("fg"), dict):
                continue
            v = int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1):%Y%m%d}")
            p = prob(dd["fg"])
            aifs = inp[f"{s}_{d}_aifs_in"] if f"{s}_{d}_aifs_in" in inp.files else None
            sev = None
            mb = C.OUTPUT / "live" / s / f"day{d}_modelb20.npz"
            if mb.exists() and d <= 3:
                with np.load(mb) as z:
                    sev = z["severity"].astype(float)
            P["C"][(v, d)] = chain(calibrate(p, d, v, d30, model), p, aifs, sev, d, model)
            for var in VARIANTS:
                P[var][(v, d)] = chain(apply_final(var, p, d, v, d30, int(s)), p, aifs, sev, d, model)
            w = dd.get("wpc", {}).get("08Z")
            if w:
                WO[(v, d)] = dec(w["grid"]).astype(np.uint8)
    od = [int(f"{dt.date(2026, 10, 14) + dt.timedelta(days=k):%Y%m%d}") for k in range(42)]

    def yo(v):
        y, tag = truth_oos(dt.date(v // 10000, v // 100 % 100, v % 100))
        return y if (y is not None and tag.startswith("final")) else None
    log("\n######## out of sample (10/14-11/24; v3.3 recomputed the same way for a fair comparison)")
    oos = {}
    for var in ("C",) + VARIANTS:
        ev = pd.DataFrame(events(yo, od, {"shadow": P[var], "WPC": WO}, REG, "oos", A14, SIG))
        hi = ev[(ev.sig >= 1) | (ev.ext >= 1)]
        a, b = lead(hi, "shadow", "s"), lead(hi, "WPC", "s")
        # MDT+ busts Days 1-3, region-day, as 114 (e)
        mo = wo = 0
        regs = [r for r in np.unique(REG) if r]
        for (v, d), g in P[var].items():
            if d > 3 or (v, d) not in WO:
                continue
            y = yo(v)
            if y is None:
                continue
            c = S.cat_of(np.nan_to_num(g, nan=0)); c[~np.isfinite(g)] = 0
            for r in regs:
                rm = (REG == r) & np.isfinite(g)
                bm = (rm & (c >= 3)).sum() >= 3 and y[rm & (c >= 3)].mean() < 0.15
                bw = (rm & (WO[(v, d)] >= 3)).sum() >= 3 and y[rm & (WO[(v, d)] >= 3)].mean() < 0.15
                mo += bm and not bw; wo += bw and not bm
        oos[var] = dict(lead=a.mean(), wlead=b.mean(), earlier=np.mean(a > b), later=np.mean(a < b), mo=mo, wo=wo,
                        miss=int(((a == 0) & (b > 0)).sum()))
        log(f"  {var:3s}: high-end ({len(hi)} events) SLGT lead {a.mean():.2f} d vs WPC {b.mean():.2f}; earlier {np.mean(a > b):.0%}, "
            f"later {np.mean(a < b):.0%}; shadow-only misses {oos[var]['miss']}; MDT+ busts ML-only/WPC-only {mo}/{wo}")
    # ---------------- verdict
    log("\nVERDICT (116.2):")
    passers = []
    for var in VARIANTS:
        r, o = res[var], oos[var]
        g_bt = r["lead"] >= res["C"]["lead"] + 0.10 and r["miss"] <= res["C"]["miss"]
        g_oos = o["lead"] >= oos["C"]["lead"] and o["mo"] <= oos["C"]["mo"] + 2
        okk = r["ok"] and g_bt and g_oos
        log(f"  {var}: scorecard {'pass' if r['ok'] else 'FAIL'}; backtest high-end lead {r['lead']:.2f} vs {res['C']['lead']:.2f} "
            f"(+{r['lead'] - res['C']['lead']:.2f}), misses {r['miss']} vs {res['C']['miss']} -> {'pass' if g_bt else 'FAIL'}; "
            f"OOS lead {o['lead']:.2f} vs {oos['C']['lead']:.2f}, busts {o['mo']} vs {oos['C']['mo']} -> {'pass' if g_oos else 'FAIL'} => {'PASS' if okk else 'FAIL'}")
        if okk:
            passers.append(var)
    if passers:
        best = max(res[v]["lead"] for v in passers)
        pick = next(v for v in VARIANTS if v in passers and res[v]["lead"] >= best - 0.05)
        log(f"SELECTION: {pick}")
        for sd in (1, 2):
            R_ = S.score(G[pick], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
        import pickle
        pickle.dump({"var": pick, "final": final[pick]}, open(C.PROCESSED / f"s116_final{os.environ.get('S116_TAG', '')}.pkl", "wb"))
    else:
        log("SELECTION: none; v3.3 stays")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
