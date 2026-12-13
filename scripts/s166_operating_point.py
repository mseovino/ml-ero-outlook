"""Section 166: conservative operating point for the impact-scale MDT / HIGH (VALIDATION.md 166).
    python -m scripts.s166_operating_point [SITE_JSON_DIR]   -> output/s166_operating_point.txt
165 R-arm reliability (P_M, P_H; leave-one-month-out). On live cells >= .40: MDT if P_M >= theta_M(day), else SLGT;
HIGH if MDT and P_H >= theta_H(day). Thresholds set leave-one-month-out to fixed day-frequency targets
(1.35 x WPC's 2025-07 .. 2026-09 MDT+ / HIGH day counts; a product setting, never a model input).
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s158_layer_audit import counts, csi
from scripts.s163_neighbourhood import areas
from scripts.s165_reliability import design

OUTF = C.OUTPUT / "s166_operating_point.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
TGT_M = {1: 0.20, 2: 0.08, 3: 0.037}
TGT_H = {1: 0.015, 2: 0.005, 3: 0.0026}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def theta(daymax, rate):
    """Threshold so that the share of days with max >= threshold is about rate (days without candidates count as 0)."""
    x = np.sort(np.asarray(daymax))[::-1]
    k = max(1, int(round(rate * len(x))))
    return max(float(x[k - 1]), 1e-6) if len(x) else 1.0


def day_eval(G, PPG, W=None):
    """Per grid: (MDT issued, PP>=MDT near, PP<=SLGT near, HIGH issued, PP>=MDT near HIGH, PP HIGH near HIGH, PP MDT day, PP HIGH day, caught MDT, caught HIGH)."""
    from scripts.s124_pp import L
    out = []
    for g, pp in zip(G, PPG):
        cat = g if W else None
        if W:
            m, h = (g >= 3) & L, (g >= 4) & L
        else:
            m, h = (np.nan_to_num(g) >= 0.40) & L, (np.nan_to_num(g) >= 0.70) & L
        nm = ndi.binary_dilation(m, K3, iterations=2) & L if m.any() else m
        nh = ndi.binary_dilation(h, K3, iterations=2) & L if h.any() else h
        out.append([m.any(), m.any() and (pp[nm] >= 3).any(), m.any() and pp[nm].max() <= 2,
                    h.any(), h.any() and (pp[nh] >= 3).any(), h.any() and (pp[nh] >= 4).any(),
                    (pp >= 3).any(), (pp >= 4).any(), m.any() and (nm & (pp >= 3)).any(), h.any() and (nh & (pp >= 4)).any()])
    return np.array(out, float)


def main(site=None):
    from sklearn.linear_model import LogisticRegression
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML, REG, WG = S.ml_grids(), S.regions(), S.wpc_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    FG = {k: shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model) for k in keys}
    PPG = {k: np.asarray(PP[k[0]]) for k in keys}
    rows = {n: [] for n in ("f", "yM", "yH", "rs", "d", "mon", "kidx", "cell")}
    for i, k in enumerate(keys):
        f, pp = np.nan_to_num(FG[k], nan=0.0), PPG[k]
        m = L & (f >= 0.15)
        cool = (k[0] // 100 % 100) in COOL
        rows["f"].append(f[m]); rows["yM"].append(ndi.binary_dilation(pp >= 3, K3)[m])
        rows["yH"].append(ndi.binary_dilation(pp >= 4, K3)[m])
        rows["rs"].append(np.char.add(REG[m].astype(str), "|cool" if cool else "|warm"))
        rows["d"].append(np.full(m.sum(), k[1])); rows["mon"].append(np.full(m.sum(), k[0] // 100))
        rows["kidx"].append(np.full(m.sum(), i)); rows["cell"].append(np.flatnonzero(m.ravel()))
    T = {n: np.concatenate(x) for n, x in rows.items()}
    levels = sorted(set(T["rs"].tolist()))
    months = sorted(set(T["mon"].tolist()))
    X = design(T["f"], T["rs"], T["d"], levels, True)
    PM, PH = np.full(len(X), np.nan), np.full(len(X), np.nan)
    for mo in months:
        te, tr = T["mon"] == mo, T["mon"] != mo
        PM[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], T["yM"][tr]).predict_proba(X[te])[:, 1]
        trh = tr & (T["f"] >= 0.40)
        PH[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[trh], T["yH"][trh]).predict_proba(X[te])[:, 1]
    up = T["f"] >= 0.40
    kmon = np.array([k[0] // 100 for k in keys])
    kd = np.array([k[1] for k in keys])
    # per-grid max P_M / P_H over live cells >= .40 (0 if none); HIGH candidates use P_H on cells that would be MDT
    mxM = np.zeros(len(keys))
    np.maximum.at(mxM, T["kidx"][up], PM[up])
    G = []
    thM, thH = {}, {}
    for mo in months:
        for d in (1, 2, 3):
            tr = (kmon != mo) & (kd == d)
            thM[(mo, d)] = theta(mxM[tr], TGT_M[d])
    mxH = np.zeros(len(keys))
    ism = up & (PM >= np.array([thM[(T["mon"][j], T["d"][j])] for j in range(len(T["f"]))]))
    np.maximum.at(mxH, T["kidx"][ism], PH[ism])
    for mo in months:
        for d in (1, 2, 3):
            tr = (kmon != mo) & (kd == d)
            thH[(mo, d)] = theta(mxH[tr], TGT_H[d])
    log(f"Section 166: {len(keys)} Days 1-3 grids. theta_M (median over folds) D1/D2/D3 "
        + " ".join(f"{np.median([thM[(m, d)] for m in months]):.2f}" for d in (1, 2, 3)) + "; theta_H "
        + " ".join(f"{np.median([thH[(m, d)] for m in months]):.2f}" for d in (1, 2, 3)))
    for i, k in enumerate(keys):
        f = FG[k]
        g = f.copy().ravel()
        s = (T["kidx"] == i) & up
        cell, pm, ph = T["cell"][s], PM[s], PH[s]
        tm, th = thM[(k[0] // 100, k[1])], thH[(k[0] // 100, k[1])]
        mdt = pm >= tm
        hi = mdt & (ph >= th)
        g[cell[~mdt]] = 0.39
        g[cell[mdt]] = 0.40 + 0.29 * np.minimum(1, (pm[mdt] - tm) / 0.30)
        g[cell[hi]] = 0.70
        G.append(g.reshape(f.shape))
    P = [PPG[k] for k in keys]
    cool = np.array([(k[0] // 100 % 100) in COOL for k in keys])
    wk = [k in WG for k in keys]
    E = {"live": day_eval([FG[k] for k in keys], P), "OP": day_eval(G, P)}
    Ew = day_eval([np.asarray(WG[k]) for k in keys if k in WG], [PPG[k] for k in keys if k in WG], W=True)
    kdw, coolw = kd[np.array(wk)], cool[np.array(wk)]

    def line(nm, E_, kd_, sel):
        e = E_[sel]
        nM, nH = e[:, 0].sum(), e[:, 3].sum()
        return (f"{nm:5s} MDT days {int(nM):3d}: PP MDT+ near {e[:, 1].sum() / max(nM, 1):.2f}, PP <= SLGT near {e[:, 2].sum() / max(nM, 1):.2f} | "
                f"HIGH days {int(nH):2d}: MDT+ near {e[:, 4].sum() / max(nH, 1):.2f}, HIGH near {e[:, 5].sum() / max(nH, 1):.2f} | "
                f"PP MDT days caught {int(e[:, 8].sum())}/{int(e[:, 6].sum())}, PP HIGH days caught {int(e[:, 9].sum())}/{int(e[:, 7].sum())}")
    log("\n=== Day-level decisions (PP within 2 cells) ===")
    for nm, sk, sw in (("all", np.ones(len(keys), bool), np.ones(len(kdw), bool)), ("Day 1", kd == 1, kdw == 1),
                       ("Day 2", kd == 2, kdw == 2), ("Day 3", kd == 3, kdw == 3), ("cool", cool, coolw), ("warm", ~cool, ~coolw)):
        log(f"  [{nm}]")
        log("    " + line("live", E["live"], kd, sk))
        log("    " + line("OP", E["OP"], kd, sk))
        log("    " + line("WPC", Ew, kdw, sw) + "   (context)")
    A = {"live": np.array([areas(FG[k], PPG[k], L) for k in keys], float), "OP": np.array([areas(g, p, L) for g, p in zip(G, P)], float)}
    CN = {"live": np.array([counts(FG[k], PPG[k], L) for k in keys], float), "OP": np.array([counts(g, p, L) for g, p in zip(G, P)], float)}
    log("\n=== Areas and cell CSI (reported) ===")
    for a in A:
        s = A[a].sum(0)
        log(f"  {a:4s} MDT+ areas {int(s[0])} / verified {int(s[1])} / wrong {int(s[2])} | HIGH {int(s[3])} / {int(s[4])} / {int(s[5])} | CSI MDT+ "
            + " ".join(f"{csi(CN[a][kd == d].sum(0), 2):.3f}" for d in (1, 2, 3)) + " | HIGH "
            + " ".join(f"{csi(CN[a][kd == d].sum(0), 3):.3f}" for d in (1, 2, 3)))
    log("\n=== Pre-registered rule ===")
    e = E["OP"]
    nM = e[:, 0].sum()
    ok1 = e[:, 1].sum() / max(nM, 1) >= 0.75 and all(e[kd == d, 1].sum() / max(e[kd == d, 0].sum(), 1) >= 0.65 for d in (1, 2, 3))
    ok2 = e[:, 2].sum() / max(nM, 1) <= 0.15 and all(e[s_, 2].sum() / max(e[s_, 0].sum(), 1) <= 0.20 for s_ in (cool, ~cool))
    nH = e[:, 3].sum()
    ok3 = True if nH < 3 else (e[:, 4].sum() / nH >= 0.90 and e[:, 5].sum() / nH >= 0.35)
    ratios = [e[kd == d, 0].sum() / max(Ew[kdw == d, 0].sum(), 1) for d in (1, 2, 3)]
    ok4 = all(1.1 <= r <= 1.7 for r in ratios)
    log(f"  (1) MDT days PP MDT+ near {e[:, 1].sum() / max(nM, 1):.2f} pooled; by lead " + " ".join(
        f"{e[kd == d, 1].sum() / max(e[kd == d, 0].sum(), 1):.2f}" for d in (1, 2, 3)) + f" {'ok' if ok1 else 'FAIL'}")
    log(f"  (2) MDT days PP <= SLGT near {e[:, 2].sum() / max(nM, 1):.2f} pooled; cool {e[cool, 2].sum() / max(e[cool, 0].sum(), 1):.2f}, "
        f"warm {e[~cool, 2].sum() / max(e[~cool, 0].sum(), 1):.2f} {'ok' if ok2 else 'FAIL'}")
    log(f"  (3) HIGH days {int(nH)}: MDT+ near {e[:, 4].sum() / max(nH, 1):.2f}, HIGH near {e[:, 5].sum() / max(nH, 1):.2f} "
        f"{'(fewer than 3: reported only)' if nH < 3 else ('ok' if ok3 else 'FAIL')}")
    log(f"  (4) MDT days / WPC MDT days by lead " + " ".join(f"{r:.2f}" for r in ratios) + f" {'ok' if ok4 else 'FAIL'}")
    log("=> PASS: offer to the forecaster" if (ok1 and ok2 and ok3 and ok4) else "=> FAIL: recorded, no live change")
    if site:
        log("\n=== Descriptive: published live grids through the final rule (fit on all months) ===")
        lm = LogisticRegression(C=1.0, max_iter=2000).fit(X, T["yM"])
        lh = LogisticRegression(C=1.0, max_iter=2000).fit(X[up], T["yH"][up])
        tmA = {d: theta(mxM[kd == d], TGT_M[d]) for d in (1, 2, 3)}
        thA = {d: theta(mxH[kd == d], TGT_H[d]) for d in (1, 2, 3)}
        dec = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(np.frombuffer(base64.b64decode(f["grid"]), np.uint8)
                                                                        .reshape(grid.NY, grid.NX).astype(float))
        for stem, d in (("20261201", 1), ("20261130", 2), ("20261213", 2)):
            p = Path(site) / f"{stem}.json"
            if not p.exists():
                continue
            f = np.nan_to_num(dec(json.loads(p.read_text())["days"][str(d)]["fields"]["fg_imp"]))
            v = int(stem) + 0
            cool_ = (v // 100 % 100) in COOL
            m = L & (f >= 0.40)
            if not m.any():
                log(f"  run {stem} Day {d}: no live MDT+"); continue
            rs = np.char.add(REG[m].astype(str), "|cool" if cool_ else "|warm")
            Xc = design(f[m], rs, np.full(m.sum(), d), levels, True)
            pm, ph = lm.predict_proba(Xc)[:, 1], lh.predict_proba(Xc)[:, 1]
            log(f"  run {stem} Day {d}: live MDT+ {int(m.sum())} cells (HIGH {int((f >= .7).sum())}); regions {sorted(set(REG[m].tolist()))}; "
                f"P_M max {pm.max():.2f} (theta {tmA[d]:.2f}) -> MDT {int((pm >= tmA[d]).sum())}; P_H max {ph.max():.2f} "
                f"(theta {thA[d]:.2f}) -> HIGH {int(((pm >= tmA[d]) & (ph >= thA[d])).sum())}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
