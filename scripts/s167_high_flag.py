"""Section 167: "HIGH potential" flag instead of a model-issued HIGH (VALIDATION.md 167).
    python -m scripts.s167_high_flag [SITE_JSON_DIR]   -> output/s167_high_flag.txt
Live MDT+ unchanged (live HIGH shown as MDT). Flag cells with live >= .40 and P_H >= kappa, where P_H is the 165 R-arm
reliability (logit live + region x season + day offsets, leave-one-month-out).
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
from scripts.s165_reliability import design

OUTF = C.OUTPUT / "s167_high_flag.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
KAPPAS = (0.10, 0.08, 0.15)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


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
    FG = {k: np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0) for k in keys}
    PPG = {k: np.asarray(PP[k[0]]) for k in keys}
    rows = {n: [] for n in ("f", "yM", "yH", "rs", "d", "mon", "kidx", "cell")}
    for i, k in enumerate(keys):
        f, pp = FG[k], PPG[k]
        m = L & (f >= 0.15)
        cool = (k[0] // 100 % 100) in COOL
        rows["f"].append(f[m]); rows["yM"].append(ndi.binary_dilation(pp >= 3, K3)[m])
        rows["yH"].append(ndi.binary_dilation(pp >= 4, K3)[m])
        rows["rs"].append(np.char.add(REG[m].astype(str), "|cool" if cool else "|warm"))
        rows["d"].append(np.full(m.sum(), k[1])); rows["mon"].append(np.full(m.sum(), k[0] // 100))
        rows["kidx"].append(np.full(m.sum(), i)); rows["cell"].append(np.flatnonzero(m.ravel()))
    T = {n: np.concatenate(x) for n, x in rows.items()}
    levels = sorted(set(T["rs"].tolist()))
    X = design(T["f"], T["rs"], T["d"], levels, True)
    up = T["f"] >= 0.40
    PH = np.full(len(X), np.nan)
    for mo in sorted(set(T["mon"].tolist())):
        te, tr = T["mon"] == mo, (T["mon"] != mo) & up
        PH[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], T["yH"][tr]).predict_proba(X[te])[:, 1]
    kd = np.array([k[1] for k in keys])
    cool = np.array([(k[0] // 100 % 100) in COOL for k in keys])
    ppH = np.array([(PPG[k] >= 4).any() for k in keys])

    def evaluate(masks):
        """per grid: (flag, PP HIGH near, PP MDT+ near, PP HIGH day caught)."""
        out = []
        for k, m in zip(keys, masks):
            pp = PPG[k]
            if not m.any():
                out.append((0, 0, 0, 0)); continue
            near = ndi.binary_dilation(m, K3, iterations=2) & L
            h = bool((pp[near] >= 4).any())
            out.append((1, h, bool((pp[near] >= 3).any()), h))
        return np.array(out, float)

    def summ(e, sel):
        e = e[sel]
        n = e[:, 0].sum()
        return n, e[:, 1].sum() / max(n, 1), e[:, 2].sum() / max(n, 1), int(e[:, 3].sum())

    E = {}
    for kap in KAPPAS:
        masks = []
        for i, k in enumerate(keys):
            s = (T["kidx"] == i) & up & (PH >= kap)
            m = np.zeros(grid.NY * grid.NX, bool)
            m[T["cell"][s]] = True
            masks.append(m.reshape(grid.NY, grid.NX))
        E[f"flag {kap:.2f}"] = evaluate(masks)
    E["live HIGH"] = evaluate([(FG[k] >= 0.70) & L for k in keys])
    wsel = np.array([k in WG for k in keys])
    E["WPC HIGH"] = evaluate([((np.asarray(WG[k]) >= 4) & L) if k in WG else np.zeros((grid.NY, grid.NX), bool) for k in keys])
    log(f"Section 167: {len(keys)} Days 1-3 grids; PP HIGH days (grid-days) {int(ppH.sum())}; mean P_H on live >= .40 cells "
        f"{np.nanmean(PH[up]):.3f}")
    log("  arm         | days | PP HIGH near | PP MDT+ near | PP HIGH days caught   (by lead: days / HIGH near)")
    for a, e in E.items():
        n, h, m_, c = summ(e, np.ones(len(keys), bool))
        bl = " ".join(f"D{d} {int(summ(e, kd == d)[0])}/{summ(e, kd == d)[1]:.2f}" for d in (1, 2, 3))
        nc, hc, mc, _ = summ(e, cool)
        log(f"  {a:11s} | {int(n):4d} | {h:.2f} | {m_:.2f} | {c:2d}/{int(ppH.sum())} | {bl} | cool {int(nc)} days, HIGH {hc:.2f}, MDT+ {mc:.2f}"
            + ("   (context)" if a == "WPC HIGH" else ""))
    e = E["flag 0.10"]
    n, h, m_, c = summ(e, np.ones(len(keys), bool))
    nc, _, mc, _ = summ(e, cool)
    crit = [h >= 0.28, m_ >= 0.85, n <= 40, c >= 8, True if nc < 3 else mc >= 0.70]
    log("\n=== Pre-registered rule (kappa .10) ===")
    log(f"  (1) PP HIGH near {h:.2f} (>= .28) {'ok' if crit[0] else 'FAIL'}; (2) PP MDT+ near {m_:.2f} (>= .85) {'ok' if crit[1] else 'FAIL'}; "
        f"(3) flag days {int(n)} (<= 40) {'ok' if crit[2] else 'FAIL'}; (4) PP HIGH days caught {c} (>= 8) {'ok' if crit[3] else 'FAIL'}; "
        f"(5) cool flag days {int(nc)}, MDT+ near {mc:.2f} {'(reported only)' if nc < 3 else ('ok' if crit[4] else 'FAIL')}")
    log("=> PASS: offer to the forecaster" if all(crit) else "=> FAIL: recorded, no live change")
    if site:
        lh = LogisticRegression(C=1.0, max_iter=2000).fit(X[up], T["yH"][up])
        dec = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(np.frombuffer(base64.b64decode(f["grid"]), np.uint8)
                                                                        .reshape(grid.NY, grid.NX).astype(float))
        log("\n=== Descriptive: published live grids (fit on all months) ===")
        for stem, d in (("20261129", 3), ("20261130", 2), ("20261201", 1), ("20261213", 2)):
            p = Path(site) / f"{stem}.json"
            if not p.exists():
                continue
            f = np.nan_to_num(dec(json.loads(p.read_text())["days"][str(d)]["fields"]["fg_imp"]))
            m = L & (f >= 0.40)
            if not m.any():
                log(f"  run {stem} Day {d}: no live MDT+"); continue
            rs = np.char.add(REG[m].astype(str), "|cool")
            ph = lh.predict_proba(design(f[m], rs, np.full(m.sum(), d), levels, True))[:, 1]
            log(f"  run {stem} Day {d}: live MDT+ {int(m.sum())} (HIGH {int((f >= .7).sum())}); P_H max {ph.max():.3f}; flagged cells at "
                + ", ".join(f"{kap:.2f}: {int((ph >= kap).sum())}" for kap in KAPPAS))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
