"""Section 170: does antecedent soil moisture move the MDT trade-off curve of the live map? (VALIDATION.md 170)
    python -m scripts.s170_soil_curve   -> output/s170_soil_curve.txt
As 169 with CPC soil percentile terms (pct / 100, pct < 20) in place of IVT; arm "RI" here = R + soil.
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
from scripts.s163_neighbourhood import areas
from scripts.s164_two_tier import init_of
from scripts.s165_reliability import design
from scripts.cpc_soil import Pct

OUTF = C.OUTPUT / "s170_soil_curve.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
THETAS = np.round(np.arange(0.20, 0.801, 0.02), 2)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ivt_terms(G, m):
    p = np.nan_to_num(G[m], nan=50.0) / 100.0
    return np.column_stack([p, (p < 0.20).astype(float)])


def main(site=None):
    from sklearn.linear_model import LogisticRegression
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    FG = {k: np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0) for k in keys}
    PPG = {k: np.asarray(PP[k[0]]) for k in keys}
    rows = {n: [] for n in ("f", "yM", "yH", "rs", "d", "mon", "kidx", "cell", "iv")}
    nomiss = 0
    PC = Pct()
    for i, k in enumerate(keys):
        f, pp = FG[k], PPG[k]
        m = L & (f >= 0.15)
        cool = (k[0] // 100 % 100) in COOL
        G = PC.grid(init_of(k[0], k[1]))
        if G is None:
            nomiss += 1
            iv = np.column_stack([np.full(m.sum(), 0.5), np.zeros(m.sum())])
        else:
            iv = ivt_terms(G, m)
        rows["f"].append(f[m]); rows["yM"].append(ndi.binary_dilation(pp >= 3, K3)[m])
        rows["yH"].append(ndi.binary_dilation(pp >= 4, K3)[m])
        rows["rs"].append(np.char.add(REG[m].astype(str), "|cool" if cool else "|warm"))
        rows["d"].append(np.full(m.sum(), k[1])); rows["mon"].append(np.full(m.sum(), k[0] // 100))
        rows["kidx"].append(np.full(m.sum(), i)); rows["cell"].append(np.flatnonzero(m.ravel())); rows["iv"].append(iv)
    T = {n: np.concatenate(x) for n, x in rows.items()}
    levels = sorted(set(T["rs"].tolist()))
    XR = design(T["f"], T["rs"], T["d"], levels, True)
    XI = np.hstack([XR, T["iv"]])
    up = T["f"] >= 0.40
    months = sorted(set(T["mon"].tolist()))
    PM, PH = {}, {}
    for a, X in (("R", XR), ("RI", XI)):
        pm, ph = np.full(len(X), np.nan), np.full(len(X), np.nan)
        for mo in months:
            te, tr = T["mon"] == mo, T["mon"] != mo
            pm[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], T["yM"][tr]).predict_proba(X[te])[:, 1]
            ph[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr & up], T["yH"][tr & up]).predict_proba(X[te])[:, 1]
        PM[a], PH[a] = pm, ph
    log(f"Section 170: {len(keys)} grids ({nomiss} without soil grid); {int(up.sum())} live cells >= .40")
    for a in PM:
        log(f"  {a}: live >= .40 mean P_M {PM[a][up].mean():.3f} (obs {T['yM'][up].mean():.3f}); P_M Brier on >= .40 cells "
            f"{np.mean((PM[a][up] - T['yM'][up]) ** 2):.4f}; P_H Brier {np.mean((PH[a][up] - T['yH'][up]) ** 2):.5f}")
    idx_by_k = [np.flatnonzero((T["kidx"] == i) & up) for i in range(len(keys))]
    curve = {}
    for a in PM:
        pts = []
        for th in THETAS:
            tot = np.zeros(6)
            for i, k in enumerate(keys):
                f = FG[k]
                j = idx_by_k[i]
                if len(j) == 0:
                    tot += areas(f, PPG[k], L); continue
                g = f.copy().ravel()
                keep = PM[a][j] >= th
                g[T["cell"][j][~keep]] = 0.39
                g[T["cell"][j][keep]] = np.minimum(g[T["cell"][j][keep]], 0.69)
                tot += areas(g.reshape(f.shape), PPG[k], L)
            pts.append((th, tot[2], tot[1], tot[0]))
        curve[a] = np.array(pts)
    live = np.array([areas(FG[k], PPG[k], L) for k in keys], float).sum(0)
    log(f"\n=== Curves (theta: wrong / verified / all MDT+ areas); live {int(live[2])} / {int(live[1])} / {int(live[0])} ===")
    for a, c in curve.items():
        log(f"  {a}: " + "; ".join(f"{t:.2f}: {int(w)}/{int(v)}/{int(n)}" for t, w, v, n in c[::2]))

    def interp(c, x_col, y_col, x):
        o = np.argsort(c[:, x_col])
        return float(np.interp(x, c[o, x_col], c[o, y_col]))
    r40 = curve["R"][np.argmin(np.abs(curve["R"][:, 0] - 0.40))]
    wR, vR = r40[1], r40[2]
    vI = interp(curve["RI"], 1, 2, wR)
    wI = interp(curve["RI"], 2, 1, vR)
    c1, c2 = vI >= 1.10 * vR, wI <= 0.85 * wR
    log(f"\n=== Pre-registered rule (R at theta .40: wrong {int(wR)}, verified {int(vR)}) ===")
    log(f"  (1) RI verified at {int(wR)} wrong: {vI:.0f} (need >= {1.10 * vR:.0f}) {'ok' if c1 else 'FAIL'}")
    log(f"  (2) RI wrong at {int(vR)} verified: {wI:.0f} (need <= {0.85 * wR:.0f}) {'ok' if c2 else 'FAIL'}")
    log("=> PASS: RI is the candidate reliability step" if (c1 and c2) else "=> FAIL: recorded")
    log("\n=== HIGH flag at the 167 volume (about 125 flag days) ===")
    for a in PH:
        mx = np.zeros(len(keys))
        np.maximum.at(mx, T["kidx"][up], PH[a][up])
        kap = np.sort(mx)[::-1][124]
        n = h = mm = 0
        for i, k in enumerate(keys):
            j = idx_by_k[i]
            if len(j) == 0 or mx[i] < kap:
                continue
            msk = np.zeros(grid.NY * grid.NX, bool)
            msk[T["cell"][j][PH[a][j] >= kap]] = True
            near = ndi.binary_dilation(msk.reshape(grid.NY, grid.NX), K3, iterations=2) & L
            n += 1; h += (PPG[k][near] >= 4).any(); mm += (PPG[k][near] >= 3).any()
        log(f"  {a}: kappa {kap:.3f}, flag days {n}, PP HIGH near {h / max(n, 1):.2f}, PP MDT+ near {mm / max(n, 1):.2f}")
    se = up & (T["rs"] == "SE|cool")
    if se.any():
        log("\n=== SE cool-season live cells >= .40 ===")
        log(f"  n {int(se.sum())}; soil pct quartiles {np.percentile(T['iv'][se, 0] * 100, [25, 50, 75]).round(0).tolist()}; "
            f"mean P_M R {PM['R'][se].mean():.3f} RS {PM['RI'][se].mean():.3f}; obs {T['yM'][se].mean():.3f}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
