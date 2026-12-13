"""Section 169: does IVT move the MDT trade-off curve of the live map? (VALIDATION.md 169)
    python -m scripts.s169_ivt_curve [SITE_JSON_DIR]   -> output/s169_ivt_curve.txt
R = 165 reliability (logit live + region x season + day); RI = R + IVT terms (168). Demote-only curves over theta.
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
from scripts.s168_ivt import ivt_feats

OUTF = C.OUTPUT / "s169_ivt_curve.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
THETAS = np.round(np.arange(0.20, 0.801, 0.02), 2)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ivt_terms(G, m):
    return np.column_stack([np.log1p(G["ivt_nb3"][m] / 100), G["ivt_dur"][m], np.log1p(G["upslope_max"][m] / 100)])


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
    for i, k in enumerate(keys):
        f, pp = FG[k], PPG[k]
        m = L & (f >= 0.15)
        cool = (k[0] // 100 % 100) in COOL
        G = ivt_feats(init_of(k[0], k[1]), k[1])
        if G is None:
            nomiss += 1
            iv = np.zeros((m.sum(), 3))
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
    log(f"Section 169: {len(keys)} grids ({nomiss} without IVT file); {int(up.sum())} live cells >= .40")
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
    if site:
        log("\n=== Descriptive: published live grids under RI (fit on all months), theta .40 ===")
        lm = LogisticRegression(C=1.0, max_iter=3000).fit(XI, T["yM"])
        lh = LogisticRegression(C=1.0, max_iter=3000).fit(XI[up], T["yH"][up])
        dec = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(np.frombuffer(base64.b64decode(f["grid"]), np.uint8)
                                                                        .reshape(grid.NY, grid.NX).astype(float))
        for stem, d in (("20261129", 3), ("20261130", 2), ("20261201", 1), ("20261213", 2)):
            p = Path(site) / f"{stem}.json"
            G = ivt_feats(int(stem), d)
            if not p.exists() or G is None:
                continue
            f = np.nan_to_num(dec(json.loads(p.read_text())["days"][str(d)]["fields"]["fg_imp"]))
            m = L & (f >= 0.40)
            if not m.any():
                log(f"  run {stem} Day {d}: no live MDT+"); continue
            X = np.hstack([design(f[m], np.char.add(REG[m].astype(str), "|cool"), np.full(m.sum(), d), levels, True), ivt_terms(G, m)])
            pm, ph = lm.predict_proba(X)[:, 1], lh.predict_proba(X)[:, 1]
            log(f"  run {stem} Day {d}: live MDT+ {int(m.sum())}; RI P_M max {pm.max():.2f} -> MDT kept {int((pm >= .40).sum())}; P_H max {ph.max():.3f}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
