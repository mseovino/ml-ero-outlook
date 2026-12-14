"""Section 166 operating point for the impact-scale MDT / HIGH, live since 2026-12-13 (VALIDATION.md 166, 172, 173).

On impact-layer cells >= .40 (Days 1-3): P_M = P(PP >= MDT within 1 cell), P_H = P(PP HIGH within 1 cell), from
logistic fits on logit(live value) + Day 2 / Day 3 flags + region x season (scripts/s165_reliability.design).
MDT if P_M >= theta_M(day), else the cell becomes .39 (SLGT); HIGH (.70) if MDT and P_H >= theta_H(day); MDT cells get
.40 + .29 * min(1, (P_M - theta_M) / .30). Cells below .40 and Days 4-5 are unchanged.
Thresholds give fixed day-frequency targets (about 1.35 x WPC's 2025-07 .. 2026-09 MDT+ / HIGH day counts; a product
setting, never a model input).
    python -m scripts.op166 fit     -> models/op166.json (fit on every 2025-07-02 .. 2026-09-30 Day 1-3 grid)
"""
import json
import sys

import numpy as np

from ero import config as C

MODEL = C.MODELS / "op166.json"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
TGT_M = {1: 0.20, 2: 0.08, 3: 0.037}
TGT_H = {1: 0.015, 2: 0.005, 3: 0.0026}


def _design(f, rs, d, levels):
    """Same columns as scripts/s165_reliability.design(..., regional=True), self-contained for the live run."""
    p = np.clip(np.asarray(f, float), 1e-4, 1 - 1e-4)
    cols = [np.log(p / (1 - p))[:, None], np.stack([d == 2, d == 3], 1).astype(float),
            np.stack([rs == lv for lv in levels], 1).astype(float)]
    return np.hstack(cols)


def _prob(X, w):
    z = X @ np.asarray(w["coef"]) + w["intercept"]
    return 1 / (1 + np.exp(-z))


def apply(g, day, valid, model=None):
    """g: impact-layer probabilities (NY, NX) for ERO day `day` valid `valid` (YYYYMMDD). Returns (new grid, info)."""
    day = int(day)
    if day not in (1, 2, 3):
        return g, {"applied": False}
    m_ = model or json.loads(MODEL.read_text())
    from ero import grid
    L = grid.land_mask()
    reg = np.array(m_["regions"], dtype=object).reshape(L.shape)
    f = np.asarray(g, float)
    up = L & (np.nan_to_num(f) >= 0.40)
    info = {"applied": True, "live_mdt_cells": int(up.sum())}
    if not up.any():
        info.update(mdt_cells=0, high_cells=0)
        return g, info
    cool = (int(valid) // 100 % 100) in COOL
    rs = np.char.add(reg[up].astype(str), "|cool" if cool else "|warm")
    X = _design(f[up], rs, np.full(up.sum(), day), m_["levels"])
    pm, ph = _prob(X, m_["M"]), _prob(X, m_["H"])
    tm, th = m_["theta_M"][str(day)], m_["theta_H"][str(day)]
    mdt = pm >= tm
    hi = mdt & (ph >= th)
    v = np.where(mdt, 0.40 + 0.29 * np.minimum(1, (pm - tm) / 0.30), 0.39)
    v = np.where(hi, 0.70, v)
    out = f.copy()
    out[up] = v
    info.update(mdt_cells=int(mdt.sum()), high_cells=int(hi.sum()), pm_max=round(float(pm.max()), 3),
                ph_max=round(float(ph.max()), 3), theta_M=tm, theta_H=th)
    return out.astype(np.asarray(g).dtype), info


def theta(daymax, rate):
    x = np.sort(np.asarray(daymax))[::-1]
    k = max(1, int(round(rate * len(x))))
    return max(float(x[k - 1]), 1e-6) if len(x) else 1.0


def fit():
    from scipy import ndimage as ndi
    from sklearn.linear_model import LogisticRegression
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    K3 = np.ones((3, 3), bool)
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    rows = {n: [] for n in ("f", "yM", "yH", "rs", "d", "kidx")}
    for i, k in enumerate(keys):
        f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0)
        pp = np.asarray(PP[k[0]])
        m = L & (f >= 0.15)
        cool = (k[0] // 100 % 100) in COOL
        rows["f"].append(f[m]); rows["yM"].append(ndi.binary_dilation(pp >= 3, K3)[m])
        rows["yH"].append(ndi.binary_dilation(pp >= 4, K3)[m])
        rows["rs"].append(np.char.add(REG[m].astype(str), "|cool" if cool else "|warm"))
        rows["d"].append(np.full(m.sum(), k[1])); rows["kidx"].append(np.full(m.sum(), i))
    T = {n: np.concatenate(x) for n, x in rows.items()}
    levels = sorted(set(T["rs"].tolist()))
    X = _design(T["f"], T["rs"], T["d"], levels)
    up = T["f"] >= 0.40
    lm = LogisticRegression(C=1.0, max_iter=2000).fit(X, T["yM"])
    lh = LogisticRegression(C=1.0, max_iter=2000).fit(X[up], T["yH"][up])
    M = {"coef": lm.coef_[0].tolist(), "intercept": float(lm.intercept_[0])}
    H = {"coef": lh.coef_[0].tolist(), "intercept": float(lh.intercept_[0])}
    PM, PH = _prob(X, M), _prob(X, H)
    kd = np.array([k[1] for k in keys])
    mxM = np.zeros(len(keys)); np.maximum.at(mxM, T["kidx"][up], PM[up])
    thM = {d: theta(mxM[kd == d], TGT_M[d]) for d in (1, 2, 3)}
    ism = up & (PM >= np.array([thM[d] for d in T["d"]]))
    mxH = np.zeros(len(keys)); np.maximum.at(mxH, T["kidx"][ism], PH[ism])
    thH = {d: theta(mxH[kd == d], TGT_H[d]) for d in (1, 2, 3)}
    out = {"section": "VALIDATION 166 / 173", "fit_window": "2025-07-02..2026-09-30 Days 1-3", "n_grids": len(keys),
           "levels": levels, "regions": REG.astype(str).ravel().tolist(), "M": M, "H": H, "theta_M": {str(d): v for d, v in thM.items()},
           "theta_H": {str(d): v for d, v in thH.items()}, "targets_M": TGT_M, "targets_H": TGT_H}
    MODEL.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"op166 fit: {len(keys)} grids; theta_M {thM}; theta_H {thH}; days MDT " +
          " ".join(f"D{d} {int((mxM[kd == d] >= thM[d]).sum())}/{int((kd == d).sum())}" for d in (1, 2, 3)) +
          "; HIGH " + " ".join(f"D{d} {int((mxH[kd == d] >= thH[d]).sum())}" for d in (1, 2, 3)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["fit"]:
        fit()
    else:
        raise SystemExit(__doc__)
