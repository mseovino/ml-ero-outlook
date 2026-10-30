"""Freeze E2 (VALIDATION.md section 66; deployment approved by the user 2026-10-30): v1.2 design + add-on A + the
low-threshold 12Z-lagged EPS block, Days 4-5 only -> models/stack_e2.json (same convention as stack_v12.json: final
logistic refitted on all rows of the day, isotonic map from the fit-period leave-one-month-out predictions), and the
section 44 W maps refitted on E2's out-of-sample predictions -> models/d45_fixes.json "w_maps_e2".
Check first: the same map code on the cached v1.2 predictions must reproduce the deployed w_maps.
    V2A_TAG=2run python -m scripts.freeze_e2
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import json

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ero import config as C

EPS_FEATS = [f"eps_p{t}" for t in (1, 5, 10, 20, 25, 50, 100)] + [f"eps_p{t}_nmax" for t in (10, 25, 50)] + ["eps_missing"]
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def wmaps(fr, p):
    from scripts.lowrate_cal import fit_map
    out = {}
    for day in (4, 5):
        dm = (fr.day == day).to_numpy() & (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & (p >= 0.05) & (fr.cape_max.to_numpy() < 500)
        out[str(day)] = list(fit_map(p[dm], fr.label.values[dm], fr.valid.values[dm]))
    return out


def main():
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import frame45
    from scripts.early_detect import CACHE
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    z = np.load(CACHE)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    yo = z["label"].astype(float)
    df, Xc = fit_v12.load("v10")
    Aon, _, _ = addon_matrix(df)
    XE = np.hstack([Xc, Aon, eps_rows(df, True)])
    m12 = json.loads((C.MODELS / "stack_v12.json").read_text())
    assert XE.shape[1] == len(m12["feats"]) + len(EPS_FEATS)
    fr = frame45(z)
    fr["label"] = yw[fr.k.values]
    cfg = json.loads((C.MODELS / "d45_fixes.json").read_text())
    rep = wmaps(fr, fr.p_v12.to_numpy(float))
    worst = max(abs(a - b) for d in ("4", "5") for a, b in zip(rep[d], cfg["w_maps"][d]))
    print(f"W map reproduction on cached v1.2: {rep} vs deployed {cfg['w_maps']} (max |diff| {worst:.2e})", flush=True)
    if worst > 1e-6:
        raise SystemExit("W map fit does not reproduce the deployed maps; stopping")
    fit_v20.fit = lr_fit(1.0)
    vm = (df.valid // 100).to_numpy()
    model = {"feats": m12["feats"] + EPS_FEATS, "variant": "E2 (section 66): core+A+EPS12 low thresholds", "base": m12["base"],
             "addons": m12["addons"], "eps": "data/ai/ifsens_ep12_<init>.npz (previous day's 12Z EPS, steps 24-48 .. 120-144)",
             "days": {}}
    held = np.full(len(df), np.nan)
    for day in (4, 5):
        d = (df.day == day).to_numpy()
        fp = d & (df.init <= fit_v12.FIT_END).to_numpy()
        hp = d & (df.init >= fit_v12.HOLD_START).to_numpy()
        fit_v12.rng = np.random.default_rng(0)
        oof = np.zeros(len(df))
        for mo in np.unique(vm[fp]):
            tr, te = fp & (vm != mo), fp & (vm == mo)
            oof[te] = fit_v20.fit(XE[tr], yo[tr]).predict_proba(XE[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], yo[fp])
        held[fp] = iso.predict(oof[fp])
        held[hp] = iso.predict(fit_v20.fit(XE[fp], yo[fp]).predict_proba(XE[hp])[:, 1])
        lr = fit_v20.fit(XE[d], yo[d])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                   "calib_x": [float(v) for v in iso.X_thresholds_], "calib_y": [float(v) for v in iso.y_thresholds_]}
    ref = np.load(C.PROCESSED / "early_detect_preds_s66_E2.npz")
    raw66 = held[fr.k.values]
    print(f"E2 out-of-sample predictions rebuilt (rows {np.isfinite(raw66).sum():,})", flush=True)
    we2 = wmaps(fr, raw66)
    (C.MODELS / "stack_e2.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
    cfg["w_maps_e2"] = we2
    cfg["e2"] = {"live": True, "model": "stack_e2.json", "section": "VALIDATION.md 66",
                 "fallback": "v1.2 grid + w_maps when the EPS file or the E2 grid is missing"}
    (C.MODELS / "d45_fixes.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"wrote models/stack_e2.json and d45_fixes.json w_maps_e2 {we2}", flush=True)
    # consistency with the section 66 scored array (W + G on the same out-of-sample predictions)
    from scripts.d45_base import wg
    a = z["p_v12"].astype(float).copy()
    a[fr.k.values] = wg(fr, np.where(np.isfinite(raw66), raw66, fr.p_v12.to_numpy(float)))
    m = np.isfinite(ref["p_v12"]) & (z["day"] >= 4)
    print(f"rebuilt E2 first guess vs section 66 file: max |diff| {np.nanmax(np.abs(a[m] - ref['p_v12'][m])):.2e}", flush=True)


if __name__ == "__main__":
    main()
