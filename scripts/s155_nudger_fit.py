"""Section 155: final fit of the Stage-2 impact nudger (warm season only when applied; VALIDATION.md 155).
Same procedure as section 152 on all months: init_score = the deployed Candidate C logit (models/impact_overlay.json),
LightGBM nudger per day and seed, rounds from inner early stopping (training months 3 and 9 held out), isotonic on the
nudged in-sample probabilities.
    python -m scripts.s155_nudger_fit   -> data/processed/research/impact_nudger/ (booster_d<d>_s<s>.txt, nudger.json)
"""
import json

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.impact_overlay import _feats
from scripts.s115_overlay import iso_fit, office_counts, rows as srows
from scripts.s148_office_factor import factor
from scripts.s152_stage2 import EXTRA, PARAMS, SEEDS, U2, phys

OUT = C.PROCESSED / "research" / "impact_nudger"
sig = lambda z: 1 / (1 + np.exp(-z))


def tree_x(z, R, sel, fac, XP):
    lp = np.log(np.clip(R["p"][sel], 1e-3, 0.999) / (1 - np.clip(R["p"][sel], 1e-3, 0.999)))
    cool = (R["season"][sel] == "cool").astype(np.float32)
    return np.column_stack([z, lp, R["p"][sel], R["u"][sel], R["d30"][sel], fac[R["cell"][sel]], cool, XP[sel]]).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = json.loads((C.MODELS / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML = {k: v for k, v in S.ml_grids().items() if k[1] <= 3}
    REG, CWA = S.regions(), S.offices()
    R = srows(ML, dates, T, REG)
    XP, hit = phys(R)
    fac = np.array(model["cell_factor"], float)            # deployed MIN30 office factor per cell
    regs = np.array(model["cell_region"], object)
    strata = np.array([f"{regs[c]}|{s}" for c, s in zip(R["cell"], R["season"])], object)
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    months = np.unique(R["month"])
    meta = {"feats": ["z_candC", "logit_p", "p", "u_frac_n3", "d30", "office_factor", "is_cool"] + EXTRA + U2,
            "params": PARAMS, "seeds": list(SEEDS), "apply_months": [6, 7, 8, 9],
            "source": "VALIDATION 152 / 155; fitted on all months 2025-07..2026-09, Days 1-3", "days": {}}
    for d in (1, 2, 3):
        md = R["d"] == d
        idx = np.flatnonzero(md)
        X = _feats(R["p"][md], R["u"][md], R["d30"][md], fac[R["cell"][md]], strata[md], model["strata"])
        dm = model["days"][str(d)]
        z = X @ np.array(dm["coef"]) + dm["intercept"]
        ref = np.interp(sig(z), dm["iso_x"], dm["iso_y"])
        # inner early stopping, as in 152: Candidate C refit without two training months (MIN30 factor without them)
        tm = [m for m in months if (md & (R["month"] == m)).any()]
        vm = [tm[2], tm[8]]
        fi, va = md & ~np.isin(R["month"], vm), md & np.isin(R["month"], vm)
        tot = sum(v for k, v in OC.items() if k not in vm)
        g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
        f_ = factor("MIN30", tot, west_off, g)
        cfi = np.where(cw.ravel() >= 0, f_[np.clip(cw.ravel(), 0, None)], np.log(g))
        oh = (strata[:, None] == np.array(sorted(np.unique(strata)))[None, :]).astype(np.float32)
        lin = lambda s: np.column_stack([np.log(np.clip(R["p"][s], 1e-3, 0.999) / (1 - np.clip(R["p"][s], 1e-3, 0.999))),
                                         R["u"][s], R["d30"][s], cfi[R["cell"][s]], oh[s]])
        lri = LogisticRegression(C=1.0, max_iter=500).fit(lin(fi), R["y"][fi])
        zf, zv = lri.decision_function(lin(fi)), lri.decision_function(lin(va))
        yv = R["y"][va]
        l0 = -np.mean(yv * np.log(np.clip(sig(zv), 1e-7, 1)) + (1 - yv) * np.log(np.clip(1 - sig(zv), 1e-7, 1)))
        Xt = tree_x(z, R, md, fac, XP)
        meta["days"][str(d)] = {"seeds": {}}
        for s in SEEDS:
            p = {**PARAMS, "seed": s}
            dsf = lgb.Dataset(tree_x(zf, R, fi, cfi, XP), R["y"][fi], init_score=zf)
            dsv = lgb.Dataset(tree_x(zv, R, va, cfi, XP), yv, init_score=zv, reference=dsf)
            b = lgb.train(p, dsf, 200, valid_sets=[dsv], callbacks=[lgb.early_stopping(25, verbose=False)])
            bi = int(b.best_iteration) if b.best_score["valid_0"]["binary_logloss"] < l0 - 1e-6 else 0
            bt = lgb.train(p, lgb.Dataset(Xt, R["y"][md], init_score=z), max(bi, 1))
            fp = OUT / f"booster_d{d}_s{s}.txt"
            bt.save_model(str(fp))
            raw = sig(z + bt.predict(Xt, raw_score=True))
            iso = iso_fit(raw, R["y"][md])
            meta["days"][str(d)]["seeds"][str(s)] = {"rounds": bi, "booster": fp.name, "iso_x": iso.X_thresholds_.tolist(),
                                                    "iso_y": iso.y_thresholds_.tolist()}
            print(f"day {d} seed {s}: rounds {bi}", flush=True)
        meta["days"][str(d)]["ref_mean_candC"] = float(ref.mean())
    (OUT / "nudger.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
