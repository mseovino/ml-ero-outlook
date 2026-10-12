"""Model B v0 severity layer (VALIDATION.md section 27): fit on 2021-2024, test on 2025.

Target per (valid day, land cell): significant flash flood within 40 km (Storm Events Flash Flood/Flood with >= 1
death/injury or >= $1M damage, 12Z-12Z). Inputs: data/processed/sev_inputs (Days 1-5) + missing flags + season.
Per lead: logistic regression (all positives + 10% of negatives, reweighted). tau = smallest severity probability whose
fit-period cells reach a significant-impact rate >= 0.40. Reports on 2025: AUC, reliability, WPC HIGH days and the
hindsight candidates (output/modelb_diag2.csv), false-alarm days.
    python -m scripts.fit_modelb      -> output/modelb_checks_<target>_v02.txt, models/modelb_v02.json
v0.2 (section 29): isotonic calibration on leave-one-year-out predictions; tau = calibrated severity whose fit cells
reach the 100-yr rate seen inside WPC HIGH areas 2021-2024 (no frequency matching).
"""
import datetime as dt
import glob
import hashlib
import json

import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from ero import atlas14, config as C, features3, grid, stage4
from scripts.modelb_diag2 import storm_events

L = grid.land_mask()
IY, IX = np.nonzero(L)
FIT_END, TEST = 20241231, (20250101, 20251231)
rng = np.random.default_rng(5)
TARGET = os.environ.get("MODELB_TARGET", "ari100")  # "ari100" (section 28) or "impacts" (section 27, v0)


def targets_ari100():
    """Observed Stage IV >= local 100-yr amount (24-h or 6-h cell max) within 40 km, per valid day."""
    a14 = atlas14.load()
    out = {}
    d, end = dt.date(2021, 1, 1), dt.date(TEST[1] // 10000, 12, 31)
    while d <= end:
        x = stage4.load_day(d)
        if x is not None:
            q24 = features3._to_grid(x[0].astype(np.float32))[1]
            q6 = features3._to_grid(x[1].astype(np.float32))[1]
            with np.errstate(invalid="ignore"):
                hit = L & ((q24 >= a14["ari100_24h"]) | (q6 >= a14["ari100_6h"]))
            if hit.any():
                out[int(f"{d:%Y%m%d}")] = grid.points_within(grid.LAT2D[hit], grid.LON2D[hit]) & L
        d += dt.timedelta(days=1)
    return out


def targets():
    se = storm_events()
    se = se[(se.harm >= 1) | (se.dmg >= 1e6)]
    out = {}
    for v, g in se.groupby("valid"):
        out[int(v)] = grid.points_within(g.BEGIN_LAT.values, g.BEGIN_LON.values) & L
    return out


def feature_names(day):
    base = ["gf_p50_24", "gf_p100_24", "gf_p50_6", "gf_p100_6", "gf_rmax24", "gf_rmax6", "gf_mean24_in", "gf_rmax24_n5",
            "gf_rmax6_n5", "ag_p50_24", "ag_p100_24", "ag_p50_6", "ag_rmax24", "ag_rmax6", "ag_rmax24_n5"]
    if day == 1:
        base += ["hr_r24", "hr_r6", "hr_rpx24", "hr_rpx24_n5"]
    return base


def table(day, tgt, a14_missing):
    names = feature_names(day)
    rows = []
    for f in sorted(glob.glob(str(C.PROCESSED / "sev_inputs" / "*.npz"))):
        init = dt.datetime.strptime(f[-12:-4], "%Y%m%d").date()
        valid = int(f"{init + dt.timedelta(days=day - 1):%Y%m%d}")
        if valid > TEST[1]:
            continue
        z = np.load(f)
        X = np.column_stack([z[f"{day}_{n}"][IY, IX] for n in names])
        miss = {"gf_missing": ~np.isfinite(X[:, 0]), "ag_missing": ~np.isfinite(X[:, names.index("ag_p50_24")])}
        if day == 1:
            miss["hr_missing"] = ~np.isfinite(X[:, names.index("hr_r24")])
        X = np.clip(np.nan_to_num(X, nan=0.0, posinf=5.0), 0, 5)
        m = (valid // 100) % 100
        extra = np.column_stack([miss[k] for k in miss] + [a14_missing[IY, IX], np.full(len(IY), np.sin(2 * np.pi * m / 12)),
                                                          np.full(len(IY), np.cos(2 * np.pi * m / 12))])
        y = tgt[valid][IY, IX] if valid in tgt else np.zeros(len(IY), bool)
        rows.append((valid, np.hstack([X, extra]).astype(np.float32), y))
    cols = names + [k for k in ("gf_missing", "ag_missing", "hr_missing") if day == 1 or k != "hr_missing"] + \
        ["a14_missing", "month_sin", "month_cos"]
    return rows, cols


def main():
    a14 = atlas14.load()
    tgt = targets_ari100() if TARGET == "ari100" else targets()
    imp = targets() if TARGET == "ari100" else None
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    cand = pd.read_csv(C.OUTPUT / "modelb_diag2.csv")
    cand = cand[((cand.top == "MDT") & (cand.like_HIGH >= 0.72)) | ((cand.top == "SLGT") & (cand.like_MDT >= 0.95))]
    lines, model = [], {"days": {}, "rule": "VALIDATION.md section 27"}
    for day in (1, 2, 3, 4, 5):
        rows, cols = table(day, tgt, a14["a14_missing"].astype(bool))
        fit_rows = [r for r in rows if r[0] <= FIT_END]
        test_rows = [r for r in rows if TEST[0] <= r[0] <= TEST[1]]
        Xf = np.concatenate([r[1] for r in fit_rows]); yf = np.concatenate([r[2] for r in fit_rows])
        keep = yf | (rng.random(len(yf)) < 0.10)
        w = np.where(yf[keep], 1.0, 10.0)
        def mk():
            return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        yrs = np.concatenate([np.full(len(r[2]), r[0] // 10000) for r in fit_rows])
        oof = np.zeros(len(yf))
        for yr in np.unique(yrs):  # leave-one-year-out raw predictions for calibration (section 29)
            tr = keep & (yrs != yr)
            m_ = mk().fit(Xf[tr], yf[tr], logisticregression__sample_weight=np.where(yf[tr], 1.0, 10.0))
            oof[yrs == yr] = m_.predict_proba(Xf[yrs == yr])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof, yf)
        lr = mk()
        lr.fit(Xf[keep], yf[keep], logisticregression__sample_weight=w)
        pf = iso.predict(oof)
        hi_mask = np.concatenate([(W[(v, day)][IY, IX] >= 4) if (v, day) in W else np.zeros(len(IY), bool)
                                  for v, _, _ in fit_rows])
        wpc_rate = float(yf[hi_mask].mean()) if hi_mask.any() else float("nan")
        tau = None
        for t in np.unique(pf[pf > 0]):  # exact values: rounding could lift tau above the level it was chosen from
            sel = pf >= t
            if sel.sum() >= 50 and yf[sel].mean() >= wpc_rate:
                tau = float(t)
                break
        lines.append(f"Day {day}: target rate inside WPC Day-{day} HIGH areas 2021-2024 = {wpc_rate:.3f} "
                     f"({int(hi_mask.sum())} cells)")
        Xt = np.concatenate([r[1] for r in test_rows]); yt = np.concatenate([r[2] for r in test_rows])
        pt = iso.predict(lr.predict_proba(Xt)[:, 1])
        auc = roc_auc_score(yt, pt) if yt.any() else float("nan")
        if imp is not None:
            yi = np.concatenate([imp[v][IY, IX] if v in imp else np.zeros(len(IY), bool) for v, _, _ in test_rows])
            lines.append(f"Day {day}: 2025 AUC vs significant Storm Events impacts (validation): "
                         f"{roc_auc_score(yi, pt) if yi.any() else float('nan'):.3f}")
        lines.append(f"Day {day}: fit {len(fit_rows)} days, test {len(test_rows)} days; positive rate fit {yf.mean():.4f} "
                     f"test {yt.mean():.4f}; 2025 AUC {auc:.3f}; tau {tau}")
        for lo, hi in ((0, .02), (.02, .05), (.05, .15), (.15, .4), (.4, 1.01)):
            s = (pt >= lo) & (pt < hi)
            if s.sum():
                lines.append(f"   2025 severity {lo:.2f}-{min(hi, 1):.2f}: fc {pt[s].mean():.3f} obs {yt[s].mean():.3f} (n={s.sum()})")
        if tau is not None:
            fa, hitd = 0, 0
            for v, X, y in test_rows:
                p = iso.predict(lr.predict_proba(X)[:, 1]) >= tau
                if p.any():
                    if y[p].any():
                        hitd += 1
                    else:
                        fa += 1
            whigh = sum(1 for (v, d), c in W.items() if d == day and TEST[0] <= v <= TEST[1] and (c[L] >= 4).any())
            lines.append(f"   2025 days with any cell >= tau: {hitd + fa} ({hitd} with a significant impact under it, "
                         f"{fa} false-alarm days); WPC Day-{day} HIGH days in 2025: {whigh}")
            P = {v: iso.predict(lr.predict_proba(X)[:, 1]) for v, X, _ in rows}
            for (v, d), c in sorted(W.items()):
                if d == day and TEST[0] <= v <= TEST[1] and (c[L] >= 4).any() and v in P:
                    A = (c[IY, IX] >= 3)
                    lines.append(f"   WPC HIGH {v}: max severity in MDT+ area {P[v][A].max():.4f} ({'>= tau' if P[v][A].max() >= tau else 'below tau'})")
            for r in cand.itertuples():
                v = int(r.valid)
                if v in P and (v, 1) in W:
                    A = W[(v, 1)][IY, IX] >= {"MDT": 3, "SLGT": 2}[r.top]
                    if A.any():
                        tag = "test" if v >= TEST[0] else "in-sample"
                        lines.append(f"   hindsight {r.top}->{'HIGH' if r.top == 'MDT' else 'MDT'} {v} ({tag}): max severity "
                                     f"{P[v][A].max():.4f} ({'>= tau' if P[v][A].max() >= tau else 'below tau'})")
        sc, lg = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
        model["days"][str(day)] = {"cols": cols, "mean": [float(x) for x in sc.mean_], "scale": [float(x) for x in sc.scale_],
                                   "intercept": float(lg.intercept_[0]), "coef": [float(x) for x in lg.coef_[0]],
                                   "tau": tau, "auc_2025": auc, "target": TARGET,
                                   "calib_x": [float(x) for x in iso.X_thresholds_],
                                   "calib_y": [float(x) for x in iso.y_thresholds_], "wpc_high_rate": wpc_rate}
        print("\n".join(lines[-40:]), flush=True)
    text = "\n".join(lines)
    (C.OUTPUT / f"modelb_checks_{TARGET}_v02.txt").write_text(text + "\n", encoding="utf-8")
    p = C.MODELS / ("modelb_v02.json" if TARGET == "ari100" else "modelb_v0.json")
    p.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"saved {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
