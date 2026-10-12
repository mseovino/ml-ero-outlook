"""Model B v0.3 (VALIDATION.md section 30): GEFS 5-member severity layer on ~20 years, leave-one-year-out evaluation.

Target: observed Stage IV >= Atlas 14 100-yr (24-h or 6-h cell max) within 40 km (section 28); days without Stage IV
are dropped (not counted as negatives). Inputs: data/processed/sev5_inputs (build_sev5_inputs.py).
Per lead: logistic regression (all positives + 10% of negatives, reweighted x10). Raw leave-one-year-out (LOYO)
predictions for every year 2002-2024; year Y is calibrated by isotonic regression fit on the other years' LOYO
predictions and targets (Y's targets never used for Y). Final model: fit 2002-2024 + isotonic on all LOYO
predictions; 2025 scored with it (fourth look). Gate 0 and the pass checks are in section 30.
    python -m scripts.fit_modelb3 gate0     -> data-consistency check only
    python -m scripts.fit_modelb3 gate0b    -> transfer test (section 30a): reforecast-trained model on 2021-2024 ops
    python -m scripts.fit_modelb3           -> output/modelb_v03_checks.txt, models/modelb_v03.json
Variants (section 30b, env MODELB_V03_VARIANT): c = + src_reforecast input; d = reforecast inputs from quantile-mapped
QPF (data/processed/sev5q_inputs, build_sev5q_inputs.py); e = d + src_reforecast. Outputs get suffix _v03<variant>.
"""
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ero import atlas14, config as C, features3, grid, stage4

L = grid.land_mask()
A14 = atlas14.load()
COVER = L & np.isfinite(A14["ari100_24h"])
IY, IX = np.nonzero(L)
SRC = C.PROCESSED / "sev5_inputs"
SRCQ = C.PROCESSED / "sev5q_inputs"
VARIANT = os.environ.get("MODELB_V03_VARIANT", "")
KM = float(os.environ.get("MODELB_TARGET_KM", "40"))  # target radius (v0.4 candidate: 100 km)
assert VARIANT in ("", "c", "d", "e"), VARIANT
MODEL = os.environ.get("MODELB_V03_MODEL", "lr")  # "lr" or "lgbm" (section 30b amendment 2 (f))
SEED = int(os.environ.get("MODELB_V03_SEED", "7"))  # negative-subsample seed ((g): 101, 202)
BAG = int(os.environ.get("MODELB_V03_BAG", "1"))  # section 32: members per bag (SEED = base seed)
DAYS = tuple(int(x) for x in os.environ.get("MODELB_V03_DAYS", "1,2,3,4,5").split(","))
assert MODEL in ("lr", "lgbm"), MODEL
TAG = ("v04" if KM != 40 else "v03") + f"{VARIANT}" + (f"_r{int(KM)}" if KM != 40 else "") + ("_lgbm" if MODEL == "lgbm" else "") + (f"_s{SEED}" if SEED != 7 else "") + (f"_bag{BAG}" if BAG > 1 else "")
LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=SEED)
LGB_ROUNDS = 300
OPS_START = 20210101
TGT = C.PROCESSED / "modelb_target_ari100_2002_2025.npz"
RAWHITS = C.PROCESSED / "modelb_rawhits_2002_2025.npz"  # scripts/modelb_rawhits.py
NAMES = ["g5_p50_24", "g5_p100_24", "g5_p50_6", "g5_p100_6", "g5_rmax24", "g5_rmax6", "g5_mean24_in", "g5_rmax24_n5",
         "g5_rmax6_n5"]
COLS = NAMES + ["g5_missing", "a14_missing", "month_sin", "month_cos"] + (["src_reforecast"] if VARIANT in ("c", "e") else [])
FINAL_FIT_END, TEST = 20241231, (20250101, 20251231)
# fixed before any v0.3 result was seen (section 30 report list): valid dates (12Z start)
FAMOUS = {"Nashville": [20100501, 20100502], "Colorado Front Range": [20130911, 20130912],
          "Houston Memorial Day": [20150525], "South Carolina": [20151003, 20151004], "Houston Tax Day": [20160417],
          "West Virginia": [20160623], "Ellicott City 2016": [20160730], "Louisiana": [20160812, 20160813],
          "Harvey": [20170826, 20170827, 20170828], "Ellicott City 2018": [20180527], "Florence": [20180914, 20180915]}


def targets_from_raw(km):
    """Target at radius km derived from the raw hit cells (exact same hit definition as targets())."""
    z = np.load(RAWHITS)
    out = {int(v): np.zeros((grid.NY, grid.NX), bool) for v in z["valid"]}
    hv, hc = z["hit_valid"], z["hit_cell"]
    for v in np.unique(hv):
        k = hc[hv == v]
        iy, ix = np.unravel_index(k, (grid.NY, grid.NX))
        out[int(v)] = grid.points_within(grid.LAT2D[iy, ix], grid.LON2D[iy, ix], km=km) & L
    return out


def targets():
    """{valid: bool (NY, NX)} for every day with Stage IV, 2002-07-01..2025-12-31 (cached)."""
    if KM != 40:
        return targets_from_raw(KM)
    if TGT.exists():
        z = np.load(TGT)
        out = {int(v): np.zeros((grid.NY, grid.NX), bool) for v in z["valid"]}
        for v, k in zip(z["hit_valid"], z["hit_cell"]):
            out[int(v)].flat[k] = True
        return out
    out = {}
    d = dt.date(2002, 7, 1)
    while d <= dt.date(2025, 12, 31):
        x = stage4.load_day(d)
        if x is not None:
            q24 = features3._to_grid(x[0].astype(np.float32))[1]
            q6 = features3._to_grid(x[1].astype(np.float32))[1]
            with np.errstate(invalid="ignore"):
                hit = L & ((q24 >= A14["ari100_24h"]) | (q6 >= A14["ari100_6h"]))
            out[int(f"{d:%Y%m%d}")] = (grid.points_within(grid.LAT2D[hit], grid.LON2D[hit]) & L) if hit.any() \
                else np.zeros((grid.NY, grid.NX), bool)
        d += dt.timedelta(days=1)
    hv = np.concatenate([np.full(int(m.sum()), v) for v, m in out.items()])
    hc = np.concatenate([np.flatnonzero(m) for m in out.values()])
    np.savez_compressed(TGT, valid=np.array(list(out)), hit_valid=hv, hit_cell=hc)
    return out


def files():
    """Input files for this variant: reforecast inits from the quantile-mapped set for d/e, else sev5_inputs."""
    out = []
    for f in sorted(SRC.glob("*.npz")):
        if VARIANT in ("d", "e") and int(f.stem) < OPS_START:
            f = SRCQ / f.name
            if not f.exists():
                continue
        out.append(f)
    return out


def table(day, tgt):
    vs, Xs, ys = [], [], []
    for f in files():
        init = dt.datetime.strptime(f.stem, "%Y%m%d").date()
        valid = int(f"{init + dt.timedelta(days=day - 1):%Y%m%d}")
        if valid not in tgt or valid > TEST[1]:
            continue
        z = np.load(f)
        X = np.column_stack([z[f"{day}_{n}"][IY, IX] for n in NAMES])
        miss = ~np.isfinite(X[:, NAMES.index("g5_p50_24")]) | np.isnan(X).all(1)
        X = np.clip(np.nan_to_num(X, nan=0.0, posinf=5.0), 0, 5)
        m = (valid // 100) % 100
        cols = [miss, A14["a14_missing"][IY, IX].astype(bool), np.full(len(IY), np.sin(2 * np.pi * m / 12)),
                np.full(len(IY), np.cos(2 * np.pi * m / 12))]
        if VARIANT in ("c", "e"):
            cols.append(np.full(len(IY), float(int(f.stem) < OPS_START)))
        extra = np.column_stack(cols)
        vs.append(np.full(len(IY), valid, np.int32)); Xs.append(np.hstack([X, extra]).astype(np.float32))
        ys.append(tgt[valid][IY, IX])
    return np.concatenate(vs), np.concatenate(Xs), np.concatenate(ys)


def gate0():
    """Section 30 Gate 0: reforecast 2015-2019 vs operational 2021-2025 input climatology (land, Atlas 14 covered)."""
    lines = []
    cy, cx = np.nonzero(COVER)
    for day in (1, 2, 3, 4, 5):
        acc = {}
        for f in files():
            y = int(f.stem[:4])
            per = "refcst" if 2015 <= y <= 2019 else "ops" if 2021 <= y <= 2025 else None
            if per is None:
                continue
            z = np.load(f)
            a, b = z[f"{day}_g5_rmax24"][cy, cx], z[f"{day}_g5_p50_24"][cy, cx]
            if np.isnan(a).all():
                continue
            s = acc.setdefault(per, np.zeros(4))
            s += [np.nansum(a >= 1), np.nansum(b >= 0.4), np.isfinite(a).sum(), np.nanmean(z[f"{day}_g5_mean24_in"][cy, cx])]
        r1 = (acc["refcst"][0] / acc["refcst"][2]) / (acc["ops"][0] / acc["ops"][2])
        r2 = (acc["refcst"][1] / acc["refcst"][2]) / (acc["ops"][1] / acc["ops"][2])
        ok = all(1 / 1.3 <= r <= 1.3 for r in (r1, r2))
        lines.append(f"Gate 0 Day {day}: rmax24>=1 freq refcst {acc['refcst'][0] / acc['refcst'][2]:.5f} ops "
                     f"{acc['ops'][0] / acc['ops'][2]:.5f} (ratio {r1:.2f}); p50_24>=0.4 freq refcst "
                     f"{acc['refcst'][1] / acc['refcst'][2]:.5f} ops {acc['ops'][1] / acc['ops'][2]:.5f} (ratio {r2:.2f}) "
                     f"-> {'PASS' if ok else 'FAIL'}")
        print(lines[-1], flush=True)
    return lines


def gate0b(tgt):
    """Section 30a: fit on reforecast 2002-2019 only, apply unchanged to operational 2021-2024."""
    lines = []
    rng = np.random.default_rng(11)
    for day in (1, 2, 3):
        v, X, y = table(day, tgt)
        yr = v // 10000
        ref, ops = yr <= 2019, (yr >= 2021) & (yr <= 2024)
        keep = y | (rng.random(len(y)) < 0.10)
        raw = np.full(len(y), np.nan)
        for k in np.unique(yr[ref]):
            tr = keep & ref & (yr != k)
            raw[yr == k] = mk().fit(X[tr], y[tr], logisticregression__sample_weight=np.where(y[tr], 1.0, 10.0)
                                    ).predict_proba(X[yr == k])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw[ref], y[ref])
        tr = keep & ref
        lr = mk().fit(X[tr], y[tr], logisticregression__sample_weight=np.where(y[tr], 1.0, 10.0))
        po, yo = iso.predict(lr.predict_proba(X[ops])[:, 1]), y[ops]
        pr, yr_ = iso.predict(raw[ref]), y[ref]
        auc = roc_auc_score(yo, po)
        ok = auc >= (0.85 if day <= 2 else 0.80)
        lines.append(f"Gate 0b Day {day}: reforecast LOYO AUC {roc_auc_score(yr_, pr):.3f}; operational 2021-2024 AUC {auc:.3f}")
        for lo, hi in ((.02, .05), (.05, .15), (.15, .4), (.4, 1.01)):
            for name, pp, yy in (("refcst LOYO", pr, yr_), ("ops 2021-24", po, yo)):
                s_ = (pp >= lo) & (pp < hi)
                if s_.sum():
                    r = yy[s_].mean() / pp[s_].mean()
                    flag = ""
                    if name.startswith("ops") and s_.sum() >= 200:
                        flag = " ok" if 1 / 1.5 <= r <= 1.5 else " OUT"
                        ok &= flag == " ok"
                    lines.append(f"   {name} {lo:.2f}-{min(hi, 1):.2f}: fc {pp[s_].mean():.3f} obs {yy[s_].mean():.3f} "
                                 f"(n={s_.sum()}){flag}")
        lines.append(f"   -> {'PASS' if ok else 'FAIL'}")
        print("\n".join(lines[-12:]), flush=True)
    return lines


def mk():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def fit_m(Xa, ya, seed=None):
    """Fit the configured model on rows with the x10 negative weight (negatives were subsampled at 10%)."""
    w = np.where(ya, 1.0, 10.0)
    if MODEL == "lgbm":
        import lightgbm as lgb
        mono = [1] * len(NAMES) + [0] * (Xa.shape[1] - len(NAMES))
        return lgb.train({**LGB_PARAMS, "monotone_constraints": mono, **({"seed": seed} if seed is not None else {})}, lgb.Dataset(Xa, ya.astype(np.float32), weight=w),
                         LGB_ROUNDS)
    return mk().fit(Xa, ya, logisticregression__sample_weight=w)


def pred_m(m, Xa):
    return m.predict(Xa) if MODEL == "lgbm" else m.predict_proba(Xa)[:, 1]


def main():
    if sys.argv[1:] == ["gate0"]:
        gate0()
        return
    if sys.argv[1:] == ["gate0b"]:
        (C.OUTPUT / "modelb_v03_gate0b.txt").write_text("\n".join(gate0b(targets())) + "\n", encoding="utf-8")
        return
    tgt = targets()
    W = None
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    lines = [f"Model B {TAG} (VALIDATION.md sections 30/30b); inputs {COLS}"] + gate0()
    model = {"rule": "VALIDATION.md sections 30/30b", "variant": TAG, "cols": COLS, "days": {}}
    verdict = {}
    rng = np.random.default_rng(SEED)
    for day in DAYS:
        v, X, y = table(day, tgt)
        yr = v // 10000
        if BAG == 1:
            keeps = [(y | (rng.random(len(y)) < 0.10), None)]
        else:  # section 32: each member its own negative subsample and LightGBM seed
            assert MODEL == "lgbm"
            keeps = [(y | (np.random.default_rng(SEED * 1000 + b).random(len(y)) < 0.10), SEED * 1000 + b) for b in range(BAG)]
        keep = keeps[0][0]

        def fitb(mask):
            return [fit_m(X[kp & mask], y[kp & mask], seed=sd) for kp, sd in keeps]

        def predb(ms, Xa):
            return np.mean([pred_m(m, Xa) for m in ms], axis=0)
        fit_years = [k for k in np.unique(yr) if k <= 2024]
        raw = np.full(len(y), np.nan)
        for k in fit_years:
            raw[yr == k] = predb(fitb((yr <= 2024) & (yr != k)), X[yr == k])
        cal = np.full(len(y), np.nan)
        hist = yr <= 2024
        for k in fit_years:
            o = hist & (yr != k)
            iso_k = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw[o], y[o])
            cal[yr == k] = iso_k.predict(raw[yr == k])
        ph, yh = cal[hist], y[hist]
        auc = roc_auc_score(yh, ph)
        lines.append(f"\nDay {day}: {len(np.unique(v[hist]))} days 2002-2024 with Stage IV; positive rate {yh.mean():.5f}; "
                     f"pooled LOYO AUC {auc:.3f}")
        rel_ok = True
        for lo, hi in ((.02, .05), (.05, .15), (.15, .4), (.4, 1.01)):
            s = (ph >= lo) & (ph < hi)
            if s.sum():
                r = yh[s].mean() / ph[s].mean()
                flag = "" if s.sum() < 200 else (" ok" if 1 / 1.5 <= r <= 1.5 else " OUT")
                rel_ok &= flag != " OUT"
                lines.append(f"   pooled {lo:.2f}-{min(hi, 1):.2f}: fc {ph[s].mean():.3f} obs {yh[s].mean():.3f} (n={s.sum()}){flag}")
        ops_ok = True
        opsm = (yr >= 2021) & (yr <= 2024)
        brier_ops = float(np.mean((cal[opsm] - y[opsm]) ** 2))
        lines.append(f"   operational 2021-24 LOYO Brier {brier_ops:.4e} (selection score, section 30b)")
        for lo, hi in ((.02, .05), (.05, .15), (.15, .4), (.4, 1.01)):
            s = opsm & (cal >= lo) & (cal < hi)
            if s.sum():
                r = y[s].mean() / cal[s].mean()
                flag = "" if s.sum() < 200 else (" ok" if 1 / 1.5 <= r <= 1.5 else " OUT")
                ops_ok &= flag != " OUT"
                lines.append(f"   operational 2021-24 LOYO {lo:.2f}-{min(hi, 1):.2f}: fc {cal[s].mean():.3f} obs {y[s].mean():.3f} "
                             f"(n={s.sum()}){flag}")
        per, good, cnt = [], 0, 0
        for k in fit_years:
            s = (yr == k) & (cal >= 0.05)
            if s.sum() >= 100:
                r = y[s].mean() / cal[s].mean()
                cnt += 1; good += 0.5 <= r <= 2.0
                per.append(f"{k}:{r:.2f}(n={s.sum()})")
            elif s.sum():
                per.append(f"{k}:[n={s.sum()}]")
        lines.append(f"   per-year obs/fc in >=0.05 bin: {' '.join(per)}")
        lines.append(f"   stability: {good}/{cnt} eligible years within 0.5-2.0 "
                     f"({'PASS' if cnt and good / cnt >= 0.75 else 'FAIL'})")
        hi_mask = np.zeros(len(y), bool)
        for (vv, dd), c in W.items():
            if dd == day and vv <= 20241231:
                s = v == vv
                if s.any():
                    hi_mask[s] = c[IY, IX] >= 4
        wpc_rate = float(y[hi_mask].mean()) if hi_mask.any() else float("nan")
        tau = None
        for t in np.unique(ph[ph > 0]):
            s = ph >= t
            if s.sum() >= 50 and yh[s].mean() >= wpc_rate:
                tau = float(t)
                break
        lines.append(f"   WPC Day-{day} HIGH-area 100-yr rate 2021-2024: {wpc_rate:.3f} ({int(hi_mask.sum())} cells); tau {tau}")
        stab_ok = bool(cnt) and good / cnt >= 0.75
        auc_ok = auc >= (0.85 if day <= 2 else 0.80)
        allok = auc_ok and rel_ok and ops_ok and stab_ok and tau is not None
        verdict[day] = bool(allok)
        lines.append(f"   checks: AUC {'PASS' if auc_ok else 'FAIL'}; pooled reliability {'PASS' if rel_ok else 'FAIL'}; "
                     f"operational reliability {'PASS' if ops_ok else 'FAIL'}; stability {'PASS' if stab_ok else 'FAIL'}; "
                     f"tau {'defined' if tau is not None else 'undefined'} -> Day {day} {'PASS' if allok else 'FAIL'}")
        for name, dates in FAMOUS.items():
            vals = []
            for vv in dates:
                s = v == vv
                if s.any():
                    vals.append(f"{vv % 10000:04d} max {cal[s].max():.3f}{' >=tau' if tau is not None and cal[s].max() >= tau else ''}"
                                f" obs100 {'yes' if y[s].any() else 'no'}")
            lines.append(f"   {name}: {'; '.join(vals) if vals else 'no data'}")
        # final model (2002-2024) and 2025 (fourth look)
        lr = fitb(hist)
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw[hist], y[hist])
        t5 = (v >= TEST[0]) & (v <= TEST[1])
        if t5.any():
            p5 = iso.predict(predb(lr, X[t5])); y5 = y[t5]
            lines.append(f"   2025 (fourth look): AUC {roc_auc_score(y5, p5):.3f}")
            for lo, hi in ((.02, .05), (.05, .15), (.15, 1.01)):
                s = (p5 >= lo) & (p5 < hi)
                if s.sum():
                    lines.append(f"      2025 {lo:.2f}+: fc {p5[s].mean():.3f} obs {y5[s].mean():.3f} (n={s.sum()})")
            if tau is not None:
                v5 = v[t5]
                days_over = {int(x) for x in np.unique(v5[p5 >= tau])}
                hit = sum(1 for x in days_over if y5[(v5 == x) & (p5 >= tau)].any())
                lines.append(f"      2025 days with any cell >= tau: {len(days_over)} ({hit} with observed 100-yr under it)")
                for (vv, dd), c in sorted(W.items()):
                    if dd == day and TEST[0] <= vv <= TEST[1] and (c[L] >= 4).any():
                        s = v5 == vv
                        A = c[IY, IX] >= 3
                        mx = p5[s][A].max() if s.any() and A.any() else float("nan")
                        lines.append(f"      WPC HIGH {vv}: max severity in MDT+ area {mx:.4f} ({'>= tau' if mx >= tau else 'below tau'})")
        if MODEL == "lgbm":
            files = []
            for b, m_ in enumerate(lr):
                fn = f"modelb_{TAG}_day{day}" + (f"_m{b}" if len(lr) > 1 else "") + ".txt"
                m_.save_model(str(C.MODELS / fn))
                files.append(fn)
            fitted = {"lgbm_file": files[0]} if len(files) == 1 else {"lgbm_files": files}
        else:
            sc, lg = lr[0].named_steps["standardscaler"], lr[0].named_steps["logisticregression"]
            fitted = {"mean": [float(x) for x in sc.mean_], "scale": [float(x) for x in sc.scale_],
                      "intercept": float(lg.intercept_[0]), "coef": [float(x) for x in lg.coef_[0]]}
        model["days"][str(day)] = {**fitted, "seed": SEED, "model": MODEL,
                                   "calib_x": [float(x) for x in iso.X_thresholds_],
                                   "calib_y": [float(x) for x in iso.y_thresholds_], "tau": tau, "wpc_high_rate": wpc_rate,
                                   "loyo_auc": float(auc), "brier_ops_2021_2024": brier_ops, "pass": bool(verdict[day])}
        print("\n".join(lines[-60:]), flush=True)
    ok = all(verdict.get(d, False) for d in (1, 2, 3) if d in DAYS)
    lines.append(f"\nVERDICT {TAG}: {'PASS' if ok else 'FAIL'} (Days 1-3: {verdict})")
    print(lines[-1], flush=True)
    (C.OUTPUT / f"modelb_{TAG}_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    p = C.MODELS / f"modelb_{TAG}.json"
    p.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"saved {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
