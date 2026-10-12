"""Freeze v1.2L (shadow; VALIDATION.md section 31 finding + user OK 2026-10-12): v1.2 inputs with a LightGBM stack for
Days 1-3; Days 4-5 copied unchanged from the frozen v1.2 (LightGBM was no finding there).

Same procedure as v1.2's freeze (scripts/fit_v12.py): leave-one-month-out predictions on the fit period -> isotonic map;
final model refit on all rows (fit + held-back) with that map. LightGBM settings and the negative subsample are the
ones tested in section 31 (scripts/stack_alternatives.py).
    python -m scripts.fit_v12l      -> models/stack_v12l.json + models/stack_v12l_day{1,2,3}.txt
"""
import hashlib
import json

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ero import config as C
from scripts import fit_v12
from scripts.fit_v12_addons import addon_matrix, bss
from scripts.fit_v20 import cat_table
from scripts.stack_alternatives import lgb_fit

OUT = C.MODELS / "stack_v12l.json"


def main():
    df, Xc = fit_v12.load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    v12 = json.loads((C.MODELS / "stack_v12.json").read_text())
    model = {k: v for k, v in v12.items() if k != "days"}
    model.update({"variant": "v1.2L (LightGBM stack Days 1-3; Days 4-5 = frozen v1.2)",
                  "rule": "VALIDATION.md section 31", "days": {}})
    month = (df.valid // 100).to_numpy()
    P = np.full(len(df), np.nan)
    FP, HP = np.zeros(len(df), bool), np.zeros(len(df), bool)
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        d = (df.day == day).to_numpy()
        fp, hp = d & (df.init <= fit_v12.FIT_END).to_numpy(), d & (df.init >= fit_v12.HOLD_START).to_numpy()
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = lgb_fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
        P[fp] = iso.predict(oof[fp])
        P[hp] = iso.predict(lgb_fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
        FP |= fp; HP |= hp
        final = lgb_fit(X[d], y[d])
        fn = f"stack_v12l_day{day}.txt"
        final.b.save_model(str(C.MODELS / fn))
        model["days"][str(day)] = {"lgbm_file": fn, "lgbm_sha256": hashlib.sha256((C.MODELS / fn).read_bytes()).hexdigest(),
                                   "calib_x": [float(v) for v in iso.X_thresholds_],
                                   "calib_y": [float(v) for v in iso.y_thresholds_]}
        print(f"Day {day}: fit LOMO {bss(cat_table(P, y, df, fp)):.4f}  held-back {bss(cat_table(P, y, df, hp)):.4f}", flush=True)
    for day in (4, 5):
        model["days"][str(day)] = v12["days"][str(day)]
    print(f"Days 1-3: fit LOMO {bss(cat_table(P, y, df, FP)):.4f} (section 31: .0994), held-back "
          f"{bss(cat_table(P, y, df, HP)):.4f} (section 31: .1049)", flush=True)
    OUT.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"saved {OUT} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
