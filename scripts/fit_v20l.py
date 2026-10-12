"""Freeze v2.0L (shadow; VALIDATION.md section 31 finding + user OK 2026-10-12): v2.0 2-run inputs with a LightGBM
stack, Days 1-3.

Same procedure as the v2.0 shadow freeze (scripts/fit_v20.py with V20_SHADOW=1): fit-period leave-one-month-out
predictions -> capped calibration map (section 20 tail rule); final model refit on all rows (Jul 2025 - Oct 2026).
LightGBM settings and negative subsample as tested in section 31 (scripts/stack_alternatives.py).
    V2A_TAG=2run python -m scripts.fit_v20l    -> models/stack_v20l_shadow_2run.json + models/stack_v20l_2run_day{1,2,3}.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import hashlib
import json

import numpy as np

from ero import config as C, stack
from scripts import fit_v12, fit_v20
from scripts.fit_v12_addons import addon_matrix, bss
from scripts.stack_alternatives import lgb_fit

OUT = C.MODELS / "stack_v20l_shadow_2run.json"


def main():
    assert os.environ["V2A_TAG"] == "2run"
    df, Xc = fit_v12.load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    fit_v20.fit = lgb_fit
    model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + fit_v20.NAMES, "base": "v10",
             "variant": "v2.0L: v2.0 2-run inputs, LightGBM stack", "rule": "VALIDATION.md section 31", "days": {}}
    P = np.full(len(df), np.nan)
    FP, HP = np.zeros(len(df), bool), np.zeros(len(df), bool)
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        p, fp, hp, mapping = fit_v20.preds(X20, y, df, day, True)
        m = (df.day == day).to_numpy()
        P[m] = p[m]; FP |= fp; HP |= hp
        final = lgb_fit(X20[m], y[m])
        fn = f"stack_v20l_2run_day{day}.txt"
        final.b.save_model(str(C.MODELS / fn))
        model["days"][str(day)] = {"lgbm_file": fn, "lgbm_sha256": hashlib.sha256((C.MODELS / fn).read_bytes()).hexdigest(),
                                   "calib_x": [float(v) for v in mapping["calib_x"]],
                                   "calib_y": [float(v) for v in mapping["calib_y"]]}
        print(f"Day {day}: fit LOMO {bss(fit_v20.cat_table(P, y, df, fp)):.4f}  held-back "
              f"{bss(fit_v20.cat_table(P, y, df, hp)):.4f}", flush=True)
    print(f"Days 1-3: fit LOMO {bss(fit_v20.cat_table(P, y, df, FP)):.4f} (section 31: .1177), held-back "
          f"{bss(fit_v20.cat_table(P, y, df, HP)):.4f} (section 31: .1227)", flush=True)
    OUT.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"saved {OUT} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
