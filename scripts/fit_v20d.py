"""Shadow model for section 40b: v2.0 stack + dryness (d30, d60, d_missing), fitted exactly as the live v2.0
(official masked UFVS labels, lr_fit(1.0), capped map from the fit-period out-of-sample predictions, coefficients on
all rows) -> models/stack_v20_dry_2run.json. Used by scripts/live_v20.py when models/ENABLE_V20D exists.
    V2A_TAG=2run python -m scripts.fit_v20d
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import hashlib
import json

import numpy as np

from ero import config as C, stack

OUT = C.MODELS / "stack_v20_dry_2run.json"


def main():
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix
    from scripts.inputs_ds import extra
    from scripts.stack_alternatives import lr_fit
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)  # official masked UFVS, as the live v2.0
    A, _, _ = addon_matrix(df)
    D, _ = extra(df)
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df), D])
    fit_v20.fit = lr_fit(1.0)
    model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + fit_v20.NAMES + ["d30", "d60", "d_missing"],
             "base": "v10", "variant": "v2.0 + dryness (section 40b shadow)", "days": {}}
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        _, _, _, mapping = fit_v20.preds(X, y, df, day, True)
        dd = (df.day == day).to_numpy()
        lr = fit_v20.fit(X[dd], y[dd])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], **mapping}
        print(f"day {day} done", flush=True)
    OUT.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"saved {OUT} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
