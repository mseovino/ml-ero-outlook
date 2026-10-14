"""Deploy sections 35/36 (run only after section 36 adopts): v2.0 stack on truth v2w + R-all low-rate maps on v2w.

1. v2.0 Stage B stack fitted exactly as scripts/fit_v20.py saves the live/shadow model (calibration map from the
   fit-period out-of-sample predictions, coefficients on all rows), on v2w labels -> models/stack_v20_v2w_2run.json;
   models/V20_STACK names it so scripts/live_v20.py uses it.
2. Full-data low-rate maps (section 35 design) on the refit's out-of-sample predictions with v2w labels ->
   models/lowrate_cal.json with "live": true (scripts/live_modelb.py applies it to the live v2.0, Days 1-3).
    V2A_TAG=2run python -m scripts.deploy_v2w
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import hashlib
import json

import numpy as np

from ero import config as C, stack


def main():
    from scripts import fit_v12, fit_v20
    from scripts.fit_v12_addons import addon_matrix
    from scripts.lowrate_cal import CANDS, K, full_maps
    from scripts.ne_analogs import frame
    assert C.TRUTH == "ufvs_v2w_masked"
    sec36 = (C.OUTPUT / "truth_v2w.txt").read_text(encoding="utf-8")
    assert "VERDICT: adopt the v2w refit" in sec36, "section 36 did not adopt the refit"
    df, Xc = fit_v12.load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + fit_v20.NAMES, "base": "v10",
             "variant": "v2.0 on truth v2w (VALIDATION.md section 36)", "truth": C.TRUTH, "days": {}}
    pw = np.full(len(df), np.nan)
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        p, _, _, mapping = fit_v20.preds(X20, y, df, day, True)
        dd = (df.day == day).to_numpy()
        pw[dd] = p[dd]
        lr = fit_v20.fit(X20[dd], y[dd])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], **mapping}
        print(f"day {day} stack done", flush=True)
    sp = C.MODELS / "stack_v20_v2w_2run.json"
    sp.write_text(json.dumps(model, indent=1), encoding="utf-8")
    (C.MODELS / "V20_STACK").write_text(sp.name, encoding="utf-8")
    fr = frame()
    fr["p_v20"], fr["label"] = pw[fr.k.values], y[fr.k.values]
    maps = full_maps(fr)
    mp = C.MODELS / "lowrate_cal.json"
    name = json.loads(mp.read_text())["candidate"]
    mp.write_text(json.dumps({"candidate": name, "groups": list(CANDS[name]), "lower_only": name == "R-east",
                              "maps": maps, "K": K, "truth": C.TRUTH, "live": True}, indent=1))
    print(f"saved {sp} sha256 {hashlib.sha256(sp.read_bytes()).hexdigest()}")
    print("maps: " + "; ".join(f"{k} {a:+.2f},{b:.2f}" for k, (a, b) in maps.items()))


if __name__ == "__main__":
    main()
