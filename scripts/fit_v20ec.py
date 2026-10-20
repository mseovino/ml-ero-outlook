"""Shadow models for section 48 (user OK 2026-10-20): v2.0 stack + ECMWF instability, fitted exactly as the live v2.0
(official masked UFVS labels, lr_fit(1.0), capped map from the fit-period out-of-sample predictions, coefficients on
all rows), as in scripts/fit_v20d.py.
    F-ec : + log1p(HRES day-max MUCAPE / 1000), log1p(its 3x3-cell max / 1000)   -> models/stack_v20_ec_2run.json
    F-ens: + log1p(ENS member-mean day-max MUCAPE / 1000), ENS P(>= 1000 J/kg)  -> models/stack_v20_ens_2run.json
ECMWF inputs come from the previous 12Z run (scripts/ecmwf_cape.py, scripts/ecmwf_ens_cape.py); a missing value is
replaced by the GEFS day-max CAPE (then 0). `extra()` is shared by this fit, scripts/ec_instability.py's definition
and the live run (scripts/live_v20.py) so the transforms cannot drift.
    V2A_TAG=2run python -m scripts.fit_v20ec
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import hashlib
import json

import numpy as np

from ero import config as C, stack

OUT = {"ec": C.MODELS / "stack_v20_ec_2run.json", "ens": C.MODELS / "stack_v20_ens_2run.json"}
NAMES = {"ec": ["ec_cape_l", "ec_cape_n_l"], "ens": ["ens_mean_l", "ens_p1000"]}


def extra(kind, get, gefs):
    """(n, 2) extra columns. get(key) -> array or None for ec_cape_max, ec_cape_max_n, ens_mean, ens_p1000."""
    n = len(gefs)
    nan = np.full(n, np.nan, np.float32)
    g = lambda k: nan if get(k) is None else np.asarray(get(k), np.float32)
    lg = lambda v: np.log1p(np.clip(np.nan_to_num(np.where(np.isfinite(v), v, gefs), nan=0.0), 0, None) / 1000.0)
    if kind == "ec":
        return np.column_stack([lg(g("ec_cape_max")), lg(g("ec_cape_max_n"))])
    return np.column_stack([lg(g("ens_mean")), np.nan_to_num(g("ens_p1000"), nan=0.0)])


def main():
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.ec_instability import ec_columns
    from scripts.fit_v12_addons import addon_matrix
    from scripts.ne_analogs import frame
    from scripts.stack_alternatives import lr_fit
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)  # official masked UFVS, as the live v2.0
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    fr = frame()
    gf = np.full(len(df), np.nan, np.float32)
    gf[fr.k.values] = fr.cape_max.to_numpy(np.float32)
    keys = df[["init", "day", "iy", "ix"]]
    cols = {**ec_columns(keys, "ec"), **ec_columns(keys, "ens")}
    fit_v20.fit = lr_fit(1.0)
    for kind in ("ec", "ens"):
        X = np.hstack([X20, extra(kind, cols.get, gf)])
        model = {"feats": stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + fit_v20.NAMES + NAMES[kind],
                 "base": "v10", "variant": f"v2.0 + ECMWF {'HRES' if kind == 'ec' else 'ENS'} MUCAPE (section 48 shadow)", "days": {}}
        for day in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            _, _, _, mapping = fit_v20.preds(X, y, df, day, True)
            dd = (df.day == day).to_numpy()
            lr = fit_v20.fit(X[dd], y[dd])
            model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], **mapping}
            print(f"{kind} day {day} done", flush=True)
        OUT[kind].write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"saved {OUT[kind]} sha256 {hashlib.sha256(OUT[kind].read_bytes()).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
