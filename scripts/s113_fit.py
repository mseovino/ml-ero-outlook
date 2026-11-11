"""VALIDATION.md section 113.1: fit the two shadow stacks P(I) and P(U) once, before the first shadow day.
    V2A_TAG=2run python -m scripts.s113_fit   -> models/stack_s112_I.json, models/stack_s112_U.json, output/s113_fit.txt
Coefficients on all backtest rows; capped map on the all-month leave-one-month-out raw out-of-fold predictions.
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
import hashlib
import json

import numpy as np

from ero import config as C, stack

OUT = []


def log(s=""):
    OUT.append(s)
    print(s, flush=True)


def main():
    from scripts import fit_v12
    from scripts.cap_calibration import capped_map
    from scripts.early_detect import CACHE
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.s112_target import design
    from scripts.stack_alternatives import lr_fit
    log(f"Section 113.1 shadow fit, {dt.datetime.now():%Y-%m-%d %H:%M}")
    live = json.loads((C.MODELS / "stack_v20_hfa_u_2run.json").read_text())
    z = np.load(CACHE)
    n = len(z["init"])
    L = np.load(C.PROCESSED / "ufvs_layers79.npz")
    ldates = L["dates"].tolist()
    li = {d: i for i, d in enumerate(ldates)}
    Z = L["Z"].astype(bool)
    fr = frame()
    k = fr.k.values
    inl = np.isin(fr.valid.values, ldates)
    lab, _, _ = impact_labels(fr)
    ti = np.array([li.get(v, 0) for v in fr.valid.values])
    lay = Z[ti, :, fr.iy.values, fr.ix.values]
    nonrec = lay[:, 0] | lay[:, 2] | lay[:, 3] | lay[:, 4]
    I = np.zeros(n); U = np.zeros(n); rows = np.zeros(n, bool)
    I[k] = lab
    U[k] = np.maximum(lab, nonrec & inl)
    rows[k[inl]] = True
    df, X = design()
    assert (df.init.values == z["init"]).all()
    assert X.shape[1] == len(live["feats"]), (X.shape, len(live["feats"]))
    day_arr, valid = z["day"], z["valid"]
    month = valid // 100
    fit = lr_fit(1.0)
    for nm, y in (("I", I), ("U", U)):
        model = {"feats": live["feats"], "base": live.get("base", "v10"), "target": nm,
                 "variant": f"section 113 shadow: v2.0 HFA + urban design trained on {'impact (FFW or report)' if nm == 'I' else 'impact or FFG exceedance (no recurrence-only)'}",
                 "procedure": "coefficients on all backtest rows; capped map on all-month leave-one-month-out raw out-of-fold predictions",
                 "rows": int(rows.sum()), "days": {}}
        for d in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(0)
            r = rows & (day_arr == d)
            raw = np.full(n, np.nan)
            for mo in np.unique(month[r]):
                tr, te = r & (month != mo), r & (month == mo)
                raw[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            cx, cy = capped_map(raw[r], y[r], valid[r])[1]
            lr = fit(X[r], y[r])
            model["days"][str(d)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                     "calib_x": [float(v) for v in cx], "calib_y": [float(v) for v in cy]}
            p = stack.predict(model, d, X[r])
            direct = np.interp(lr.predict_proba(X[r])[:, 1], cx, cy)
            log(f"  {nm} day {d}: rows {int(r.sum()):,}, event rate {y[r].mean():.4f}; stack.predict vs direct max |diff| "
                f"{np.max(np.abs(p - direct)):.2e}; in-sample mean {p.mean():.4f}")
        path = C.MODELS / f"stack_s112_{nm}.json"
        path.write_text(json.dumps(model, indent=1), encoding="utf-8")
        log(f"saved {path.name} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    (C.OUTPUT / "s113_fit.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
