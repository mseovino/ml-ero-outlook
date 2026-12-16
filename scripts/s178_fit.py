"""Section 178 deploy: all-months fit of the intensity calibration H1 (157's C1) for Days 1-3.
    python -m scripts.s178_fit [write]   -> models/impact_overlay.json "days_c1" (with write)
Same rows, office factor (the deployed MIN30 cell factors), strata and estimator as 157's C1 (LogisticRegression C=1,
max_iter=1000, then isotonic), plus the intensity columns of s157.intensity_cols on the inputs live reads
(v20_inputs ratio, ingr_inputs CAPE). Checks: the live apply path (impact_overlay.calibrate_c1) reproduces the fit on
every 7th valid day; the column builder equals s157's.
"""
import json
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.impact_overlay import MODEL, _feats, calibrate_c1, intensity_cols as io_cols
from scripts.s115_overlay import rows as srows
from scripts.s157_imp_intensity import attach_features, intensity_cols


def main(write=False):
    model = json.loads(MODEL.read_text())
    dates, T, _ = S.load_truth()
    ML, REG = S.ml_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    r, cape = attach_features(R)
    EX = np.column_stack(intensity_cols(r, cape))
    assert np.array_equal(EX, np.column_stack(io_cols(r, cape))), "live intensity columns differ from 157's"
    cell_fac = np.array(model["cell_factor"])
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    assert sorted(np.unique(strata).tolist()) == model["strata"]
    out, check = {}, {}
    for d in (1, 2, 3):
        m = R["d"] == d
        X = np.column_stack([_feats(R["p"][m], R["u"][m], R["d30"][m], cell_fac[R["cell"][m]], strata[m], model["strata"]), EX[m]])
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(X, R["y"][m])
        z = lr.predict_proba(X)[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(z, R["y"][m])
        out[str(d)] = {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
                       "iso_x": iso.X_thresholds_.tolist(), "iso_y": iso.y_thresholds_.tolist()}
        check[d] = (m, iso.predict(z))
        print(f"Day {d}: {int(m.sum()):,} rows; intensity coefs log r {lr.coef_[0][-4]:+.3f}, CAPE {lr.coef_[0][-3]:+.3f}", flush=True)
    new = dict(model)
    new["days_c1"] = out
    mx = 0.0
    for d, (m, ref) in check.items():
        idx = np.flatnonzero(m)
        for v in np.unique(R["v"][idx])[::7]:
            sel = idx[R["v"][idx] == v]
            g = lambda a: (lambda o: (o.__setitem__(R["cell"][sel], a[sel]), o.reshape(grid.NY, grid.NX))[1])(np.full(grid.NY * grid.NX, np.nan))
            p, d30, rr, cc = g(R["p"]), np.nan_to_num(g(R["d30"])), g(r), g(cape)
            o = calibrate_c1(p, d, int(v), d30, new, rr, cc)
            mx = max(mx, float(np.nanmax(np.abs(o.ravel()[R["cell"][sel]] - ref[np.searchsorted(idx, sel)]))))
    print(f"apply-path consistency (every 7th valid day): max |diff| {mx:.2e}", flush=True)
    assert mx < 1e-9, "apply path does not reproduce the fit"
    if write:
        new["rules"]["H1_days"] = [1, 2, 3]
        new["rules"]["note_178"] = ("2026-12-16 forecaster-approved: intensity calibration (157 C1, all months) below the MDT "
                                    "remap point, deployed calibration at and above it; Days 1-3 (VALIDATION 178)")
        new["source"] = model["source"] + "; intensity calibration below MDT H1 (178, 2026-12-16)"
        MODEL.write_text(json.dumps(new), encoding="utf-8")
        print(f"wrote {MODEL}")


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "write")
