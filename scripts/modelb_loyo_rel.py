"""Model B v0.2 diagnostic (VALIDATION.md section 29). Run: python -m scripts.modelb_loyo_rel -> stdout.
Leave-one-year-out (2021-2025) reliability of the v0.2 recipe: for each held-out year, fit LR on other years
(<= 2024 when holding out 2021-24; 2021-24 for 2025), calibrate with isotonic on inner LOYO OOF, score held-out year."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from scripts import fit_modelb as M
from ero import atlas14
a14 = atlas14.load(); tgt = M.targets_ari100()
for day in (1, 2, 3):
    rows, _ = M.table(day, tgt, a14["a14_missing"].astype(bool))
    X = np.concatenate([r[1] for r in rows]); y = np.concatenate([r[2] for r in rows])
    yr = np.concatenate([np.full(len(r[2]), r[0] // 10000) for r in rows])
    rng = np.random.default_rng(5); keep = y | (rng.random(len(y)) < 0.10)
    def fit(m):
        return M.make_pipeline(M.StandardScaler(), M.LogisticRegression(C=1.0, max_iter=3000)).fit(
            X[m & keep], y[m & keep], logisticregression__sample_weight=np.where(y[m & keep], 1.0, 10.0))
    for hold in (2021, 2022, 2023, 2024, 2025):
        pool = [k for k in (2021, 2022, 2023, 2024) if k != hold]
        inner = np.isin(yr, pool); oof = np.zeros(len(y))
        for k in pool:
            oof[yr == k] = fit(inner & (yr != k)).predict_proba(X[yr == k])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[inner], y[inner])
        h = yr == hold
        p = iso.predict(fit(inner).predict_proba(X[h])[:, 1]); yh = y[h]
        out = []
        for lo, hi in ((.02, .05), (.05, .15), (.15, 1.01)):
            s = (p >= lo) & (p < hi)
            out.append(f"{lo:.2f}+: fc {p[s].mean() if s.any() else 0:.3f} obs {yh[s].mean() if s.any() else 0:.3f} n={s.sum()}")
        print(f"D{day} hold {hold}: base {yh.mean():.5f} | " + " | ".join(out), flush=True)
print("== DONE")
