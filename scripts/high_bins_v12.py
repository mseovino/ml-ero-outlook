"""How often have v1.2's highest probabilities verified? Held-back Jul-Oct 2026 (genuinely out of sample) and the
fit period (leave-one-month-out), bins 25-40 / 40-55 / 55-70 / 70%+, Days 1-5, masked full UFVS."""
import numpy as np
from sklearn.isotonic import IsotonicRegression

from scripts.fit_v12 import FIT_END, HOLD_START, fit, load
from scripts.fit_v12_addons import addon_matrix

BINS = ((0.25, 0.40, "25-40%"), (0.40, 0.55, "40-55%"), (0.55, 0.70, "55-70%"), (0.70, 1.01, "70%+"))


def table(p, y, valid, label):
    out = []
    for lo, hi, nm in BINS:
        s = (p >= lo) & (p < hi)
        out.append(f"{nm}: n={s.sum()} on {len(set(valid[s]))} days, fc {p[s].mean():.2f} obs {y[s].mean():.2f}"
                   if s.sum() else f"{nm}: none")
    print(f"  {label}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    fitp = (df.init <= FIT_END).to_numpy()
    hold = (df.init >= HOLD_START).to_numpy()
    month = (df.valid // 100).to_numpy()
    for day in (1, 2, 3, 4, 5):
        d = (df.day == day).to_numpy()
        fp, hp = d & fitp, d & hold
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
        print(f"Day {day}")
        table(iso.predict(oof[fp]), y[fp], df.valid.values[fp], "fit period (calibration in-sample)")
        ph = iso.predict(fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
        table(ph, y[hp], df.valid.values[hp], "held-back Jul-Oct 2026")
