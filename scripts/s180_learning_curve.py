"""Section 180: learning curve for the v2.0 Days 1-3 coverage stack (research only; nothing live).
Arms keep a random fraction f of training valid days (0.50 / 0.75 / 1.00; seeds 0-2 for f < 1), fitted as the live
v2.0 (official masked UFVS labels, lr_fit(1.0)), isotonic-calibrated on their own training predictions.
A: fit period -> held-back inits (2026-07-01 on). B: leave-one-month-out on Nov 2025 - Mar 2026.
    V2A_TAG=2run python -m scripts.s180_learning_curve   -> output/s180_learning_curve.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ero import config as C

FRACS = (0.50, 0.75, 1.00)
SEEDS = (0, 1, 2)
COOL = (202511, 202512, 202601, 202602, 202603)
OUT = C.ROOT / "output" / "s180_learning_curve.txt"


def main():
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix, bss
    from scripts.stack_alternatives import lr_fit
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    fit = lr_fit(1.0)
    valid = df.valid.to_numpy()
    month = valid // 100
    day = df.day.to_numpy()
    fp = (df.init <= fit_v20.FIT_END).to_numpy()
    hp = (df.init >= fit_v20.HOLD_START).to_numpy()
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    def run(train, test, f, seed):
        """Predictions on `test` rows (Days 1-3) for one arm."""
        p = np.full(len(df), np.nan)
        for d in (1, 2, 3):
            tr = train & (day == d)
            if f < 1:
                days = np.unique(valid[tr])
                keep = np.random.default_rng(100 + seed).choice(days, size=int(round(f * len(days))), replace=False)
                tr &= np.isin(valid, keep)
            fit_v12.rng = np.random.default_rng(0)
            m = fit(X[tr], y[tr])
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(m.predict_proba(X[tr])[:, 1], y[tr])
            te = test & (day == d)
            p[te] = iso.predict(m.predict_proba(X[te])[:, 1])
        return p

    def score(p, m):
        t = fit_v20.cat_table(p, y, df, m)
        f, o = p[m] >= 0.05, y[m] == 1
        return bss(t), (f & o).sum() / max((f | o).sum(), 1)

    res = {}
    for exp in ("A", "B"):
        for f in FRACS:
            for seed in (SEEDS if f < 1 else (0,)):
                if exp == "A":
                    test = hp & (day <= 3)
                    p = run(fp, test, f, seed)
                else:
                    p = np.full(len(df), np.nan)
                    test = np.zeros(len(df), bool)
                    for mo in COOL:
                        te = fp & (month == mo) & (day <= 3)
                        q = run(fp & (month != mo), te, f, seed)
                        p[te] = q[te]
                        test |= te
                b, c = score(p, test)
                res[(exp, f, seed)] = (b, c)
                log(f"{exp} f={f:.2f} seed={seed}: BSS {b:.4f}  MRGL+ CSI {c:.4f}  (n days {np.unique(valid[test]).size})")

    log("\nSummary (mean over seeds; seed SD)")
    verdict = {}
    for exp in ("A", "B"):
        m = {f: np.mean([v[0] for k, v in res.items() if k[0] == exp and k[1] == f]) for f in FRACS}
        cs = {f: np.mean([v[1] for k, v in res.items() if k[0] == exp and k[1] == f]) for f in FRACS}
        sd = np.std([v[0] for k, v in res.items() if k[0] == exp and k[1] == 0.75], ddof=1)
        g1, g2 = m[0.75] - m[0.50], m[1.00] - m[0.75]
        climb = g1 > 0 and g2 > 0 and g2 > sd
        flat = g2 <= sd
        verdict[exp] = "climbing" if climb else ("flat" if flat else "mixed")
        log(f"{exp}: BSS .50 {m[0.5]:.4f}  .75 {m[0.75]:.4f}  1.00 {m[1.0]:.4f}; gains {g1:+.4f} / {g2:+.4f}; "
            f"seed SD(.75) {sd:.4f}; CSI {cs[0.5]:.4f} / {cs[0.75]:.4f} / {cs[1.0]:.4f} -> {verdict[exp]}")
        verdict[exp + "_g2"] = g2
    if verdict["A"] == verdict["B"] == "climbing":
        v = "STILL CLIMBING" + (" (B gain >= .005: consider an earlier refit)" if verdict["B_g2"] >= 0.005 else
                                " (B gain < .005: keep the April refit)")
    elif verdict["A"] == verdict["B"] == "flat":
        v = "FLAT (April refit as planned, no extra urgency)"
    else:
        v = "MIXED (April refit as planned, no extra urgency)"
    log(f"\nVerdict: {v}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
