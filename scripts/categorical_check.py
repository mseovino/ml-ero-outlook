"""Fair-format check: score the ML after converting it to ERO categories, the way the ERO (and CSU on WPC's site) is
drawn. Continuous probabilities have a built-in Brier-score advantage over 4-level categories; this removes it.

ML categorical = smoothed ML probability binned at 5/15/40/70%, then either (a) WPC's nominal category probabilities
or (b) best-case: each ML category given its observed frequency in-sample (the same treatment 'WPC best-case' gets).
Truth: frozen-masked full UFVS with recovered days. v1.0 2025 forward test and 2026.
"""
import os

os.environ["ERO_UFVS_PATH"] = os.path.join("data", "processed", "ufvs_v2_masked.npz")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ero import config as C, verify  # noqa: E402

THR = np.array([0.05, 0.15, 0.40, 0.70])
K = ["init", "day", "iy", "ix"]
rng = np.random.default_rng(0)


def main():
    for name, path in (("2025", C.PROCESSED / "v3" / "blend_clean_pred.parquet"),
                       ("2026", C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet")):
        df = pd.read_parquet(path, columns=K + ["valid", "wpc_cat", "prob"])
        df = df[df.wpc_cat >= 0].copy()
        df["prob_s"] = verify.smooth_oof(df)
        df = verify._apply_ufvs_truth(df)
        df["clim"] = verify._climatology(df)
        df["ml_cat"] = np.searchsorted(THR, df.prob_s.to_numpy(), side="right")
        df["wpc_best"] = df.groupby(["day", "wpc_cat"]).label.transform("mean")
        df["ml_cat_best"] = df.groupby(["day", "ml_cat"]).label.transform("mean")
        df["ml_cat_nom"] = verify.WPC_NOMINAL[df.ml_cat.to_numpy()]
        df["wpc_nom"] = verify.WPC_NOMINAL[df.wpc_cat.to_numpy()]
        y = df.label.astype(float)
        cols = {"ML continuous": "prob_s", "ML as categories (best-case)": "ml_cat_best",
                "WPC best-case": "wpc_best", "ML as categories (nominal)": "ml_cat_nom", "WPC as issued (nominal)": "wpc_nom"}
        for c in cols.values():
            df["e_" + c] = (df[c] - y) ** 2
        df["e_c"] = (df.clim - y) ** 2
        for day, g in df.groupby("day"):
            per = g.groupby("valid")[[f"e_{c}" for c in cols.values()] + ["e_c"]].sum()
            bss = {k: 1 - per[f"e_{c}"].sum() / per.e_c.sum() for k, c in cols.items()}
            days = per.index.to_numpy()
            bl = [days[i:i + 14] for i in range(0, len(days), 14)]
            wins = 0
            for _ in range(1000):
                s = per.loc[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])]
                wins += s.e_ml_cat_best.sum() < s.e_wpc_best.sum()
            frac = (per.e_ml_cat_best < per.e_wpc_best).mean()
            print(f"{name} Day {day}: " + " | ".join(f"{k} {v:.3f}" for k, v in bss.items())
                  + f" || ML-cat-best beats WPC-best on {frac:.0%} of days, P(better overall) {wins / 10:.0f}%", flush=True)


if __name__ == "__main__":
    main()
