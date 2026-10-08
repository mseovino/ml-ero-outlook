"""Is WPC conservative over Florida? Category reliability and misses over the Florida peninsula vs the rest of CONUS.

Florida peninsula: land cells south of 30.75N and east of 83.5W. v1.0 (2025 forward test + 2026), Days 1-3,
frozen-masked full UFVS with recovered days. For WPC: observed frequency inside each category, and the share of
observed flood cells that fell outside any WPC risk area. For the ML: the same with its probabilities binned at the
official thresholds (and at 25%).
"""
import os

os.environ["ERO_UFVS_PATH"] = os.path.join("data", "processed", "ufvs_v2_masked.npz")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ero import config as C, grid, verify  # noqa: E402

K = ["init", "day", "iy", "ix"]
NAMES = ["none", "MRGL 5-15", "SLGT 15-40", "MDT 40-70", "HIGH 70+"]


def main():
    a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    b = pd.read_parquet(C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    df = pd.concat([a, b], ignore_index=True)
    df = df[df.wpc_cat >= 0].copy()
    df["p"] = verify.smooth_oof(df)
    df = verify._apply_ufvs_truth(df)
    lat, lon = grid.LATS[df.iy.values], grid.LONS[df.ix.values]
    df["fl"] = (lat < 30.75) & (lon > -83.5)
    df["ml_cat"] = np.searchsorted([0.05, 0.15, 0.40, 0.70], df.p.to_numpy(), side="right")
    for day in (1, 2, 3):
        print(f"\n===== Day {day}")
        for reg, sel in (("Florida peninsula", df.fl), ("rest of CONUS", ~df.fl)):
            g = df[(df.day == day) & sel]
            w = g.groupby("wpc_cat").agg(n=("label", "size"), obs=("label", "mean"))
            m = g.groupby("ml_cat").agg(n=("label", "size"), obs=("label", "mean"))
            ev = g.label == 1
            print(f"  {reg}: event rate {g.label.mean():.4f}; flood cells outside any WPC area "
                  f"{(g.wpc_cat[ev] == 0).mean():.0%}, outside any ML area (<5%) {(g.ml_cat[ev] == 0).mean():.0%}")
            print("     WPC: " + " | ".join(f"{NAMES[k]}: obs {r.obs:.2f} (n={int(r.n)})" for k, r in w.iterrows() if k > 0))
            print("     ML : " + " | ".join(f"{NAMES[k]}: obs {r.obs:.2f} (n={int(r.n)})" for k, r in m.iterrows() if k > 0))
            q25 = g[(g.p >= 0.25) & (g.p < 0.40)]
            print(f"     ML 25-40%: obs {q25.label.mean():.2f} (n={len(q25)}); "
                  f"area share of cells where ML >= 15% but WPC only MRGL or none: "
                  f"{((g.ml_cat >= 2) & (g.wpc_cat <= 1)).mean():.2%}, which flooded {g.label[(g.ml_cat >= 2) & (g.wpc_cat <= 1)].mean():.2f}")


if __name__ == "__main__":
    main()
