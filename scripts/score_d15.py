"""Days 1-5 model vs WPC (2025 forward test, full UFVS), with v1.0 (Days 1-3 model) on the same days for Days 1-3."""
import numpy as np
import pandas as pd

from ero import config as C, verify


def scored(path):
    df = pd.read_parquet(path)
    df["prob_s"] = verify.smooth_oof(df)
    df = df[df.wpc_cat >= 0]
    df = verify._apply_ufvs_truth(df)
    df["clim"] = verify._climatology(df)
    df["recal"] = df.groupby(["day", "wpc_cat"]).label.transform("mean")
    y = df.label.astype(float)
    df["e_ml"], df["e_w"], df["e_c"] = (df.prob_s - y) ** 2, (df.recal - y) ** 2, (df.clim - y) ** 2
    return df.groupby(["day", "valid"])[["e_ml", "e_w", "e_c"]].sum()


rng = np.random.default_rng(0)
new = scored(C.PROCESSED / "v3_d15" / "blend_pred.parquet")
old = scored(C.PROCESSED / "v3" / "blend_clean_pred.parquet")
for day in range(1, 6):
    a = new.loc[day]
    if day <= 3:
        a = a.join(old.loc[day][["e_ml"]].rename(columns={"e_ml": "e_v1"}), how="inner")
    days = a.index.to_numpy()
    blocks = [days[i:i + 14] for i in range(0, len(days), 14)]
    s = lambda t, c: 1 - t[c].sum() / t.e_c.sum()
    wins_w = wins_v1 = 0
    for _ in range(1000):
        b = a.loc[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])]
        wins_w += s(b, "e_ml") > s(b, "e_w")
        if day <= 3:
            wins_v1 += s(b, "e_ml") > s(b, "e_v1")
    line = f"Day {day}: days {len(a)}  BSS new {s(a, 'e_ml'):.3f}  WPC(best) {s(a, 'e_w'):.3f}  P(new>WPC) {wins_w / 10:.1f}%"
    if day <= 3:
        line += f"  | v1.0 {s(a, 'e_v1'):.3f}  P(new>v1.0) {wins_v1 / 10:.1f}%"
    print(line, flush=True)
