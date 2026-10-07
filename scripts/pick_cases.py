"""Pick 2026 Moderate-risk case days: ML better, WPC better, both good. Scores each (day, lead) against UFVS.

A day is a Moderate case if WPC issued MDT+, the ML had MDT+ (>=40%), or it verified like a Moderate (PP >= 40%).
Per-day skill: BSS vs the smoothed monthly climatology, with WPC's categories at their 2026 best-case probabilities.
"""
import numpy as np
import pandas as pd

from ero import verify
from scripts.report_data import THR, practically_perfect

df = pd.read_parquet("output/sealed_2026/blend_pred_2026.parquet")
df["prob_s"] = verify.smooth_oof(df)
df = df[df.wpc_cat >= 0]
df = verify._apply_ufvs_truth(df)
df["clim"] = verify._climatology(df)
df["recal"] = df.groupby(["day", "wpc_cat"]).label.transform("mean")
df["ml_cat"] = np.searchsorted(THR, df.prob_s.to_numpy(), side="right")
y = df.label.astype(float)
df["e_ml"], df["e_w"], df["e_c"] = (df.prob_s - y) ** 2, (df.recal - y) ** 2, (df.clim - y) ** 2
per = df.groupby(["valid", "day"]).agg(e_ml=("e_ml", "sum"), e_w=("e_w", "sum"), e_c=("e_c", "sum"), obs=("label", "mean"),
                                       wmax=("wpc_cat", "max"), mlmax=("ml_cat", "max")).reset_index()
pp = practically_perfect()
per["pp"] = per.valid.map(pp)
per["bss_ml"] = 1 - per.e_ml / per.e_c
per["bss_wpc"] = 1 - per.e_w / per.e_c
per["diff"] = per.bss_ml - per.bss_wpc
mdt = per[(per.wmax >= 3) | (per.mlmax >= 3) | (per.pp >= 0.4)]
mdt = mdt[mdt.obs > 0.01]  # some real flooding, so the comparison means something
cols = ["valid", "day", "obs", "pp", "wmax", "mlmax", "bss_ml", "bss_wpc", "diff"]
pd.set_option("display.width", 200)
print(f"{len(mdt)} Moderate-case (day, lead) pairs\n")
print("ML better:\n", mdt.sort_values("diff", ascending=False)[cols].head(8).round(3).to_string(index=False))
print("\nWPC better:\n", mdt.sort_values("diff")[cols].head(8).round(3).to_string(index=False))
both = mdt[(mdt.bss_ml > 0.3) & (mdt.bss_wpc > 0.3)].assign(m=lambda t: t[["bss_ml", "bss_wpc"]].min(1))
print("\nBoth good:\n", both.sort_values("m", ascending=False)[cols].head(8).round(3).to_string(index=False))
