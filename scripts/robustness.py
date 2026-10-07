"""Stress-test the ML-vs-WPC Brier difference against UFVS: block bootstrap, per-period, and top-event removal."""
import numpy as np
import pandas as pd

from ero import verify
import sys
from pathlib import Path
from ero.model import OOF_PATH

df = pd.read_parquet(Path(sys.argv[1]) if len(sys.argv) > 1 else OOF_PATH)
df["prob_s"] = verify.smooth_oof(df)
df = df[(df.wpc_cat >= 0) & (df.valid >= verify.ERO_DEFS_CHANGED)]
df = verify._apply_ufvs_truth(df)
y = df.label.to_numpy().astype(float)

# WPC given its best calibration, fitted per lead day on the whole sample (generous to WPC)
recal = df.groupby(["day", "wpc_cat"]).label.transform("mean").to_numpy()
df["e_ml"] = (df.prob_s.to_numpy() - y) ** 2
df["e_wr"] = (recal - y) ** 2
df["e_wn"] = (verify.WPC_NOMINAL[df.wpc_cat.to_numpy()] - y) ** 2
daily = df.groupby(["day", "valid"]).agg(ml=("e_ml", "sum"), wr=("e_wr", "sum"), wn=("e_wn", "sum"),
                                         n=("e_ml", "size"), events=("label", "sum")).reset_index()
daily["date"] = pd.to_datetime(daily.valid.astype(str))


def diff(g, ref):
    return (g.ml.sum() - g[ref].sum()) / g.n.sum()


def block_ci(g, ref, block_days=14, n=2000, seed=0):
    """CI resampling whole 2-week blocks, so multi-day weather regimes stay together."""
    blocks = ((g.date - g.date.min()).dt.days // block_days).to_numpy()
    agg = g.assign(b=blocks).groupby("b").agg(ml=("ml", "sum"), r=(ref, "sum"), n=("n", "sum"))
    idx = np.random.default_rng(seed).integers(0, len(agg), (n, len(agg)))
    d = (agg.ml.to_numpy()[idx].sum(1) - agg.r.to_numpy()[idx].sum(1)) / agg.n.to_numpy()[idx].sum(1)
    return np.percentile(d, 2.5), np.percentile(d, 97.5), (d < 0).mean()


rows = []
for day, g in daily.groupby("day"):
    lo, hi, p = block_ci(g, "wr")
    rows.append(dict(day=day, test="all days, 14-day block bootstrap", BS_diff=diff(g, "wr"), lo=lo, hi=hi, P_ML_better=p))
    lo, hi, p = block_ci(g, "wr", block_days=30)
    rows.append(dict(day=day, test="all days, 30-day block bootstrap", BS_diff=diff(g, "wr"), lo=lo, hi=hi, P_ML_better=p))
    top = g.nlargest(10, "events").valid
    lo, hi, p = block_ci(g[~g.valid.isin(top)], "wr")
    rows.append(dict(day=day, test="minus 10 biggest event days", BS_diff=diff(g[~g.valid.isin(top)], "wr"), lo=lo, hi=hi,
                     P_ML_better=p))
print("ML minus WPC (best-case recalibrated) Brier; negative = ML better\n")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

# consistency: does ML win in each sub-period?
daily["period"] = daily.date.dt.year.astype(str) + "-" + np.where(daily.date.dt.month.isin([5, 6, 7, 8, 9]), "warm", "cool")
per = daily.groupby(["day", "period"]).apply(
    lambda g: pd.Series(dict(n_days=len(g), BS_diff_vs_recal=diff(g, "wr"), BS_diff_vs_nominal=diff(g, "wn"))),
    include_groups=False).reset_index()
print("\nBy period (negative = ML better)\n")
print(per.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
monthly = daily.assign(m=daily.date.dt.to_period("M")).groupby(["day", "m"]).apply(lambda g: diff(g, "wr") < 0,
                                                                                  include_groups=False)
print("\nShare of calendar months where ML beats WPC (best-case):")
print(monthly.groupby("day").agg(["mean", "size"]).rename(columns={"mean": "share_ML_wins", "size": "months"}).to_string())
