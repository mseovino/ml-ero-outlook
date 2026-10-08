"""Re-score the 2025 forward test and the 2026 holdout under three versions of the UFVS truth.

old  = original rasterization (ST4 > FFG including its gap bands; point layers were silently skipped)
ffg  = ST4 > FFG only (what WPC's ERO verification images print)
all  = full UFVS: ST4 > FFG + ST4 > 5-yr ARI + flood/flash-flood LSRs + USGS
"""
import os
import sys

import numpy as np
import pandas as pd

from ero import config as C
from scripts.report_data import SETS

truth = sys.argv[1]
os.environ["ERO_UFVS_PATH"] = str(C.PROCESSED / {"old": "ufvs.npz", "ffg": "ufvs_ffg.npz", "all": "ufvs_v2.npz", "ffg_m": "ufvs_ffg_masked.npz", "all_m": "ufvs_v2_masked.npz"}[truth])
from ero import verify  # noqa: E402  (reads the env var at import)

rng = np.random.default_rng(0)
for period, path in SETS.items():
    df = pd.read_parquet(path)
    df["prob_s"] = verify.smooth_oof(df)
    df = df[df.wpc_cat >= 0]
    df = verify._apply_ufvs_truth(df)
    df["clim"] = verify._climatology(df)
    df["recal"] = df.groupby(["day", "wpc_cat"]).label.transform("mean")
    y = df.label.astype(float)
    df["e_ml"], df["e_w"], df["e_c"] = (df.prob_s - y) ** 2, (df.recal - y) ** 2, (df.clim - y) ** 2
    for day, g in df.groupby("day"):
        per = g.groupby("valid")[["e_ml", "e_w", "e_c"]].sum()
        bss = lambda t: (1 - t.e_ml.sum() / t.e_c.sum(), 1 - t.e_w.sum() / t.e_c.sum())
        ml, w = bss(per)
        # 14-day block bootstrap of the BSS difference
        days = per.index.to_numpy()
        blocks = [days[i:i + 14] for i in range(0, len(days), 14)]
        wins = 0
        for _ in range(1000):
            pick = per.loc[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])]
            a, b = bss(pick)
            wins += a > b
        print(f"{truth:3s} {period} Day {day}: obs freq {g.label.mean():.4f}  BSS ML {ml:.3f}  WPC(best) {w:.3f}  "
              f"diff {ml - w:+.3f}  P(ML>WPC) {wins / 1000:.1%}  days {len(per)}", flush=True)
