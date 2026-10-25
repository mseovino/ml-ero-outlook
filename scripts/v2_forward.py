"""Baseline for the v3 comparison: the v2 model (31-member GEFS features, MRMS labels, 2021-2025) retrained
forward-in-time with the same split as v3: train on inits < 2023-06-01, early-stop on 2023-06-01 .. 2024-05-31,
refit on both, predict 2025.

Caveat: v2 MRMS label thresholds were calibrated to UFVS using Jun 2024 - Dec 2025 (overlaps the 2025 test).
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from ero import config as C
from ero.dataset import DATASET_PATH, META

import os
TAG = os.environ.get("ERO_V2FWD_TAG", "")
OUT = C.PROCESSED / "v3" / f"v2_forward{TAG}_pred.parquet"
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)
NEG_KEEP = 0.2
SEED = int(os.environ.get("ERO_SEED", "0"))
PARAMS.update(seed=SEED, bagging_seed=SEED + 3, feature_fraction_seed=SEED + 7)


def load(flt, sample):
    t = ds.dataset(DATASET_PATH).to_table(filter=flt).to_pandas()
    if sample:
        rng = np.random.default_rng(SEED)
        keep = (t.label == 1) | (rng.random(len(t)) < NEG_KEEP)
        t = t[keep]
        w = np.where(t.label == 1, 1.0, 1 / NEG_KEEP).astype(np.float32)
    else:
        w = np.ones(len(t), np.float32)
    return t, w


def main():
    f = ds.field("init")
    tr, wtr = load(f < 20230601, True)
    va, wva = load((f >= 20230601) & (f <= 20240531), True)
    drop = set(filter(None, os.environ.get("ERO_V2_DROP", "").split(",")))  # section 57 C3, e.g. lat,lon
    feats = [c for c in tr.columns if c not in META and c not in drop]
    print(f"v2 forward: train {len(tr):,}, valid {len(va):,}, {len(feats)} features", flush=True)
    dtr = lgb.Dataset(tr[feats].to_numpy(np.float32), tr.label.to_numpy(), weight=wtr)
    dva = lgb.Dataset(va[feats].to_numpy(np.float32), va.label.to_numpy(), weight=wva, reference=dtr)
    bst = lgb.train(PARAMS, dtr, 5000, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False),
                                                                    lgb.log_evaluation(500)])
    best = bst.best_iteration
    X = np.vstack([tr[feats].to_numpy(np.float32), va[feats].to_numpy(np.float32)])
    y = np.concatenate([tr.label.to_numpy(), va.label.to_numpy()])
    w = np.concatenate([wtr, wva])
    del tr, va
    final = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), int(best * 1.05))
    final.save_model(C.MODELS / f"ero_v2_forward{TAG}.txt")
    (C.MODELS / f"features_v2_forward{TAG}.json").write_text(json.dumps(feats))
    te, _ = load((f >= 20250101) & (f <= 20251231), False)
    out = te[["label", "wpc_cat", "init", "valid", "day", "iy", "ix"]].copy()
    out["prob"] = final.predict(te[feats].to_numpy(np.float32))
    out.to_parquet(OUT)
    print(f"best iter {best}; predictions {len(out):,} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
