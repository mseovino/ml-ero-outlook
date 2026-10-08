"""Forward-in-time v3 experiment: train on the past, early-stop on the following year, test on a later year.

Periods (config below) are chosen so the test year never touches training, early stopping, label calibration,
the PWAT climatology or the Stage IV ARI climatology.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .dataset3 import META

import os
TAG = os.environ.get("ERO_V3_TAG", "")
EXP = C.PROCESSED / f"v3{TAG}"
EXP.mkdir(parents=True, exist_ok=True)
TRAIN_PATH, VALID_PATH, TEST_PATH = EXP / "train.parquet", EXP / "valid.parquet", EXP / "test.parquet"
MODEL_PATH = C.MODELS / f"ero_v3_forward{TAG}.txt"
FEATS_PATH = C.MODELS / f"features_v3{TAG}.json"
PRED_PATH = EXP / "test_pred.parquet"

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)


def _xyw(path, feats=None):
    df = pd.read_parquet(path)
    feats = feats or [c for c in df.columns if c not in META]
    return df, feats, df[feats].to_numpy(np.float32), df.label.to_numpy(np.int8), df.weight.to_numpy(np.float32)


def train(drop=()):
    tr, feats, Xtr, ytr, wtr = _xyw(TRAIN_PATH)
    feats = [f for f in feats if f not in drop]
    Xtr = tr[feats].to_numpy(np.float32)
    del tr
    va, _, Xva, yva, wva = _xyw(VALID_PATH, feats)
    print(f"train {len(ytr):,} rows ({ytr.mean():.4f} events), valid {len(yva):,}, {len(feats)} features", flush=True)
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, weight=wva, reference=dtr)
    bst = lgb.train(PARAMS, dtr, 5000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(250)])
    best = bst.best_iteration
    print(f"best iteration {best}; refitting on train+valid", flush=True)
    X = np.vstack([Xtr, Xva])
    y = np.concatenate([ytr, yva])
    w = np.concatenate([wtr, wva])
    del Xtr, Xva
    final = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), int(best * 1.05))
    final.save_model(MODEL_PATH)
    FEATS_PATH.write_text(json.dumps(feats, indent=1))
    imp = pd.Series(final.feature_importance("gain"), index=feats).sort_values(ascending=False)
    imp.to_csv(C.OUTPUT / "feature_importance_v3.csv", header=["gain"])
    print((imp.head(20) / imp.sum()).round(3).to_string(), flush=True)
    return final, feats


def predict_test():
    bst = lgb.Booster(model_file=str(MODEL_PATH))
    feats = json.loads(FEATS_PATH.read_text())
    df = pd.read_parquet(TEST_PATH)
    out = df[["label", "wpc_cat", "init", "valid", "day", "iy", "ix"]].copy()
    out["prob"] = bst.predict(df[feats].to_numpy(np.float32))
    out.to_parquet(PRED_PATH)
    print(f"test predictions: {len(out):,} rows -> {PRED_PATH}", flush=True)
