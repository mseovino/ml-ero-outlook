"""LightGBM training with date-blocked cross-validation (out-of-fold predictions feed verification)."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import config as C
from .dataset import DATASET_PATH, META, feature_columns

MODEL_PATH = C.MODELS / "ero_lgbm.txt"
FEATURES_PATH = C.MODELS / "features.json"
OOF_PATH = C.PROCESSED / "oof.parquet"

PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=500,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5.0,
    verbose=-1,
)
NEG_KEEP = 0.25  # fraction of non-event rows kept for fitting (reweighted by 1/NEG_KEEP)
BLOCK_DAYS = 14  # CV groups are contiguous 2-week blocks of init dates, so neighbouring days don't leak


def _sample(idx, y, rng):
    keep = (y[idx] == 1) | (rng.random(len(idx)) < NEG_KEEP)
    idx = idx[keep]
    w = np.where(y[idx] == 1, 1.0, 1.0 / NEG_KEEP)
    return idx, w


def _fit(X, y, tr, es, rng, rounds=5000):
    tr, wtr = _sample(tr, y, rng)
    es, wes = _sample(es, y, rng)
    dtr = lgb.Dataset(X[tr], y[tr], weight=wtr, free_raw_data=True)
    des = lgb.Dataset(X[es], y[es], weight=wes, reference=dtr)
    return lgb.train(PARAMS, dtr, rounds, valid_sets=[des],
                     callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])


def train(n_folds=5, seed=0):
    df = pd.read_parquet(DATASET_PATH)
    feats = feature_columns(df)
    X = df[feats].to_numpy(np.float32)
    y = df["label"].to_numpy(np.int8)
    init = pd.to_datetime(df["init"].astype(str))
    groups = ((init - init.min()).dt.days // BLOCK_DAYS).to_numpy()
    rng = np.random.default_rng(seed)
    print(f"{len(df):,} rows, {len(feats)} features, event rate {y.mean():.4f}, {groups.max() + 1} blocks")

    oof = np.zeros(len(df), np.float32)
    best = []
    for k, (tr, te) in enumerate(GroupKFold(n_folds).split(X, y, groups)):
        ug = np.unique(groups[tr])
        es_groups = rng.choice(ug, size=max(1, len(ug) // 8), replace=False)
        in_es = np.isin(groups[tr], es_groups)
        bst = _fit(X, y, tr[~in_es], tr[in_es], rng)
        oof[te] = bst.predict(X[te], num_iteration=bst.best_iteration)
        best.append(bst.best_iteration)
        print(f"fold {k + 1}/{n_folds}: best_iter={bst.best_iteration}", flush=True)

    out = df[META].copy()
    out["prob"] = oof
    out.to_parquet(OOF_PATH)

    # final model on everything, with the CV-chosen number of rounds
    n_rounds = int(np.median(best) * 1.1)
    idx, w = _sample(np.arange(len(df)), y, rng)
    bst = lgb.train(PARAMS, lgb.Dataset(X[idx], y[idx], weight=w), n_rounds)
    bst.save_model(MODEL_PATH)
    FEATURES_PATH.write_text(json.dumps(feats, indent=1))
    imp = pd.Series(bst.feature_importance("gain"), index=feats).sort_values(ascending=False)
    imp.to_csv(C.OUTPUT / "feature_importance.csv", header=["gain"])
    print("top features:\n" + (imp.head(15) / imp.sum()).round(3).to_string())
    print(f"saved {MODEL_PATH} ({n_rounds} rounds), OOF -> {OOF_PATH}")


def load():
    return lgb.Booster(model_file=str(MODEL_PATH)), json.loads(FEATURES_PATH.read_text())
