"""Section 64: out-of-fold GEFS-only probabilities for Days 4-5 (VALIDATION.md section 64).

Same design as ero.model.train (PARAMS, NEG_KEEP, 14-day init blocks, 5-fold GroupKFold, seed 0), fitted on the
Days 4-5 rows of dataset_d15m.parquet only. No final model is saved; only the OOF predictions.

    python -m scripts.oof45_64
"""
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.model_selection import GroupKFold

from ero import config as C
from ero.dataset import META
from ero.model import BLOCK_DAYS, _fit

SRC = C.PROCESSED / "dataset_d15m.parquet"
OUT = C.PROCESSED / "oof45_s64.parquet"


def main(n_folds=5, seed=0):
    t0 = time.time()
    df = ds.dataset(SRC).to_table(filter=ds.field("day").isin([4, 5])).to_pandas()
    feats = [c for c in df.columns if c not in META]
    X = df[feats].to_numpy(np.float32)
    y = df["label"].to_numpy(np.int8)
    init = pd.to_datetime(df["init"].astype(str))
    groups = ((init - init.min()).dt.days // BLOCK_DAYS).to_numpy()
    rng = np.random.default_rng(seed)
    print(f"{len(df):,} rows, {len(feats)} features, event rate {y.mean():.4f}, {groups.max() + 1} blocks "
          f"({time.time() - t0:.0f}s)", flush=True)
    oof = np.zeros(len(df), np.float32)
    for k, (tr, te) in enumerate(GroupKFold(n_folds).split(X, y, groups)):
        ug = np.unique(groups[tr])
        es_groups = rng.choice(ug, size=max(1, len(ug) // 8), replace=False)
        in_es = np.isin(groups[tr], es_groups)
        bst = _fit(X, y, tr[~in_es], tr[in_es], rng)
        oof[te] = bst.predict(X[te], num_iteration=bst.best_iteration)
        print(f"fold {k + 1}/{n_folds}: best_iter={bst.best_iteration} ({time.time() - t0:.0f}s)", flush=True)
    out = df[META].copy()
    out["prob"] = oof
    out.to_parquet(OUT)
    print(f"saved {OUT} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
