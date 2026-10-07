"""Ablation: v3 features/labels but trained on the operational era only (inits >= 2021-01-01), same forward split.
Answers whether the 2002-2019 reforecast years are what make v3 useful in the blend."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from ero import config as C
from ero.dataset3 import META
from ero.train3 import PARAMS, TEST_PATH, TRAIN_PATH, VALID_PATH

OUT = C.PROCESSED / "v3" / "v3_opsonly_pred.parquet"


def main():
    tr = ds.dataset(TRAIN_PATH).to_table(filter=ds.field("init") >= 20210101).to_pandas()
    va = pd.read_parquet(VALID_PATH)
    feats = [c for c in tr.columns if c not in META]
    print(f"ops-only v3: train {len(tr):,}, valid {len(va):,}", flush=True)
    dtr = lgb.Dataset(tr[feats].to_numpy(np.float32), tr.label.to_numpy(), weight=tr.weight.to_numpy())
    dva = lgb.Dataset(va[feats].to_numpy(np.float32), va.label.to_numpy(), weight=va.weight.to_numpy(), reference=dtr)
    bst = lgb.train(PARAMS, dtr, 5000, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
    X = np.vstack([tr[feats].to_numpy(np.float32), va[feats].to_numpy(np.float32)])
    y = np.concatenate([tr.label.to_numpy(), va.label.to_numpy()])
    w = np.concatenate([tr.weight.to_numpy(), va.weight.to_numpy()])
    final = lgb.train(PARAMS, lgb.Dataset(X, y, weight=w), int(bst.best_iteration * 1.05))
    te = pd.read_parquet(TEST_PATH)
    out = te[["label", "wpc_cat", "init", "valid", "day", "iy", "ix"]].copy()
    out["prob"] = final.predict(te[feats].to_numpy(np.float32))
    out.to_parquet(OUT)
    print(f"best iter {bst.best_iteration}; -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
