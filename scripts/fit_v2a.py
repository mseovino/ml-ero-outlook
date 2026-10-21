"""v2.0 Stage A (VALIDATION.md section 25): long-history hi-res Day 1 model from the HRRR time-lagged set.

1. Features per land cell and valid day D (12Z D .. 12Z D+1) from data/processed/hrrr/hrrr_d1_<D>.npz + antecedent
   Stage IV + month + location -> data/processed/v2a_table.parquet (all days 2021-09-16 .. 2026-10-10).
2. LightGBM on valid days 2021-09-16 .. 2025-06-30 (labels_2024cal_masked); rounds chosen by early stopping on
   2025-01..2025-06, then refit on the full training span with that many rounds.
3. Forward predictions for every day from 2025-07-01 -> data/processed/v2a/p_<D>.npz ("p", 0.5-deg grid).
Never sees any day after 2025-06-30 in training.
    python -m scripts.fit_v2a
"""
import datetime as dt
import glob
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, features3, grid

TAG = os.environ.get("V2A_TAG", "")  # "" = 3 runs (18Z D-1, 00Z, 06Z); "2run" = 18Z D-1 + 00Z only (section 26)
# "u16" = 06Z + 12Z (section 49, 16Z Day 1 update), HRRR files in data/processed/hrrr_u16
HOURS = {"2run": ("18", "00"), "u16": ("06", "12")}.get(TAG, ("18", "00", "06"))
HRRR_DIR = C.PROCESSED / ("hrrr_u16" if TAG == "u16" else "hrrr")
SFX = f"_{TAG}" if TAG else ""
TABLE = C.PROCESSED / f"v2a_table{SFX}.parquet"
PRED = C.PROCESSED / f"v2a{SFX}"
PRED.mkdir(parents=True, exist_ok=True)
TRAIN_END, ES_START = 20250630, 20250101
L = grid.land_mask()
IY, IX = np.nonzero(L)
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1)


def hrrr_feats(d, hours=None, hrrr_dir=None):
    """HRRR feature grids for valid day d from the chosen runs (by init hour)."""
    hours = hours or HOURS
    z = np.load((hrrr_dir or HRRR_DIR) / f"hrrr_d1_{d:%Y%m%d}.npz")
    runs = sorted({k[:10] for k in z.files if k.endswith("_mean") and k[8:10] in hours})
    tot, pk1, pk1m, pk3, n1 = [], [], [], [], []
    for r in runs:
        m = np.nan_to_num(z[r + "_mean"].astype(np.float32))
        x = np.nan_to_num(z[r + "_max"].astype(np.float32))
        tot.append(m.sum(0))
        pk1.append(x.max(0))
        pk1m.append(m.max(0))
        c = np.cumsum(np.concatenate([np.zeros((1,) + m.shape[1:], np.float32), m]), 0)
        pk3.append((c[3:] - c[:-3]).max(0))
        n1.append((x > 25.4).sum(0).astype(np.float32))
    tot, pk1, pk1m, pk3, n1 = (np.stack(a) for a in (tot, pk1, pk1m, pk3, n1))
    F = {"tot_mean": tot.mean(0), "tot_min": tot.min(0), "tot_max": tot.max(0),
         "pk1_mean": pk1.mean(0), "pk1_max": pk1.max(0), "pk1m_mean": pk1m.mean(0),
         "pk3_mean": pk3.mean(0), "pk3_max": pk3.max(0), "n1in_max": n1.max(0),
         "agree_1in": (tot > 25.4).mean(0), "agree_2in": (tot > 50.8).mean(0), "agree_pk1": (pk1 > 25.4).mean(0)}
    F["tot_mean_n5"] = ndi.maximum_filter(F["tot_mean"], 5, mode="nearest")
    F["pk1_max_n5"] = ndi.maximum_filter(F["pk1_max"], 5, mode="nearest")
    F["pk3_max_n5"] = ndi.maximum_filter(F["pk3_max"], 5, mode="nearest")
    return F


def day_features(d, hours=None, hrrr_dir=None):
    F = hrrr_feats(d, hours, hrrr_dir)
    a = features3.antecedent_stage4(d)
    for k in ("st4_q24_mean", "st4_q72_mean", "st4_q72_mean_max5"):
        F[k] = a[k].astype(np.float32)
    rows = {k: v[IY, IX].astype(np.float32) for k, v in F.items()}
    rows["month_sin"] = np.full(len(IY), np.sin(2 * np.pi * d.month / 12), np.float32)
    rows["month_cos"] = np.full(len(IY), np.cos(2 * np.pi * d.month / 12), np.float32)
    rows["lat"], rows["lon"] = grid.LAT2D[IY, IX].astype(np.float32), grid.LON2D[IY, IX].astype(np.float32)
    rows["valid"] = np.full(len(IY), int(f"{d:%Y%m%d}"), np.int32)
    rows["iy"], rows["ix"] = IY.astype(np.int16), IX.astype(np.int16)
    return pd.DataFrame(rows)


def build_table():
    days = sorted(dt.datetime.strptime(f[-12:-4], "%Y%m%d").date()
                  for f in glob.glob(str(C.PROCESSED / "hrrr" / "hrrr_d1_*.npz")))
    parts = []
    for k, d in enumerate(days):
        parts.append(day_features(d))
        if k % 200 == 0:
            print(f"  features {k}/{len(days)}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(TABLE)
    return df


def table_from_base():
    """2-run (or u16) table: the 3-run table's non-HRRR columns with HRRR columns recomputed from the chosen runs.
    u16: only days that have the 06Z + 12Z file are kept."""
    df = pd.read_parquet(C.PROCESSED / "v2a_table.parquet")
    if TAG == "u16":
        have = {int(f.stem[-8:]) for f in HRRR_DIR.glob("hrrr_d1_*.npz")}
        df = df[df.valid.isin(have)].reset_index(drop=True)
    arrs = None
    for k, (v, idx) in enumerate(df.groupby("valid").indices.items()):
        F = hrrr_feats(dt.datetime.strptime(str(v), "%Y%m%d").date())
        if arrs is None:
            arrs = {c: df[c].to_numpy(np.float32, copy=True) for c in F}
        iy, ix = df.iy.values[idx], df.ix.values[idx]
        for c in F:
            arrs[c][idx] = F[c][iy, ix]
        if k % 200 == 0:
            print(f"  2-run features {k}", flush=True)
    for c, a in arrs.items():
        df[c] = a
    df.to_parquet(TABLE)
    return df


def main():
    if TABLE.exists():
        df = pd.read_parquet(TABLE)
    else:
        df = table_from_base() if TAG in ("2run", "u16") else build_table()
    feats = [c for c in df.columns if c not in ("valid", "iy", "ix")]
    z = np.load(C.PROCESSED / "labels_2024cal_masked.npz")
    lab = dict(zip(z["dates"].tolist(), z["labels"]))
    tr = df[(df.valid <= TRAIN_END) & df.valid.isin(list(lab))].copy()
    y = np.empty(len(tr), np.int8)
    for v, idx in tr.groupby("valid").indices.items():
        y[idx] = lab[v][tr.iy.values[idx], tr.ix.values[idx]]
    tr["y"] = y
    print(f"Stage A training rows {len(tr)} on {tr.valid.nunique()} days, positive rate {tr.y.mean():.4f}", flush=True)
    es = tr.valid >= ES_START
    m = lgb.train(PARAMS, lgb.Dataset(tr.loc[~es, feats], tr.y[~es]), 4000,
                  valid_sets=[lgb.Dataset(tr.loc[es, feats], tr.y[es])],
                  callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])
    n = m.best_iteration
    print(f"early stopping: {n} rounds", flush=True)
    m = lgb.train(PARAMS, lgb.Dataset(tr[feats], tr.y), n)
    m.save_model(str(C.MODELS / f"v2a_hrrr_lgbm{SFX}.txt"))
    imp = sorted(zip(m.feature_importance("gain"), feats), reverse=True)
    print("top features (gain):", [f for _, f in imp[:10]], flush=True)
    fw = df[df.valid > TRAIN_END]
    p = m.predict(fw[feats])
    for v, idx in fw.groupby("valid").indices.items():
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[fw.iy.values[idx], fw.ix.values[idx]] = p[idx]
        np.savez_compressed(PRED / f"p_{v}.npz", p=g)
    print(f"forward predictions: {fw.valid.nunique()} days (> {TRAIN_END})", flush=True)
    print("== STAGE A DONE", flush=True)


if __name__ == "__main__":
    main()
