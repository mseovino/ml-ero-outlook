"""VALIDATION.md section 104, Stage 1: base v3 forward retest of the region map and the pre-2007 report labels.
Everything is written under data/processed/s104/; nothing under models/ is touched. Each step runs in its own
process because the switches are read at import (ERO_REGION_MAP, ERO_SE_TZ_FALLBACK) and pool workers are spawned.
    python -m scripts.s104_base labels            -> scale (csu) + the four label sets b0..b3
    python -m scripts.s104_base queue B0:0 B1:0   -> tables (if missing), train, predict, one candidate:seed at a time
Scores: scripts/s104_score.py.
"""
import datetime as dt
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ero import config as C

D = dt.date
FIT_START, FIT_END = D(2002, 7, 1), D(2024, 5, 31)
TRAIN_END, VALID_START = D(2023, 5, 31), D(2023, 6, 1)
TEST_END = D(2025, 12, 31)
S = C.PROCESSED / "s104"
CSU = {"ERO_REGION_MAP": "csu"}
TZ = {"ERO_SE_TZ_FALLBACK": "1"}
LABSETS = {"b0": {}, "b0c": {}, "b1": CSU, "b2": TZ, "b3": {**CSU, **TZ}, "b5": TZ}
DEPLOYED_SCALE = {"b0", "b2"}  # models/labels3_scale.json (fitted on the pre-fix UFVS file, 104.8); the rest are refitted
CANDS = {"B0": ("b0", None), "B0c": ("b0c", None), "B1": ("b1", None), "B2": ("b2", None), "B3": ("b3", None),
         "B4": ("b3", 20050101), "B5": ("b5", None)}


def scale_path(lab):
    if lab in DEPLOYED_SCALE:
        return C.MODELS / "labels3_scale.json"
    return S / ("scale_csu.json" if "ERO_REGION_MAP" in LABSETS[lab] else "scale_refit.json")
TEST_TABLE = C.PROCESSED / "v3" / "test.parquet"


def env_for(lab):
    e = dict(os.environ)
    for k in ("ERO_REGION_MAP", "ERO_SE_TZ_FALLBACK", "ERO_V3_TAG", "ERO_ARI_PATH", "ERO_LABELS3_REPORT_ONLY",
              "ERO_PWAT_VALID_MONTH", "ERO_FC_ANTE", "ERO_LEAD_DAYS", "ERO_TRUTH"):
        e.pop(k, None)
    e.update(LABSETS[lab])
    # 84: the reused 2025 test table (10/07) holds the hours <= 84 pseudo-elevation; train / valid must match it
    e.update(ERO_SE_LOCAL="1", ERO_ELEV_MAX_FH="84", ERO_LABELS3_PATH=str(S / f"labels_{lab}.npz"),
             ERO_CLIM3_PATH=str(C.MODELS / "pwat_clim3_forward.npz"), PYTHONPATH=str(C.ROOT))
    for k in ("ERO_UFVS_PATH", "CAL3_START", "CAL3_END", "CAL3_OUT"):
        e.pop(k, None)
    if lab not in DEPLOYED_SCALE:
        e["CAL3_OUT"] = str(scale_path(lab))
    return e


def sub(lab, *args):
    print(f"[{dt.datetime.now():%H:%M:%S}] {lab}: {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, "-m", *args], cwd=C.ROOT, env=env_for(lab))
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {lab} {' '.join(args)}")


def done(path):
    return (path.parent / (path.name + ".done")).exists()


def mark(path):
    (path.parent / (path.name + ".done")).write_text(dt.datetime.now().isoformat())


# ---- steps (run inside the candidate's environment) ----
def step_labels(lab):
    from ero import grid, labels3
    want_csu = "ERO_REGION_MAP" in LABSETS[lab]
    assert (grid.REGION_MAP == "csu") == want_csu, "region switch not in effect"
    scale = json.loads(scale_path(lab).read_text())
    print(f"  {lab}: region map {'csu' if want_csu else 'deployed'}, scale file {scale_path(lab).name} {scale}", flush=True)
    labels3.build(FIT_START, TEST_END, scale)
    mark(labels3.LABELS3_PATH)


def step_tables(lab, seed):
    from ero import dataset3, grid
    assert (grid.REGION_MAP == "csu") == ("ERO_REGION_MAP" in LABSETS[lab])
    d = S / f"{lab}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    clim = dataset3.load_clim3()
    n_tr = dataset3.build(FIT_START, TRAIN_END, d / "train.parquet", clim, neg_keep=0.2, seed=seed)
    n_va = dataset3.build(VALID_START, FIT_END, d / "valid.parquet", clim, neg_keep=0.2, seed=seed)
    (d / "rows.json").write_text(json.dumps({"train": n_tr, "valid": n_va}))
    mark(d / "train.parquet")


def _xyw(path, feats=None, min_init=None):
    from ero.dataset3 import META
    df = pd.read_parquet(path)
    if min_init:
        df = df[df.init >= min_init]
    feats = feats or [c for c in df.columns if c not in META]
    return feats, df[feats].to_numpy(np.float32), df.label.to_numpy(np.int8), df.weight.to_numpy(np.float32)


def step_train(cand, seed):
    """ero.train3.train + predict_test with own paths, an optional seed and an optional first training init."""
    import lightgbm as lgb
    from ero import grid, train3
    lab, min_init = CANDS[cand]
    assert (grid.REGION_MAP == "csu") == ("ERO_REGION_MAP" in LABSETS[lab])
    d, out = S / f"{lab}_s{seed}", S / f"{cand}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    params = dict(train3.PARAMS)
    if seed:
        params["seed"] = seed  # seed 0 = PARAMS exactly as deployed (LightGBM default seeds)
    feats, Xtr, ytr, wtr = _xyw(d / "train.parquet", min_init=min_init)
    _, Xva, yva, wva = _xyw(d / "valid.parquet", feats)
    print(f"  {cand} seed {seed}: train {len(ytr):,} rows ({ytr.mean():.4f} events), valid {len(yva):,}, "
          f"{len(feats)} features, params {params}", flush=True)
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, weight=wva, reference=dtr)
    bst = lgb.train(params, dtr, 5000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(250)])
    best = bst.best_iteration
    print(f"  best iteration {best}; refitting on train+valid", flush=True)
    del dtr, dva, bst
    X = np.vstack([Xtr, Xva])
    y = np.concatenate([ytr, yva])
    w = np.concatenate([wtr, wva])
    n_tr, n_va, ev = len(ytr), len(yva), float(ytr.mean())
    del Xtr, Xva
    final = lgb.train(params, lgb.Dataset(X, y, weight=w), int(best * 1.05))
    del X
    final.save_model(out / "model.txt")
    df = pd.read_parquet(TEST_TABLE)
    df["region_id"] = grid.REGION_ID[df.iy.values, df.ix.values]
    pred = df[["init", "valid", "day", "iy", "ix"]].copy()
    pred["prob"] = final.predict(df[feats].to_numpy(np.float32))
    pred.to_parquet(out / "pred.parquet")
    imp = pd.Series(final.feature_importance("gain"), index=feats)
    (out / "meta.json").write_text(json.dumps(dict(
        cand=cand, seed=seed, labset=lab, min_init=min_init, best_iter=int(best), trees=int(best * 1.05),
        train_rows=n_tr, valid_rows=n_va, train_event_rate=ev, features=feats, region_map=grid.REGION_MAP or "deployed",
        region_id_gain_share=float(imp["region_id"] / imp.sum()), pred_mean=float(pred.prob.mean())), indent=1))
    mark(out / "pred.parquet")
    print(f"  {cand} seed {seed}: {len(pred):,} test predictions, mean {pred.prob.mean():.4f}", flush=True)


# ---- orchestration ----
def run_labels():
    S.mkdir(parents=True, exist_ok=True)
    for lab in ("b0c", "b1"):
        if not scale_path(lab).exists():
            sub(lab, "scripts.calibrate3")
    for lab in LABSETS:
        if not done(S / f"labels_{lab}.npz"):
            sub(lab, "scripts.s104_base", "_labels", lab)


def run_queue(items):
    for it in items:
        cand, seed = it.split(":")
        seed = int(seed)
        lab = CANDS[cand][0]
        t0 = time.time()
        if not done(S / f"labels_{lab}.npz"):
            raise SystemExit(f"labels for {lab} missing: run 'labels' first")
        if not done(S / f"{lab}_s{seed}" / "train.parquet"):
            sub(lab, "scripts.s104_base", "_tables", lab, str(seed))
        if not done(S / f"{cand}_s{seed}" / "pred.parquet"):
            sub(lab, "scripts.s104_base", "_train", cand, str(seed))
        print(f"[{dt.datetime.now():%H:%M:%S}] == {it} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("== S104 QUEUE DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "labels":
        run_labels()
    elif a[0] == "queue":
        run_queue(a[1:])
    elif a[0] == "_labels":
        step_labels(a[1])
    elif a[0] == "_tables":
        step_tables(a[1], int(a[2]))
    elif a[0] == "_train":
        step_train(a[1], int(a[2]))
    else:
        raise SystemExit(__doc__)
