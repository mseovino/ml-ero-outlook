"""VALIDATION.md section 108: West label-scale refit, v3 forward test on 2026. Writes only under data/processed/s108/.
    python -m scripts.s108_base labels               -> scale_w.json + label set w (b0, b0c reused from s104)
    python -m scripts.s108_base test                 -> the shared 2026 test table
    python -m scripts.s108_base queue B0:0 W:0 ...   -> tables (if missing), train, predict, one candidate:seed at a time
Scores: scripts/s108_score.py.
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
from scripts.s104_base import _xyw, done, mark

D = dt.date
FIT_START, TRAIN_END, VALID_START, FIT_END = D(2002, 7, 1), D(2024, 5, 31), D(2024, 6, 1), D(2025, 12, 31)
TEST_START, TEST_END = D(2026, 1, 1), D(2026, 10, 4)
S = C.PROCESSED / "s108"
S104 = C.PROCESSED / "s104"
WEST = ("PCST", "ROCK", "SW")
LABELS = {"b0": S104 / "labels_b0.npz", "b0c": S104 / "labels_b0c.npz", "w": S / "labels_w.npz",
          "test0": S / "labels_test_zero.npz"}  # test0: all-zero placeholder so every 2026 test row is kept (labels unused)
CANDS = {"B0": "b0", "W": "w", "B0c": "b0c"}
TEST_TABLE = S / "test.parquet"


def scale_w():
    dep = json.loads((C.MODELS / "labels3_scale.json").read_text())
    ref = json.loads((S104 / "scale_refit.json").read_text())
    return {k: (ref[k] if k in WEST else v) for k, v in dep.items()}


def env_for(lab):
    e = dict(os.environ)
    for k in ("ERO_REGION_MAP", "ERO_SE_TZ_FALLBACK", "ERO_V3_TAG", "ERO_ARI_PATH", "ERO_LABELS3_REPORT_ONLY",
              "ERO_PWAT_VALID_MONTH", "ERO_FC_ANTE", "ERO_LEAD_DAYS", "ERO_TRUTH", "ERO_UFVS_PATH", "CAL3_START",
              "CAL3_END", "CAL3_OUT"):
        e.pop(k, None)
    e.update(ERO_SE_LOCAL="1", ERO_ELEV_MAX_FH="84", ERO_LABELS3_PATH=str(LABELS[lab]),
             ERO_CLIM3_PATH=str(C.MODELS / "pwat_clim3_forward.npz"), PYTHONPATH=str(C.ROOT))
    return e


def sub(lab, *args):
    print(f"[{dt.datetime.now():%H:%M:%S}] {lab}: {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, "-m", *args], cwd=C.ROOT, env=env_for(lab))
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {lab} {' '.join(args)}")


# ---- steps (each in its own process, in the candidate's environment) ----
def step_labels():
    from ero import grid, labels3, features
    assert grid.REGION_MAP == "" and features.ELEV_MAX_FH == 84
    sc = scale_w()
    (S / "scale_w.json").write_text(json.dumps(sc, indent=1))
    print(f"  w scale {sc}", flush=True)
    labels3.build(FIT_START, FIT_END, sc)
    mark(labels3.LABELS3_PATH)


def step_test():
    from ero import dataset3, features
    assert features.ELEV_MAX_FH == 84
    n = dataset3.build(TEST_START, TEST_END, TEST_TABLE, dataset3.load_clim3(), neg_keep=1.0)
    print(f"  test rows {n:,}", flush=True)
    mark(TEST_TABLE)


def step_tables(lab, seed):
    from ero import dataset3, features, grid
    assert grid.REGION_MAP == "" and features.ELEV_MAX_FH == 84
    d = S / f"{lab}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    clim = dataset3.load_clim3()
    n_tr = dataset3.build(FIT_START, TRAIN_END, d / "train.parquet", clim, neg_keep=0.2, seed=seed)
    n_va = dataset3.build(VALID_START, FIT_END, d / "valid.parquet", clim, neg_keep=0.2, seed=seed)
    (d / "rows.json").write_text(json.dumps({"train": n_tr, "valid": n_va}))
    print(f"  {lab} seed {seed}: train {n_tr:,} rows, valid {n_va:,} rows", flush=True)
    mark(d / "train.parquet")


def step_train(cand, seed):
    import lightgbm as lgb
    from ero import train3
    lab = CANDS[cand]
    d, out = S / f"{lab}_s{seed}", S / f"{cand}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    params = dict(train3.PARAMS)
    if seed:
        params["seed"] = seed
    feats, Xtr, ytr, wtr = _xyw(d / "train.parquet")
    _, Xva, yva, wva = _xyw(d / "valid.parquet", feats)
    print(f"  {cand} seed {seed}: train {len(ytr):,} rows ({ytr.mean():.4f} events), valid {len(yva):,}, {len(feats)} features", flush=True)
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, weight=wva, reference=dtr)
    bst = lgb.train(params, dtr, 5000, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(250)])
    best = bst.best_iteration
    print(f"  best iteration {best}; refitting on train+valid", flush=True)
    del dtr, dva, bst
    X, y, w = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), np.concatenate([wtr, wva])
    n_tr, n_va, ev = len(ytr), len(yva), float(ytr.mean())
    del Xtr, Xva
    final = lgb.train(params, lgb.Dataset(X, y, weight=w), int(best * 1.05))
    del X
    final.save_model(out / "model.txt")
    df = pd.read_parquet(TEST_TABLE)
    pred = df[["init", "valid", "day", "iy", "ix"]].copy()
    pred["prob"] = final.predict(df[feats].to_numpy(np.float32))
    pred.to_parquet(out / "pred.parquet")
    (out / "meta.json").write_text(json.dumps(dict(cand=cand, seed=seed, labset=lab, best_iter=int(best), trees=int(best * 1.05),
        train_rows=n_tr, valid_rows=n_va, train_event_rate=ev, features=feats, pred_mean=float(pred.prob.mean())), indent=1))
    mark(out / "pred.parquet")
    print(f"  {cand} seed {seed}: {len(pred):,} test predictions, mean {pred.prob.mean():.4f}", flush=True)


# ---- orchestration ----
def run_labels():
    S.mkdir(parents=True, exist_ok=True)
    for lab in ("b0", "b0c"):
        assert done(LABELS[lab]), f"s104 label set {lab} missing"
    if not done(LABELS["w"]):
        sub("w", "scripts.s108_base", "_labels")


def run_queue(items):
    if not done(TEST_TABLE):
        S.mkdir(parents=True, exist_ok=True)
        from ero import grid
        days = [TEST_START + dt.timedelta(days=k) for k in range((TEST_END - TEST_START).days + 1)]
        np.savez_compressed(LABELS["test0"], dates=np.array([int(f"{d:%Y%m%d}") for d in days]),
                            labels=np.zeros((len(days), grid.NY, grid.NX), np.int8), scale="placeholder")
        sub("test0", "scripts.s108_base", "_test")
    for it in items:
        cand, seed = it.split(":")
        lab = CANDS[cand]
        t0 = time.time()
        if not done(LABELS[lab]):
            raise SystemExit(f"labels for {lab} missing: run 'labels' first")
        if not done(S / f"{lab}_s{seed}" / "train.parquet"):
            sub(lab, "scripts.s108_base", "_tables", lab, seed)
        if not done(S / f"{cand}_s{seed}" / "pred.parquet"):
            sub(lab, "scripts.s108_base", "_train", cand, seed)
        print(f"[{dt.datetime.now():%H:%M:%S}] == {it} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("== S108 QUEUE DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"labels": lambda: run_labels(), "queue": lambda: run_queue(a[1:]), "test": lambda: run_queue([]),
     "_labels": step_labels, "_test": step_test, "_tables": lambda: step_tables(a[1], int(a[2])),
     "_train": lambda: step_train(a[1], int(a[2]))}[a[0]]()
