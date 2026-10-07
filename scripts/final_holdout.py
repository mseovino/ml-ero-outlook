"""Freeze the candidate (50/50 blend of v2 production + v3 final) and write SEALED 2026 predictions.

Nothing here scores 2026: predictions are saved with SHA-256 hashes and provenance so they can be scored once
VALIDATION.md is agreed. All final artifacts go to separate paths; forward-test artifacts are left untouched.

    python -m scripts.final_holdout [--from STEP]     steps: ari ratios calibrate labels clim table train v3pred v2pred seal
"""
import os

# set before importing ero modules so pool workers inherit the final paths
os.environ.setdefault("ERO_ARI_PATH", r"data\processed\stage4\ari5_empirical_final.npz")
os.environ.setdefault("ERO_LABELS3_PATH", r"data\processed\v3final\labels3.npz")

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
import traceback

import lightgbm as lgb
import numpy as np
import pandas as pd

from ero import config as C, dataset, dataset3, features, gefs, grid, labels3, model, mrms, stage4

D = dt.date
FIT_START, FIT_END = D(2002, 7, 1), D(2025, 12, 31)
HOLD_START, HOLD_END = D(2026, 1, 1), D(2026, 10, 6)
OUT = C.PROCESSED / "v3final"
OUT.mkdir(parents=True, exist_ok=True)
SCALE_PATH = C.MODELS / "labels3_scale_final.json"
CLIM_PATH = C.MODELS / "pwat_clim3_final.npz"
TRAIN_PATH = OUT / "train.parquet"
HOLD_PATH = OUT / "holdout2026_features.parquet"
V3_MODEL = C.MODELS / "ero_v3_final.txt"
V3_FEATS = C.MODELS / "features_v3_final.json"
FORWARD_BEST_ITER = 1506  # from the 2025 forward test (early stopping); scaled up slightly for more data
SEALED = C.OUTPUT / "sealed_2026"
STEPS = ["ari", "ratios", "calibrate", "labels", "clim", "table", "train", "v3pred", "v2pred", "seal"]


def check(cond, msg):
    if not cond:
        raise RuntimeError("CHECK FAILED: " + msg)
    print("  ok: " + msg, flush=True)


def step_ari():
    stage4.build_ari(FIT_START, FIT_END)
    check(25 < np.nanmedian(np.load(stage4.ARI_PATH)["q24"]) < 200, "ARI plausible")


def step_ratios():
    labels3.build_ratios(FIT_START, FIT_END)


def step_calibrate():
    env = dict(os.environ, CAL3_START="2024-06-15", CAL3_END="2025-12-31", CAL3_OUT=str(SCALE_PATH))
    r = subprocess.run([sys.executable, "-m", "scripts.calibrate3"], cwd=C.ROOT, env=env, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    check(r.returncode == 0 and SCALE_PATH.exists(), "calibration done")


def step_labels():
    labels3.build(FIT_START, FIT_END, json.loads(SCALE_PATH.read_text()))
    check(len(labels3.load()) > 7000, "labels built")


def step_clim():
    clim = dataset3.build_climatology(FIT_START, FIT_END)
    np.savez_compressed(CLIM_PATH, **clim)
    check(np.isfinite(clim["mean"]).all(), "climatology finite")


def _clim():
    z = np.load(CLIM_PATH)
    return {"mean": z["mean"], "std": z["std"]}


def step_table():
    n = dataset3.build(FIT_START, FIT_END, TRAIN_PATH, _clim(), neg_keep=0.2)
    check(n > 5e6, f"train table {n:,} rows")
    n = dataset3.build(HOLD_START, HOLD_END, HOLD_PATH, _clim(), neg_keep=1.0, need_labels=False)
    check(n > 1e6, f"holdout feature table {n:,} rows (unlabeled)")


def step_train():
    df = pd.read_parquet(TRAIN_PATH)
    feats = [c for c in df.columns if c not in dataset3.META]
    rounds = int(FORWARD_BEST_ITER * 1.1)
    print(f"  final v3: {len(df):,} rows, {len(feats)} features, {rounds} rounds", flush=True)
    from ero.train3 import PARAMS
    bst = lgb.train(PARAMS, lgb.Dataset(df[feats].to_numpy(np.float32), df.label.to_numpy(),
                                        weight=df.weight.to_numpy()), rounds)
    bst.save_model(V3_MODEL)
    V3_FEATS.write_text(json.dumps(feats))
    check(V3_MODEL.exists(), "v3 final model saved")


def step_v3pred():
    bst = lgb.Booster(model_file=str(V3_MODEL))
    feats = json.loads(V3_FEATS.read_text())
    df = pd.read_parquet(HOLD_PATH)
    out = df[["wpc_cat", "init", "valid", "day", "iy", "ix"]].copy()
    out["prob"] = bst.predict(df[feats].to_numpy(np.float32))
    out.to_parquet(OUT / "v3_pred_2026.parquet")
    check(out.prob.between(0, 1).all(), f"v3 2026 predictions {len(out):,}")


def step_v2pred():
    """Production v2 model (the one archiving live) on every 2026 cycle; no labels involved."""
    bst, feats = model.load()
    clim = dataset.load_clim()
    iy, ix = np.nonzero(grid.land_mask())
    frames = []
    d = HOLD_START
    while d <= HOLD_END:
        init = dt.datetime(d.year, d.month, d.day)
        if gefs.cycle_path(init).exists() and gefs.extras_path(init).exists():
            c = gefs.load_cycle(init)
            ante = mrms.load_antecedent(init.date())
            for day in C.LEAD_DAYS:
                valid = d + dt.timedelta(days=day - 1)
                F = features.day_features(c, day, valid, clim, ante)
                X = np.column_stack([F[f][iy, ix] for f in feats])
                frames.append(pd.DataFrame(dict(init=int(d.strftime("%Y%m%d")), valid=int(valid.strftime("%Y%m%d")),
                                                day=np.int8(day), iy=iy.astype(np.int16), ix=ix.astype(np.int16),
                                                prob=bst.predict(X))))
        d += dt.timedelta(days=1)
    out = pd.concat(frames)
    out.to_parquet(OUT / "v2_pred_2026.parquet")
    check(len(out) > 1e6, f"v2 2026 predictions {len(out):,}")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def step_seal():
    k = ["init", "day", "iy", "ix"]
    a = pd.read_parquet(OUT / "v2_pred_2026.parquet").rename(columns={"prob": "p2"})
    b = pd.read_parquet(OUT / "v3_pred_2026.parquet").rename(columns={"prob": "p3"})
    m = a.merge(b, on=k + ["valid"], how="inner")
    check(len(m) > 0.95 * min(len(a), len(b)), f"aligned {len(m):,} of {len(a):,}/{len(b):,} rows")
    m["prob"] = 0.5 * m.p2 + 0.5 * m.p3
    SEALED.mkdir(parents=True, exist_ok=True)
    path = SEALED / "blend_pred_2026.parquet"
    m[["wpc_cat", "init", "valid", "day", "iy", "ix", "prob", "p2", "p3"]].to_parquet(path)
    meta = dict(sealed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip(),
                period=f"{HOLD_START}..{HOLD_END}", rows=len(m), blend="0.5 * v2 production + 0.5 * v3 final",
                predictions_sha256=sha(path), v2_model_sha256=sha(model.MODEL_PATH), v3_model_sha256=sha(V3_MODEL),
                note="NOT SCORED. Score only after VALIDATION.md is agreed; do not modify models or labels first.")
    (SEALED / "SEALED.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="ari", choices=STEPS)
    args = ap.parse_args()
    for s in STEPS[STEPS.index(args.start):]:
        t0 = time.time()
        print(f"== {s}", flush=True)
        try:
            globals()[f"step_{s}"]()
        except Exception:
            traceback.print_exc()
            print(f"== FAILED at step '{s}' (rerun with --from {s})", flush=True)
            sys.exit(1)
        print(f"   ({time.time() - t0:.0f}s)", flush=True)
    print("== FINAL DONE", flush=True)


if __name__ == "__main__":
    main()
