"""End-to-end v3 forward experiment with checks after every step.

    python -m scripts.run_v3 [--from STEP]

Steps: ari, ratios, calibrate, labels, clim, tables, train, predict, verify.
Periods:
  ARI + PWAT climatology + training ..... 2002-07-01 .. 2024-05-31 (early stopping on 2023-06-01 .. 2024-05-31)
  label calibration vs UFVS ............. 2024-06-15 .. 2024-12-31
  test vs UFVS and WPC .................. 2025-01-01 .. 2025-12-31
  2026 is never touched.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
import traceback

import numpy as np

from ero import config as C, dataset3, labels3, stage4, train3, verify

D = dt.date
FIT_START, FIT_END = D(2002, 7, 1), D(2024, 5, 31)
TRAIN_END, VALID_START = D(2023, 5, 31), D(2023, 6, 1)
TEST_START, TEST_END = D(2025, 1, 1), D(2025, 12, 31)
STEPS = ["ari", "ratios", "calibrate", "labels", "clim", "tables", "train", "predict", "verify"]


def check(cond, msg):
    if not cond:
        raise RuntimeError("CHECK FAILED: " + msg)
    print("  ok: " + msg, flush=True)


def coverage(start, end):
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    have = sum(stage4.day_path(d).exists() for d in days)
    return have, len(days)


def step_ari():
    have, n = coverage(FIT_START, FIT_END)
    print(f"  Stage IV days available for ARI: {have}/{n}")
    check(have >= 0.5 * n, "at least half of the fit-period Stage IV days exist")
    stage4.build_ari(FIT_START, FIT_END)
    a = np.load(stage4.ARI_PATH)
    med24 = np.nanmedian(a["q24"])
    check(25 < med24 < 200, f"median 24-h 5-yr ARI {med24:.0f} mm is plausible")


def step_ratios():
    labels3.build_ratios(FIT_START, TEST_END)


def step_calibrate():
    r = subprocess.run([sys.executable, "-m", "scripts.calibrate3"], cwd=C.ROOT, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-2000:])
    check(r.returncode == 0, "calibration script succeeded")
    scale = json.loads((C.MODELS / "labels3_scale.json").read_text())
    check(all(0.4 < v < 3 for v in scale.values()), f"scales in a sane range: {scale}")


def step_labels():
    scale = json.loads((C.MODELS / "labels3_scale.json").read_text())
    labels3.build(FIT_START, TEST_END, scale)
    lab = labels3.load()
    rate = np.mean([g.mean() for g in lab.values()])
    check(len(lab) > 3000, f"{len(lab)} labelled days")
    check(0.002 < rate < 0.05, f"mean label rate {rate:.4f} plausible")


def step_clim():
    clim = dataset3.build_climatology(FIT_START, FIT_END)
    check(np.isfinite(clim["mean"]).all(), "PWAT climatology finite")


def step_tables():
    clim = dataset3.load_clim3()
    n_tr = dataset3.build(FIT_START, TRAIN_END, train3.TRAIN_PATH, clim, neg_keep=0.2)
    n_va = dataset3.build(VALID_START, FIT_END, train3.VALID_PATH, clim, neg_keep=0.2)
    n_te = dataset3.build(TEST_START, TEST_END, train3.TEST_PATH, clim, neg_keep=1.0)
    check(n_tr > 1e6 and n_va > 1e5 and n_te > 1e6, f"table sizes train {n_tr:,} valid {n_va:,} test {n_te:,}")


def step_train():
    train3.train()
    check(train3.MODEL_PATH.exists(), "model saved")


def step_predict():
    train3.predict_test()
    import pandas as pd
    p = pd.read_parquet(train3.PRED_PATH)
    check(p.prob.between(0, 1).all() and p.prob.mean() > 0, f"predictions sane (mean {p.prob.mean():.4f})")


def step_verify():
    verify.run(truth="ufvs", path=train3.PRED_PATH, tag=f"_v3{train3.TAG}_test2025")
    verify.run(truth="ufvs", path=train3.PRED_PATH, tag=f"_v3{train3.TAG}_test2025_warm", months=[5, 6, 7, 8, 9])
    r = subprocess.run([sys.executable, "-m", "scripts.robustness", str(train3.PRED_PATH)], cwd=C.ROOT,
                       capture_output=True, text=True)
    (C.OUTPUT / f"robustness_v3{train3.TAG}_test2025.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    check(r.returncode == 0, "robustness script succeeded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="ari", choices=STEPS)
    ap.add_argument("--only", choices=STEPS)
    args = ap.parse_args()
    steps = [args.only] if args.only else STEPS[STEPS.index(args.start):]
    for s in steps:
        t0 = time.time()
        print(f"== {s}", flush=True)
        try:
            globals()[f"step_{s}"]()
        except Exception:
            traceback.print_exc()
            print(f"== FAILED at step '{s}' (rerun with --from {s})", flush=True)
            sys.exit(1)
        print(f"   ({time.time() - t0:.0f}s)", flush=True)
    print("== V3 DONE", flush=True)


if __name__ == "__main__":
    main()
