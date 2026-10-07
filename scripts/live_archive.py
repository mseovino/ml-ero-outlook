"""Prospective archive: run today's Day 1-3 ML ERO from the 00Z GEFS and save it with provenance, before the
verifying periods end. Scored later with the same code as the backtests (VALIDATION.md section 6).

    python -m scripts.live_archive [--init YYYY-MM-DD]

Writes output/live/<init>/: day{1,2,3}.npz (probability grids), day{1,2,3}.png, meta.json
(created time, git commit, model file + SHA-256, input cycle, SHA-256 of each grid). Never overwrites an
existing archive entry. Appends one line to output/live/archive_log.txt either way.
"""
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import traceback

import numpy as np

from ero import config as C, dataset, features, gefs, grid, model, mrms, plot

LIVE = C.OUTPUT / "live"
LIVE.mkdir(parents=True, exist_ok=True)


def sha(path_or_bytes):
    b = path_or_bytes if isinstance(path_or_bytes, bytes) else open(path_or_bytes, "rb").read()
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat)
    args = ap.parse_args()
    init = dt.datetime.combine(args.init, dt.time(0)) if args.init else gefs.latest_cycle()
    out = LIVE / f"{init:%Y%m%d}"
    if out.exists():
        print(f"{out} already archived; not overwriting")
        return
    gefs.download_cycle(init)
    gefs.download_extras(init)
    mrms.process_antecedent(init.date())
    c = gefs.load_cycle(init)
    ante = mrms.load_antecedent(init.date())
    bst, feats = model.load()
    clim = dataset.load_clim()
    tmp = LIVE / f".{init:%Y%m%d}.partial"
    tmp.mkdir(exist_ok=True)
    meta = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), init=f"{init:%Y-%m-%d %HZ}",
                git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True,
                                          text=True).stdout.strip(),
                git_dirty=bool(subprocess.run(["git", "status", "--porcelain"], cwd=C.ROOT, capture_output=True,
                                              text=True).stdout.strip()),
                model_file=str(model.MODEL_PATH.name), model_sha256=sha(model.MODEL_PATH), grids={})
    for day in C.LEAD_DAYS:
        valid = init.date() + dt.timedelta(days=day - 1)
        F = features.day_features(c, day, valid, clim, ante)
        X = np.column_stack([F[f].ravel() for f in feats])
        prob = plot.smooth_prob(bst.predict(X).reshape(grid.NY, grid.NX)).astype(np.float32)
        np.savez_compressed(tmp / f"day{day}.npz", prob=prob, valid=f"{valid:%Y%m%d}")
        meta["grids"][f"day{day}"] = dict(valid=f"{valid:%Y-%m-%d}", sha256=sha(prob.tobytes()),
                                          max_prob=float(prob[grid.land_mask()].max()))
        title = f"Day {day}: 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d %Y}  (GEFS {init:%Y%m%d} 00Z)"
        plot.ero_map(prob, title, tmp / f"day{day}.png")
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    tmp.rename(out)
    print(f"archived {out}")


if __name__ == "__main__":
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    try:
        main()
        status = "ok"
    except Exception:
        traceback.print_exc()
        status = "FAILED: " + traceback.format_exc().strip().splitlines()[-1]
    with open(LIVE / "archive_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{stamp} {status}\n")
    sys.exit(0 if status == "ok" else 1)
