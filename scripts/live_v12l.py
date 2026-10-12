"""Live v1.2L SHADOW (VALIDATION.md section 31): v1.2's inputs, LightGBM stack Days 1-3, frozen v1.2 Days 4-5.

Inputs are built exactly as scripts/live_v12.py (same base, same AI/GEFS fields, same precip-type add-on); only the
stack differs. Writes day{N}_v12l.npz/.png and meta_v12l.json. Called by scripts/live_archive.py ONLY when
models/ENABLE_V12L exists. Live v1.2 is untouched.
    python -m scripts.live_v12l --init YYYY-MM-DD --out DIR     (manual / test run)
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from ero import config as C, grid, plot, stack
from scripts.live_v12 import addon_A
from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows

MODEL = C.MODELS / "stack_v12l.json"
ENABLE = C.MODELS / "ENABLE_V12L"
_B = {}


def predict(m, day, X):
    w = m["days"][str(day)]
    if "lgbm_file" not in w:
        return stack.predict(m, day, X)
    if day not in _B:
        import lightgbm as lgb
        _B[day] = lgb.Booster(model_file=str(C.MODELS / w["lgbm_file"]))
    return np.interp(_B[day].predict(X), w["calib_x"], w["calib_y"])


def design(init, day, rows):
    r = rows[rows.day == day]
    if r.empty:
        return None, None
    base = np.zeros((grid.NY, grid.NX), np.float32)
    base[r.iy.values, r.ix.values] = r.prob.values
    base = plot.smooth_prob(base)
    f = stack.v12_fields(init, day)
    X = np.hstack([stack.v12_design(base.ravel(), {k: v.ravel() for k, v in f.items()}), addon_A(init, day).reshape(-1, 3)])
    return X, f


def run(init, out):
    m = json.loads(MODEL.read_text())
    assert m["feats"][:len(stack.V12_FEATS)] == stack.V12_FEATS and m["addons"] == {"A": True, "B": False}
    for d in ("1", "2", "3"):
        w = m["days"][d]
        assert hashlib.sha256((C.MODELS / w["lgbm_file"]).read_bytes()).hexdigest() == w["lgbm_sha256"], d
    _init_worker(PLAN[m["base"]])
    rows = base_rows(init)
    land = grid.land_mask()
    meta = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "init": f"{init:%Y-%m-%d %HZ}",
            "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(), "variant": m["variant"], "grids": {}}
    for day in (1, 2, 3, 4, 5):
        X, f = design(init, day, rows)
        if X is None:
            continue
        p = predict(m, day, X).reshape(grid.NY, grid.NX)
        p = np.where(land, p, 0).astype(np.float32)
        valid = init + dt.timedelta(days=day - 1)
        np.savez_compressed(out / f"day{day}_v12l.npz", prob=p, valid=f"{valid:%Y%m%d}")
        plot.ero_map(p, f"v1.2L (shadow) Day {day}: 12Z {valid:%a %b %d} - 12Z "
                        f"{valid + dt.timedelta(days=1):%a %b %d %Y}  (GEFS {init:%Y%m%d} 00Z)", out / f"day{day}_v12l.png")
        meta["grids"][f"day{day}"] = {"max_prob": float(p[land].max())}
    (out / "meta_v12l.json").write_text(json.dumps(meta, indent=1))
    print(f"v1.2L written to {out}: " + ", ".join(f"{k} max {v['max_prob']:.2f}" for k, v in meta["grids"].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(dt.datetime.combine(a.init, dt.time(0)), a.out)
