"""Live v1.2 (experimental): frozen stack (models/stack_v12.json) on the forward-model base, Days 1-5.

The base is computed exactly as in the v1.2 sample (scripts/predict_base_2026.py, plan 'v10'), then the AI-ensemble /
GEFS-agreement inputs and the precip-type add-on, then the frozen logistic + isotonic model.
Called by scripts/live_archive.py ONLY when the file models/ENABLE_V12 exists (off by default).
    python -m scripts.live_v12 --init YYYY-MM-DD --out DIR     (manual / test run)
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from ero import config as C, grid, plot, stack
from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows

MODEL = C.MODELS / "stack_v12.json"
ENABLE = C.MODELS / "ENABLE_V12"
E2_MODEL = C.MODELS / "stack_e2.json"  # section 66 E2 (Days 4-5): v1.2 design + 12Z-lagged EPS block


def eps_block(init, day):
    """(NY*NX, 11) section 66 EPS block (logits of P(>=1..100 mm), 5x5 maxima of P(>=10/25/50), eps_missing=0) from
    data/ai/ifsens_ep12_<init>.npz, or None when the file is missing (the caller then keeps v1.2)."""
    from scipy import ndimage as ndi
    from ero import aiens
    p = aiens.AI_DIR / f"ifsens_ep12_{init:%Y%m%d%H}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        th = list(z["thresholds_mm"])
        g = [z["prob"][th.index(t), day - 1].astype(np.float32) for t in (1, 5, 10, 20, 25, 50, 100)]
    g += [ndi.maximum_filter(g[(1, 5, 10, 20, 25, 50, 100).index(t)], size=5, mode="nearest") for t in (10, 25, 50)]
    return np.column_stack([stack.logit(x.ravel() / 100) for x in g] + [np.zeros(grid.NY * grid.NX)])


def addon_A(init, day):
    f = stack.ptype_fields(init, day)
    return np.stack([np.nan_to_num(f["ptype_t2w"], nan=10.0) / 10, np.nan_to_num(f["ptype_frozen"]),
                     np.nan_to_num(f["ptype_fzl_agl_km"], nan=3.0)], axis=-1)


def run(init, out):
    m = json.loads(MODEL.read_text())
    assert m["feats"][:len(stack.V12_FEATS)] == stack.V12_FEATS and m["addons"] == {"A": True, "B": False}
    me2 = json.loads(E2_MODEL.read_text()) if E2_MODEL.exists() else None
    if me2 is not None:
        assert me2["feats"][:len(m["feats"])] == m["feats"]
    _init_worker(PLAN[m["base"]])
    rows = base_rows(init)
    land = grid.land_mask()
    meta = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "init": f"{init:%Y-%m-%d %HZ}",
            "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(), "variant": m["variant"], "grids": {}}
    for day in (1, 2, 3, 4, 5):
        r = rows[rows.day == day]
        if r.empty:
            continue
        base = np.zeros((grid.NY, grid.NX), np.float32)
        base[r.iy.values, r.ix.values] = r.prob.values
        base = plot.smooth_prob(base)
        f = stack.v12_fields(init, day)
        X = np.hstack([stack.v12_design(base.ravel(), {k: v.ravel() for k, v in f.items()}),
                       addon_A(init, day).reshape(-1, 3)])
        p = stack.predict(m, day, X).reshape(grid.NY, grid.NX)
        p = np.where(land, p, 0).astype(np.float32)
        valid = init + dt.timedelta(days=day - 1)
        np.savez_compressed(out / f"day{day}_v12.npz", prob=p, valid=f"{valid:%Y%m%d}")
        plot.ero_map(p, f"v1.2 (experimental) Day {day}: 12Z {valid:%a %b %d} - 12Z "
                        f"{valid + dt.timedelta(days=1):%a %b %d %Y}  (GEFS {init:%Y%m%d} 00Z)", out / f"day{day}_v12.png")
        meta["grids"][f"day{day}"] = {"max_prob": float(p[land].max()),
                                      "missing": {k: bool(f[k][0, 0]) for k in ("aifsens_missing", "aigefs_missing",
                                                                                 "gefs_missing")}}
        if me2 is not None and str(day) in me2["days"]:
            eb = eps_block(init, day)
            if eb is None:
                meta["grids"][f"day{day}"]["e2"] = "no EPS file - v1.2 kept"
            else:
                pe = np.where(land, stack.predict(me2, day, np.hstack([X, eb])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
                np.savez_compressed(out / f"day{day}_v12e.npz", prob=pe, valid=f"{valid:%Y%m%d}")
                meta["grids"][f"day{day}"]["e2"] = {"max_prob": float(pe[land].max()),
                                                    "model_sha256": hashlib.sha256(E2_MODEL.read_bytes()).hexdigest()}
    (out / "meta_v12.json").write_text(json.dumps(meta, indent=1))
    print(f"v1.2 written to {out}: " + ", ".join(f"{k} max {v['max_prob']:.2f}" for k, v in meta["grids"].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(dt.datetime.combine(a.init, dt.time(0)), a.out)
