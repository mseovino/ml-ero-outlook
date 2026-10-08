"""Apply the v1.4 CANDIDATE (models/stack_v14.json) to one 00Z init (informal; not part of any test).
    python -m scripts.apply_v14 YYYYMMDD     -> output/v14_preview/<init>/day{1..5}.npz/png (internal levels)"""
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C, grid, plot, stack
from scripts import build_v14_inputs as B
from scripts.fit_v14 import NAMES, PROB, logit
from scripts.live_v12 import addon_A
from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows


def main(s):
    init = dt.datetime.strptime(s, "%Y%m%d")
    m = json.loads((C.MODELS / "stack_v14.json").read_text())
    B._init()
    B.OUT = C.PROCESSED / "v14_live"
    B.OUT.mkdir(exist_ok=True)
    B.one(init)
    f14 = np.load(B.OUT / f"{s}.npz")
    _init_worker(PLAN["v10"])
    rows = base_rows(init)
    out = C.OUTPUT / "v14_preview" / s
    out.mkdir(parents=True, exist_ok=True)
    L = grid.land_mask()
    for day in (1, 2, 3, 4, 5):
        r = rows[rows.day == day]
        base = np.zeros((grid.NY, grid.NX), np.float32)
        base[r.iy.values, r.ix.values] = r.prob.values
        base = plot.smooth_prob(base)
        f = stack.v12_fields(init, day)
        X12 = np.hstack([stack.v12_design(base.ravel(), {k: v.ravel() for k, v in f.items()}), addon_A(init, day).reshape(-1, 3)])
        X14 = np.column_stack([logit(np.nan_to_num(f14[f"{day}_{k}"].ravel())) if k in PROB
                               else np.nan_to_num(f14[f"{day}_{k}"].ravel()) for k in NAMES])
        p = stack.predict(m, day, np.hstack([X12, X14])).reshape(grid.NY, grid.NX)
        p = np.where(L, p, 0).astype(np.float32)
        np.savez_compressed(out / f"day{day}.npz", prob=p)
        v = init + dt.timedelta(days=day - 1)
        plot.ero_map(p, f"v1.4 CANDIDATE (informal) Day {day}: 12Z {v:%a %b %d} - 12Z {v + dt.timedelta(days=1):%a %b %d}",
                     out / f"day{day}.png", internal=True)
        print(f"Day {day}: max {p[L].max():.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
