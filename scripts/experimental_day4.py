"""EXPERIMENTAL Day 4 from the current Day 1-3 models (not trained on Day 4; effectively the Day-3 model applied to
f84-f108 guidance, likely overconfident). Downloads only the extra forecast hours for one cycle, into temp paths.

    python -m scripts.experimental_day4 YYYY-MM-DD
"""
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ero import config as C, dataset, features, features3, gefs, gefs3, grid, model, mrms, plot
from scripts.live_compare import wpc_latest

DAY4 = [90, 96, 102, 108]
X4 = [90, 102]  # 18Z and 06Z inside the Day 4 window (matches the Day 1-3 extras sampling)


def merge(base, extra, keys_axis1=("mem_apcp", "mem5_apcp")):
    out = dict(base)
    for k, v in extra.items():
        if k in ("fhrs", "xfhrs"):
            out[k] = np.concatenate([base[k], v])
        elif k in base and getattr(v, "ndim", 0) >= 3:
            out[k] = np.concatenate([base[k], v], axis=1 if k in keys_axis1 else 0)
    return out


def main():
    init = dt.datetime.combine(dt.date.fromisoformat(sys.argv[1]), dt.time(0))
    tmp = Path(tempfile.mkdtemp(prefix="day4_"))
    # --- download only the Day 4 hours, to temp paths ---
    C.FHRS[:] = DAY4
    gefs.EXTRA_FHRS[:] = X4
    gefs3.FHRS = DAY4
    orig = (gefs.cycle_path, gefs.extras_path, gefs3.cycle_path)
    gefs.cycle_path = lambda i: tmp / "v2.npz"
    gefs.extras_path = lambda i: tmp / "v2x.npz"
    gefs3.cycle_path = lambda i: tmp / "v3.npz"
    gefs.download_cycle(init)
    gefs.download_extras(init)
    gefs3.download_operational_cycle(init)
    load = lambda p: {k: v for k, v in np.load(p).items()}
    extra2 = load(tmp / "v2.npz")
    extra2.update(load(tmp / "v2x.npz"))
    extra3 = load(tmp / "v3.npz")
    gefs.cycle_path, gefs.extras_path, gefs3.cycle_path = orig
    C.FHRS[:] = list(range(18, 85, 6))
    gefs3.FHRS = C.FHRS

    # --- merge with the cached Day 1-3 hours (needed for 12-h tendencies) ---
    c2 = merge(gefs.load_cycle(init), extra2)
    with np.load(gefs3.cycle_path(init)) as z:
        c3 = merge({k: z[k] for k in z.files}, extra3)
    _orig_day_fhrs = C.day_fhrs
    C.day_fhrs = lambda day: DAY4 if day == 4 else _orig_day_fhrs(day)

    valid = init.date() + dt.timedelta(days=3)
    bst2, feats2 = model.load()
    F2 = features.day_features(c2, 4, valid, dataset.load_clim(), mrms.load_antecedent(init.date()))
    p2 = bst2.predict(np.column_stack([F2[f].ravel() for f in feats2])).reshape(grid.NY, grid.NX)
    with np.load(C.MODELS / "pwat_clim3_final.npz") as z:
        clim3 = {"mean": z["mean"], "std": z["std"]}
    bst3 = lgb.Booster(model_file=str(C.MODELS / "ero_v3_final.txt"))
    feats3 = json.loads((C.MODELS / "features_v3_final.json").read_text())
    F3 = features3.day_features3(c3, 4, valid, clim3, features3.antecedent_stage4(init.date()), c2["mem_apcp"])
    p3 = bst3.predict(np.column_stack([F3[f].ravel() for f in feats3])).reshape(grid.NY, grid.NX)
    prob = plot.smooth_prob(0.5 * p2 + 0.5 * p3)

    cat, note = wpc_latest(4, valid)
    title = (f"EXPERIMENTAL Day 4: 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d}\n"
             f"GEFS {init:%Y%m%d} 00Z, Day-3 model on Day-4 data  [{note}]")
    out = C.OUTPUT / f"experimental_day4_{init:%Y%m%d}.png"
    plot.ero_map(prob, title, out, wpc_cat=cat, wpc_label="WPC latest posted")
    print(out, "| max prob %.2f" % prob[grid.land_mask()].max(), "|", note,
          "| window fhrs", c2["fhrs"][[list(c2["fhrs"]).index(f) for f in DAY4]].tolist())


if __name__ == "__main__":
    main()
