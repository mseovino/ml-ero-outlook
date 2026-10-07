"""Run the frozen blend on any GEFS cycle (e.g. 12Z) for ERO Days 1-4, as an experiment.

The models were trained on 00Z cycles for Days 1-3, so 12Z runs (12 h shorter lead) and Day 4 are extrapolations.
Downloads go to a temp dir so they never mix with the training caches.

    python -m scripts.live_cycle 2026-10-07T12 [--days 1 2 3 4]
"""
import argparse
import datetime as dt
import json
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ero import config as C, dataset, features, features3, gefs, gefs3, grid, model, mrms, plot
from scripts.live_compare import wpc_latest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init", type=lambda s: dt.datetime.strptime(s, "%Y-%m-%dT%H"))
    ap.add_argument("--days", type=int, nargs="+", default=[1, 2, 3, 4])
    a = ap.parse_args()
    init, days = a.init, a.days
    off = (12 - init.hour) % 24  # hours from init to the start of ERO Day 1 (12Z)
    win = {d: [off + 24 * (d - 1) + h for h in (6, 12, 18, 24)] for d in days}
    fhrs = sorted({f for w in win.values() for f in w} | {f - 12 for w in win.values() for f in w if f - 12 > 0})
    xf = sorted({w[0] for w in win.values()} | {w[2] for w in win.values()})  # 18Z and 06Z inside each window

    tmp = Path(tempfile.mkdtemp(prefix=f"cycle_{init:%Y%m%d%H}_"))
    C.FHRS[:] = fhrs
    gefs.EXTRA_FHRS[:] = xf
    gefs3.FHRS = fhrs
    gefs.cycle_path = lambda i: tmp / "v2.npz"
    gefs.extras_path = lambda i: tmp / "v2x.npz"
    gefs3.cycle_path = lambda i: tmp / "v3.npz"
    C.day_fhrs = lambda d: win[d]
    print(f"init {init:%Y-%m-%d %HZ}: fhrs {fhrs[0]}..{fhrs[-1]}, windows {win}", flush=True)
    gefs.download_cycle(init)
    gefs.download_extras(init)
    gefs3.download_operational_cycle(init)
    c2 = gefs.load_cycle(init)
    with np.load(gefs3.cycle_path(init)) as z:
        c3 = {k: z[k] for k in z.files}

    mrms.process_antecedent(init.date())
    ante2 = mrms.load_antecedent(init.date())
    bst2, feats2 = model.load()
    clim2 = dataset.load_clim()
    with np.load(C.MODELS / "pwat_clim3_final.npz") as z:
        clim3 = {"mean": z["mean"], "std": z["std"]}
    bst3 = lgb.Booster(model_file=str(C.MODELS / "ero_v3_final.txt"))
    feats3 = json.loads((C.MODELS / "features_v3_final.json").read_text())
    ante3 = features3.antecedent_stage4(init.date())
    land = grid.land_mask()
    for day in days:
        valid = (init + dt.timedelta(hours=off)).date() + dt.timedelta(days=day - 1)
        lead = min(day, 3)  # models know lead days 1-3 only
        F2 = features.day_features(c2, day, valid, clim2, ante2)
        F2["lead_day"][:] = lead
        p2 = bst2.predict(np.column_stack([F2[f].ravel() for f in feats2])).reshape(grid.NY, grid.NX)
        F3 = features3.day_features3(c3, day, valid, clim3, ante3, c2["mem_apcp"])
        F3["lead_day"][:] = lead
        p3 = bst3.predict(np.column_stack([F3[f].ravel() for f in feats3])).reshape(grid.NY, grid.NX)
        prob = plot.smooth_prob(0.5 * p2 + 0.5 * p3)
        cat, note = wpc_latest(day, valid)
        tag = "EXPERIMENTAL " if (init.hour != 0 or day > 3) else ""
        title = (f"{tag}Day {day}: 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d}\n"
                 f"GEFS {init:%Y%m%d %H}Z, blend  [{note}]")
        out = C.OUTPUT / f"cycle_{init:%Y%m%d%H}_day{day}.png"
        plot.ero_map(prob, title, out, wpc_cat=cat, wpc_label="WPC latest posted")
        print(f"{out.name} | max prob {prob[land].max():.2f} | {note}", flush=True)


if __name__ == "__main__":
    main()
