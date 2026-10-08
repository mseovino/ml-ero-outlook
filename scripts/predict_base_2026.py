"""2026 base predictions (Days 1-5) from FORWARD models (trained through May 2024), for the v1.2 stacking sample.

    python -m scripts.predict_base_2026 {v10|v10m}
v10  = v1.0 forward blend for Days 1-3 (v2_forward_2024cal + v3_forward) and the Days 1-5 forward blend for Days 4-5.
v10m = the v1.0m forward blend (v2_forward_d15m + v3_forward_d15m) for Days 1-5.
Writes data/processed/base_2026_<tag>.parquet: init, day, valid, iy, ix, wpc_cat, prob (unsmoothed 50/50 blend).
"""
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from ero import config as C, features, features3, gefs, gefs3, grid, mrms, wpc

M = C.MODELS
SETS = {
    "v10_13": dict(v2=("ero_v2_forward_2024cal.txt", "features_v2_forward_2024cal.json", "pwat_clim_2024cal.npz"),
                   v3=("ero_v3_forward.txt", "features_v3.json", "pwat_clim3_forward.npz")),
    "d15": dict(v2=("ero_v2_forward_d15.txt", "features_v2_forward_d15.json", "pwat_clim_d15.npz"),
                v3=("ero_v3_forward_d15.txt", "features_v3_d15.json", "pwat_clim3.npz")),
    "d15m": dict(v2=("ero_v2_forward_d15m.txt", "features_v2_forward_d15m.json", "pwat_clim_d15m.npz"),
                 v3=("ero_v3_forward_d15m.txt", "features_v3_d15m.json", "pwat_clim3_d15m.npz")),
}
PLAN = {"v10": {1: "v10_13", 2: "v10_13", 3: "v10_13", 4: "d15", 5: "d15"},
        "v10m": {d: "d15m" for d in (1, 2, 3, 4, 5)}}
_W = {}


def _load_sets(names):
    out = {}
    for n in names:
        s = SETS[n]
        out[n] = {}
        for half in ("v2", "v3"):
            mf, ff, cf = s[half]
            with np.load(M / cf) as z:
                clim = {"mean": z["mean"], "std": z["std"]}
            out[n][half] = (lgb.Booster(model_file=str(M / mf)), json.loads((M / ff).read_text()), clim)
    return out


def _init_worker(plan):
    _W["plan"] = plan
    _W["sets"] = _load_sets(set(plan.values()))
    _W["wpc"], _ = wpc.load(wpc.WPC15_PATH)
    _W["iy"], _W["ix"] = np.nonzero(grid.land_mask())


def one(init):
    iy, ix = _W["iy"], _W["ix"]
    c = gefs.load_cycle(init, ext=True)
    with np.load(gefs3.cycle_path(init)) as z:
        c3 = gefs3.load_ext(init, {k: z[k] for k in z.files})
    e31 = c["mem_apcp"].astype(np.float32)
    if e31.shape[1] != len(c3["fhrs"]):
        e31 = None
    ante2 = mrms.load_antecedent(init.date())
    ante3 = features3.antecedent_stage4(init.date())
    frames = []
    for day, setname in _W["plan"].items():
        if not set(C.day_fhrs(day)) <= set(c3["fhrs"].tolist()) or not set(C.day_fhrs(day)) <= set(c["fhrs"].tolist()):
            continue
        valid = init.date() + dt.timedelta(days=day - 1)
        (b2, f2, cl2), (b3, f3, cl3) = _W["sets"][setname]["v2"], _W["sets"][setname]["v3"]
        F2 = features.day_features(c, day, valid, cl2, ante2)
        p2 = b2.predict(np.column_stack([F2[f].ravel() for f in f2])).reshape(grid.NY, grid.NX)
        F3 = features3.day_features3(c3, day, valid, cl3, ante3, e31)
        p3 = b3.predict(np.column_stack([F3[f].ravel() for f in f3])).reshape(grid.NY, grid.NX)
        vkey = int(valid.strftime("%Y%m%d"))
        w = _W["wpc"].get((vkey, day))
        frames.append(pd.DataFrame({
            "init": int(init.strftime("%Y%m%d")), "day": np.int8(day), "valid": vkey,
            "iy": iy.astype(np.int16), "ix": ix.astype(np.int16),
            "wpc_cat": (w[iy, ix] if w is not None else np.full(len(iy), -1)).astype(np.int8),
            "prob": (0.5 * p2 + 0.5 * p3)[iy, ix].astype(np.float32)}))
    return pd.concat(frames) if frames else None


def main(tag):
    plan = PLAN[tag]
    d0, d1 = dt.date(2026, 1, 1), dt.date(2026, 10, 6)
    inits = [dt.datetime(d.year, d.month, d.day) for d in (d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1))]
    inits = [i for i in inits if gefs.cycle_path(i).exists() and gefs3.cycle_path(i).exists()]
    out = []
    with ProcessPoolExecutor(4, initializer=_init_worker, initargs=(plan,)) as ex:
        for k, r in enumerate(ex.map(one, inits), 1):
            if r is not None:
                out.append(r)
            if k % 25 == 0:
                print(f"  {k}/{len(inits)} inits", flush=True)
    df = pd.concat(out, ignore_index=True)
    path = C.PROCESSED / f"base_2026_{tag}.parquet"
    df.to_parquet(path)
    print(f"{path}: {len(df):,} rows, inits {df.init.min()}..{df.init.max()}, rows by day "
          f"{df.groupby('day').size().to_dict()}, wpc missing {(df.wpc_cat < 0).mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
