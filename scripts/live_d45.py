"""Live Days 4-5 (experimental): the Days 1-5 v2 + v3 blend (forward models, trained through May 2024, tested on 2025).

    python -m scripts.live_d45 [--init YYYY-MM-DD]     (adds day4/day5 to an existing archive entry)
Called by scripts/live_archive.py for each nightly run. Writes day4.npz / day5.npz (+ maps) and meta_d45.json with
the model hashes and creation time; never overwrites existing Day 4-5 files.
"""
import argparse
import datetime as dt
import hashlib
import json

import lightgbm as lgb
import numpy as np

from ero import config as C, features, features3, gefs, gefs3, grid, mrms, plot, stage4

V2_MODEL, V2_FEATS = C.MODELS / "ero_v2_forward_d15.txt", C.MODELS / "features_v2_forward_d15.json"
V3_MODEL, V3_FEATS = C.MODELS / "ero_v3_forward_d15.txt", C.MODELS / "features_v3_d15.json"
V2_CLIM, V3_CLIM = C.MODELS / "pwat_clim_d15.npz", C.MODELS / "pwat_clim3.npz"  # as used in the 2025 test


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(init, out):
    if all((out / f"day{d}.npz").exists() for d in (4, 5)):
        print(f"Days 4-5 already in {out}")
        return
    # inputs: main cycles (normally already downloaded by the archive) + the hour 90-132 extensions
    gefs.download_cycle(init)
    gefs.download_extras(init)
    gefs.download_ext(init)
    gefs3.download_operational_cycle(init)
    gefs3.download_operational_cycle(init, fhrs=gefs3.EXT_FHRS, path=gefs3.ext_path(init))
    ante2, _ = mrms.antecedent(init.date())   # a missing file is reported by the archive step
    for k in (2, 3, 4):
        stage4.process_day(init.date() - dt.timedelta(days=k))
    c = gefs.load_cycle(init, ext=True)
    with np.load(gefs3.cycle_path(init)) as z:
        c3 = gefs3.load_ext(init, {k: z[k] for k in z.files})
    e31 = c["mem_apcp"].astype(np.float32)
    if e31.shape[1] != len(c3["fhrs"]):
        e31 = None
    with np.load(V2_CLIM) as z:
        clim2 = {"mean": z["mean"], "std": z["std"]}
    with np.load(V3_CLIM) as z:
        clim3 = {"mean": z["mean"], "std": z["std"]}
    b2, f2 = lgb.Booster(model_file=str(V2_MODEL)), json.loads(V2_FEATS.read_text())
    b3, f3 = lgb.Booster(model_file=str(V3_MODEL)), json.loads(V3_FEATS.read_text())
    ante3 = features3.antecedent_stage4(init.date())
    meta = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), init=f"{init:%Y-%m-%d %HZ}",
                models={p.name: sha(p) for p in (V2_MODEL, V3_MODEL, V2_CLIM, V3_CLIM)},
                blend="0.5 * v2_d15 + 0.5 * v3_d15 (smoothed after blending)", e31=e31 is not None, grids={})
    for day in (4, 5):
        valid = init.date() + dt.timedelta(days=day - 1)
        F2 = features.day_features(c, day, valid, clim2, ante2)
        p2 = b2.predict(np.column_stack([F2[f].ravel() for f in f2])).reshape(grid.NY, grid.NX)
        F3 = features3.day_features3(c3, day, valid, clim3, ante3, e31)
        p3 = b3.predict(np.column_stack([F3[f].ravel() for f in f3])).reshape(grid.NY, grid.NX)
        prob = plot.smooth_prob(0.5 * p2 + 0.5 * p3).astype(np.float32)
        np.savez_compressed(out / f"day{day}.npz", prob=prob, p2=p2.astype(np.float32), p3=p3.astype(np.float32),
                            valid=f"{valid:%Y%m%d}")
        meta["grids"][f"day{day}"] = dict(valid=f"{valid:%Y-%m-%d}", sha256=hashlib.sha256(prob.tobytes()).hexdigest(),
                                          max_prob=float(prob[grid.land_mask()].max()))
        title = (f"Day {day} (experimental): 12Z {valid:%a %b %d} - 12Z {valid + dt.timedelta(days=1):%a %b %d %Y}  "
                 f"(GEFS {init:%Y%m%d} 00Z)")
        plot.ero_map(prob, title, out / f"day{day}.png")
    (out / "meta_d45.json").write_text(json.dumps(meta, indent=1))
    print(f"Days 4-5 written to {out}: " + ", ".join(f"{k} max {v['max_prob']:.2f}" for k, v in meta["grids"].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=dt.date.fromisoformat, required=True)
    a = ap.parse_args()
    init = dt.datetime.combine(a.init, dt.time(0))
    run(init, C.OUTPUT / "live" / f"{init:%Y%m%d}")
