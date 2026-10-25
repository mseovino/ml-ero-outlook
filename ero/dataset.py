"""Assemble the training table: one row per (00Z GEFS cycle, ERO day, CONUS land grid point)."""
import datetime as dt

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config as C, features, gefs, grid, labels, mrms, wpc

import os
from pathlib import Path
DATASET_PATH = Path(os.environ["ERO_DATASET_PATH"]) if os.environ.get("ERO_DATASET_PATH") else C.PROCESSED / "dataset.parquet"
CLIM_PATH = Path(os.environ["ERO_CLIM_PATH"]) if os.environ.get("ERO_CLIM_PATH") else C.MODELS / "pwat_clim.npz"
META = ["label", "wpc_cat", "init", "valid", "day", "iy", "ix"]


def cached_cycles(start=None, end=None, v2=True):
    out = []
    for p in sorted(C.GEFS_CACHE.glob("gefs_??????????.npz")):
        init = dt.datetime.strptime(p.stem[5:], "%Y%m%d%H")
        if init.hour != 0:  # the training/test tables are 00Z-only; 12Z caches feed the update-time versions
            continue
        if (start is None or init.date() >= start) and (end is None or init.date() <= end)                 and (not v2 or gefs.extras_path(init).exists()):
            out.append((init, p))
    return out


def load_clim():
    z = np.load(CLIM_PATH)
    return {"mean": z["mean"], "std": z["std"]}


PWAT_VALID_MONTH = os.environ.get("ERO_PWAT_VALID_MONTH") == "1"  # section 57 C1 (audit F2); default = as deployed


def _pwat_sums(item):
    """[(month index, field)]: by default the cycle's mean PWAT over all hours, filed under the INIT month (deployed);
    with ERO_PWAT_VALID_MONTH=1 each lead day's window mean (the quantity pwat_anom uses) under its VALID month."""
    init, p = item
    with np.load(p) as z:
        if not PWAT_VALID_MONTH:
            return [(init.month - 1, z["mean_pwat"].mean(0).astype(np.float64))]
        fh = list(z["fhrs"])
        out = []
        for day in C.LEAD_DAYS:
            if set(C.day_fhrs(day)) <= set(fh):
                ii = [fh.index(f) for f in C.day_fhrs(day)]
                out.append(((init.date() + dt.timedelta(days=day - 1)).month - 1,
                            z["mean_pwat"][ii].mean(0).astype(np.float64)))
        return out


def _climatology_parallel(cycles, pool):
    s = np.zeros((12, grid.NY, grid.NX))
    s2 = np.zeros_like(s)
    n = np.zeros(12)
    for parts in pool.map(_pwat_sums, cycles, chunksize=8):
        for m, pw in parts:
            s[m] += pw
            s2[m] += pw ** 2
            n[m] += 1
    return features.finish_climatology(s, s2, n)


_W = {}


def _init_worker(clim, v2):
    _W["clim"], _W["v2"] = clim, v2
    _W["lab"] = labels.load_labels()
    _W["wpc"], _W["wpc_years"] = wpc.load()
    _W["iy"], _W["ix"] = np.nonzero(grid.land_mask())


def _cycle_rows(item):
    init, p = item
    lab, wpc_grids, iy, ix = _W["lab"], _W["wpc"], _W["iy"], _W["ix"]
    if _W["v2"]:
        c = gefs.load_cycle(init)
        ante = mrms.load_antecedent(init.date())
    else:  # v1 feature set: main GEFS fields only
        with np.load(p) as z:
            c = {k: z[k] for k in z.files}
        ante = None
    frames = []
    for day in C.LEAD_DAYS:
        valid = init.date() + dt.timedelta(days=day - 1)
        vkey = int(valid.strftime("%Y%m%d"))
        if vkey not in lab or not set(C.day_fhrs(day)) <= set(c["fhrs"].tolist()):
            continue
        F = features.day_features(c, day, valid, _W["clim"], ante)
        df = pd.DataFrame({name: v[iy, ix] for name, v in F.items()})
        df["label"] = lab[vkey][iy, ix]
        if (vkey, day) in wpc_grids:
            df["wpc_cat"] = wpc_grids[(vkey, day)][iy, ix].astype(np.int8)
        else:  # no polygons issued that day = no risk; unknown if the year isn't in the archive
            df["wpc_cat"] = np.int8(0 if valid.year in _W["wpc_years"] else -1)
        df["init"] = int(init.strftime("%Y%m%d"))
        df["valid"] = vkey
        df["day"] = np.int8(day)
        df["iy"], df["ix"] = iy.astype(np.int16), ix.astype(np.int16)
        frames.append(df)
    return pd.concat(frames) if frames else None


def build(start=None, end=None, workers=None, v2=True):
    from concurrent.futures import ProcessPoolExecutor

    # never let holdout-period cycles into the training table or the PWAT climatology
    end = min(end or C.TRAIN_END, C.TRAIN_END)
    cycles = cached_cycles(start, end, v2)
    print(f"{len(cycles)} cached cycles (through {end})")
    clim_end = os.environ.get("ERO_CLIM_END")  # e.g. 20240531: keep a forward test year out of the climatology
    clim_cycles = [c for c in cycles if not clim_end or int(c[0].strftime("%Y%m%d")) <= int(clim_end)]
    with ProcessPoolExecutor(workers) as pool:
        clim = _climatology_parallel(clim_cycles, pool)
    np.savez_compressed(CLIM_PATH, **clim)

    writer = None
    n = 0
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(clim, v2)) as pool:
        for k, df in enumerate(pool.map(_cycle_rows, cycles, chunksize=4), 1):
            if df is not None:
                t = pa.Table.from_pandas(df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(DATASET_PATH, t.schema, compression="zstd")
                writer.write_table(t)
                n += len(df)
            if k % 200 == 0:
                print(f"  {k}/{len(cycles)} cycles, {n:,} rows", flush=True)
    writer.close()
    print(f"dataset: {n:,} rows -> {DATASET_PATH}")


def feature_columns(df):
    return [c for c in df.columns if c not in META]
