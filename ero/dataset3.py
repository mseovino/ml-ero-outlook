"""v3 training/evaluation tables from era-consistent inputs (ero.gefs3 caches + Stage IV labels).

Rows are (00Z cycle, ERO day, CONUS land point). Training tables keep every event row and a random fraction of
non-event rows with a compensating weight; evaluation tables keep every row.
"""
import datetime as dt
import os
from concurrent.futures import ProcessPoolExecutor

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config as C, features3, gefs, gefs3, grid, labels3, wpc

META = ["label", "weight", "wpc_cat", "init", "valid", "day", "iy", "ix"]
CLIM3_PATH = Path(os.environ["ERO_CLIM3_PATH"]) if os.environ.get("ERO_CLIM3_PATH") else C.MODELS / "pwat_clim3.npz"


def cycles3(start, end):
    out = []
    for p in sorted(C.GEFS_CACHE.glob("gefs3_??????????.npz")):
        init = dt.datetime.strptime(p.stem[6:], "%Y%m%d%H")
        if init.hour == 0 and start <= init.date() <= end:  # 00Z only (12Z caches are for update-time versions)
            out.append((init, p))
    return out


def _load(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


PWAT_VALID_MONTH = os.environ.get("ERO_PWAT_VALID_MONTH") == "1"  # section 57 C1 (audit F2); default = as deployed


def _clim_part(item):
    """As ero.dataset._pwat_sums: deployed = whole-cycle mean under the INIT month; C1 = lead-day window means under
    their VALID months."""
    init, p = item
    with np.load(p) as z:
        if not PWAT_VALID_MONTH:
            return [(init.month - 1, z["ctl_pwat"].mean(0).astype(np.float64))]
        fh = list(z["fhrs"])
        out = []
        for day in C.LEAD_DAYS:
            if set(C.day_fhrs(day)) <= set(fh):
                ii = [fh.index(f) for f in C.day_fhrs(day)]
                out.append(((init.date() + dt.timedelta(days=day - 1)).month - 1,
                            z["ctl_pwat"][ii].mean(0).astype(np.float64)))
        return out


def build_climatology(start, end, workers=8):
    s = np.zeros((12, grid.NY, grid.NX))
    s2 = np.zeros_like(s)
    n = np.zeros(12)
    with ProcessPoolExecutor(workers) as pool:
        for parts in pool.map(_clim_part, cycles3(start, end), chunksize=16):
            for m, pw in parts:
                s[m] += pw
                s2[m] += pw ** 2
                n[m] += 1
    clim = features3.finish_climatology(s, s2, n)
    np.savez_compressed(CLIM3_PATH, **clim)
    return clim


def load_clim3():
    z = np.load(CLIM3_PATH)
    return {"mean": z["mean"], "std": z["std"]}


_W = {}


def _init(clim, neg_keep, seed, need_labels=True):
    _W.update(clim=clim, neg_keep=neg_keep, seed=seed, need_labels=need_labels,
              lab=labels3.load() if need_labels else {})
    try:
        _W["wpc"], _W["wpc_years"] = wpc.load()
    except FileNotFoundError:
        _W["wpc"], _W["wpc_years"] = {}, set()
    _W["iy"], _W["ix"] = np.nonzero(grid.land_mask())


def _rows(item):
    init, p = item
    c = gefs3.load_ext(init, _load(p))
    e31 = None
    v2 = gefs.cycle_path(init)
    if v2.exists():
        try:
            with np.load(v2) as z:
                e31 = z["mem_apcp"].astype(np.float32)
            if gefs.ext_path(init).exists():
                with np.load(gefs.ext_path(init)) as z:
                    e31 = np.concatenate([e31, z["mem_apcp"].astype(np.float32)], axis=1)
            if e31.shape[1] != len(c["fhrs"]):  # 31-member hours must line up with the v3 hours
                e31 = None
        except Exception:
            e31 = None
    ante = features3.antecedent_stage4(init.date())
    iy, ix = _W["iy"], _W["ix"]
    rng = np.random.default_rng(_W["seed"] + int(init.strftime("%Y%m%d")))
    frames = []
    for day in C.LEAD_DAYS:
        valid = init.date() + dt.timedelta(days=day - 1)
        vkey = int(valid.strftime("%Y%m%d"))
        if not set(C.day_fhrs(day)) <= set(c["fhrs"].tolist()):
            continue  # Days 4-5 need the extension cache
        lab = _W["lab"].get(vkey)
        if lab is None:
            if _W["need_labels"]:
                continue
            lab = np.full((grid.NY, grid.NX), -1, np.int8)  # unlabeled: prediction-only rows
        F = features3.day_features3(c, day, valid, _W["clim"], ante, e31)
        y = lab[iy, ix]
        keep = ((y != 0) | (rng.random(len(y)) < _W["neg_keep"])) & (y >= 0)  # y = -1: masked (section 57 C2)
        df = pd.DataFrame({k: v[iy, ix][keep] for k, v in F.items()})
        df["label"] = y[keep]
        df["weight"] = np.where(y[keep] == 1, 1.0, 1.0 / _W["neg_keep"]).astype(np.float32)
        w = _W["wpc"].get((vkey, day))
        if w is not None:
            df["wpc_cat"] = w[iy, ix][keep].astype(np.int8)
        else:
            df["wpc_cat"] = np.int8(0 if valid.year in _W["wpc_years"] else -1)
        df["init"] = int(init.strftime("%Y%m%d"))
        df["valid"] = vkey
        df["day"] = np.int8(day)
        df["iy"], df["ix"] = iy[keep].astype(np.int16), ix[keep].astype(np.int16)
        frames.append(df)
    return pd.concat(frames) if frames else None


def build(start, end, out_path, clim, neg_keep=1.0, workers=8, seed=0, need_labels=True):
    items = cycles3(start, end)
    print(f"{out_path.name}: {len(items)} cycles {start}..{end}, neg_keep={neg_keep}", flush=True)
    writer = None
    n = 0
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(clim, neg_keep, seed, need_labels)) as pool:
        for k, df in enumerate(pool.map(_rows, items, chunksize=4), 1):
            if df is None:
                continue
            t = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, t.schema, compression="zstd")
            writer.write_table(t)
            n += len(df)
            if k % 500 == 0:
                print(f"  {k}/{len(items)} cycles, {n:,} rows", flush=True)
    if writer is None:
        raise RuntimeError(f"no rows for {out_path.name}")
    writer.close()
    print(f"  -> {n:,} rows", flush=True)
    return n
